use crate::config::{read_saved_agent_token, token_snippet, AgentConfig};
use crate::inference::InferenceEngine;
use crate::models::{
    handle_weight_load_failure, purge_incomplete_model_weights, should_skip_preload,
    spawn_catalog_sync, spawn_delete_staged_dirs, stage_purge_model_weights,
    sweep_staged_purge_dirs,
};
use crate::protocol::{
    parse_envelope, parse_error, parse_invoke, parse_invoke_cancel, parse_invoke_split,
    parse_invoke_split_state_chunk, parse_pong, parse_ready, parse_registered, AgentSchedule,
    CatalogModel, ComputeDevicePolicy, ControlAckMessage, ControlMessage, HeartbeatMessage,
    InvokeDeltaMessage, InvokeErrorMessage, InvokeResultMessage, InvokeSplitStateChunkMessage, InvokeTimings,
    LogsBatchMessage, LogsLinePayload, LogsSubscribeMessage, ModelPolicyEntry, RegisterMessage,
};
use crate::runtime::{build_runtime, JobState};
use crate::specs::{
    apply_compute_policy, build_specs_from_devices, detect_all_compute_devices, detect_cpu_model,
    detect_cuda_version, detect_driver_version, detect_hostname, detect_machine_specs,
    detect_ram_gb, MachineSpecs,
};
use crate::state;
use crate::supervisor::{SlotStatus, Supervisor};
use crate::vram_lifecycle::{
    ScheduleTransition, VramLifecycleConfig, VramLifecycleState, VramTickAction,
};
use anyhow::{anyhow, bail, Context, Result};
use futures_util::stream::SplitSink;
use futures_util::{SinkExt, StreamExt};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use socket2::{SockRef, TcpKeepalive};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, Notify};
use tokio::time::{interval, timeout, MissedTickBehavior};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{connect_async_with_config, MaybeTlsStream, WebSocketStream};
use tracing::{debug, info, warn};

type WsWrite = SplitSink<WebSocketStream<MaybeTlsStream<TcpStream>>, Message>;
type SharedWsWrite = Arc<Mutex<WsWrite>>;

/// Ensures `active_job_count` is decremented if an invoke task is aborted/panics.
struct ActiveJobLease {
    state: Arc<Mutex<SessionState>>,
    armed: bool,
}

impl ActiveJobLease {
    fn new(state: Arc<Mutex<SessionState>>) -> Self {
        Self { state, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ActiveJobLease {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        let state = self.state.clone();
        tokio::spawn(async move {
            let mut guard = state.lock().await;
            if guard.active_job_count == 0 {
                return;
            }
            guard.active_job_count = guard.active_job_count.saturating_sub(1);
            crate::state::set_reported_active_jobs(guard.active_job_count);
            if guard.active_job_count == 0 {
                guard.job_state = JobState::Idle;
                guard.active_job_id = None;
                guard.active_model_id = None;
                guard.vram_lifecycle.on_job_finished();
            }
        });
    }
}

/// Full Windows specs detection (PowerShell + nvidia-smi) is expensive. Cache it so the
/// WebSocket loop is not blocked for tens of seconds every heartbeat / invoke.
const SPECS_CACHE_TTL: Duration = Duration::from_secs(20);

struct SessionState {
    registered: bool,
    compute_policy: Vec<(String, bool)>,
    model_policy: Vec<(String, bool)>,
    /// Platform-wide completion ceiling from policy (same on every machine).
    max_completion_tokens: u32,
    /// Server-controlled RAM headroom for CPU / offload fit (from ready).
    cpu_ram_headroom_gb: u32,
    /// Cloud one-message WS ceiling from ready/pong (`maxWsMessageBytes`).
    /// Used before sending large tier-2.5 state blobs.
    cloud_ws_max_bytes: u64,
    /// Cloud-owned runtime knobs (cancel grace, …).
    runtime_policy: crate::protocol::AgentRuntimePolicy,
    job_state: JobState,
    active_job_id: Option<String>,
    active_model_id: Option<String>,
    active_job_count: u32,
    advertised_models: Vec<String>,
    node_id: Option<String>,
    catalog: Vec<CatalogModel>,
    hf_token: Option<String>,
    last_sync_token: Option<String>,
    download_cancel: Arc<AtomicBool>,
    sync_in_flight: Arc<AtomicBool>,
    logged_download_blockers: bool,
    vram_lifecycle: VramLifecycleState,
    /// Cached machine specs. RefCell: SessionState is only accessed while holding the tokio Mutex.
    specs_cache: RefCell<Option<(Instant, MachineSpecs)>>,
    supervisor: Option<Arc<Supervisor>>,
    /// Process-wide live supervisor (shared with `run_agent` reconnect loop).
    supervisor_slot: Option<Arc<Mutex<Arc<Supervisor>>>>,
    cached_slots: Vec<SlotStatus>,
    cached_idle_slots: u32,
    cached_gpu_occupied: bool,
    cached_max_jobs: u32,
    cached_loaded_models: Vec<String>,
    pending_supervisor_restart: bool,
    /// True while slot workers are being replaced. Invokes must hop, not write
    /// to a worker this restart is about to kill.
    supervisor_restarting: bool,
    /// Disk inventory for heartbeats. Refreshed off the WS thread: walking GGUFs
    /// inline stalls invoke/log frames for tens of seconds on some machines.
    disk_inventory_primed: bool,
    cached_disk_ready: Vec<String>,
    cached_disk_gb: u32,
    cached_model_disk: Vec<(String, crate::models::ModelDiskStatus)>,
    /// Last inbound *application* frame (pong/ready/invoke/…). Wall clock so
    /// sleep/wake is detected; protocol Ping from a proxy must not refresh this.
    last_server_activity_ms: u64,
    /// Runtime the Go hypervisor told us to preload. Empty = do not guess.
    warm_runtime_model: Option<String>,
    /// Slot ids the hypervisor authorized for that runtime. `None` = not set yet
    /// (older router). Empty vec = stay cold / clear unauthorized residents.
    warm_slot_ids: Option<Vec<String>>,
    /// Inbound cloud→agent tier-2.5 state chunks keyed by invoke id.
    inbound_split_state: HashMap<String, InboundSplitState>,
    /// Last cloud `placedPieces` for this machine (ready/pong).
    placed_pieces: Vec<crate::protocol::PlacedPiece>,
}

struct InboundSplitState {
    total: u32,
    parts: Vec<Option<String>>,
    have: u32,
    notify: Arc<Notify>,
}

impl SessionState {
    fn new() -> Self {
        Self {
            registered: false,
            compute_policy: Vec::new(),
            model_policy: Vec::new(),
            max_completion_tokens: 1024,
            cpu_ram_headroom_gb: crate::models::DEFAULT_CPU_RAM_HEADROOM_GB,
            cloud_ws_max_bytes: WS_DEFAULT_CLOUD_MAX_BYTES,
            runtime_policy: crate::protocol::AgentRuntimePolicy::default(),
            job_state: JobState::Idle,
            active_job_id: None,
            active_model_id: None,
            active_job_count: 0,
            advertised_models: Vec::new(),
            node_id: None,
            catalog: Vec::new(),
            hf_token: None,
            last_sync_token: None,
            download_cancel: Arc::new(AtomicBool::new(false)),
            sync_in_flight: Arc::new(AtomicBool::new(false)),
            logged_download_blockers: false,
            vram_lifecycle: VramLifecycleState::default(),
            specs_cache: RefCell::new(None),
            supervisor: None,
            supervisor_slot: None,
            cached_slots: Vec::new(),
            cached_idle_slots: 0,
            cached_gpu_occupied: false,
            cached_max_jobs: 1,
            cached_loaded_models: Vec::new(),
            pending_supervisor_restart: false,
            supervisor_restarting: false,
            disk_inventory_primed: false,
            cached_disk_ready: Vec::new(),
            cached_disk_gb: 0,
            cached_model_disk: Vec::new(),
            last_server_activity_ms: wall_now_ms(),
            warm_runtime_model: None,
            warm_slot_ids: None,
            inbound_split_state: HashMap::new(),
            placed_pieces: Vec::new(),
        }
    }

    fn push_inbound_split_chunk(&mut self, msg: &InvokeSplitStateChunkMessage) -> Result<()> {
        if msg.total == 0 || msg.index >= msg.total {
            bail!("invalid split state chunk index/total");
        }
        if msg.data.len() > WS_STATE_CHUNK_CHARS + 1024 {
            bail!("split state chunk payload too large");
        }
        let entry = self
            .inbound_split_state
            .entry(msg.id.clone())
            .or_insert_with(|| InboundSplitState {
                total: msg.total,
                parts: vec![None; msg.total as usize],
                have: 0,
                notify: Arc::new(Notify::new()),
            });
        if entry.total != msg.total {
            bail!("split state chunk total mismatch");
        }
        let idx = msg.index as usize;
        if entry.parts[idx].is_none() {
            let mut nbytes: usize = entry.parts.iter().flatten().map(|s| s.len()).sum();
            nbytes = nbytes.saturating_add(msg.data.len());
            if nbytes as u64 > self.cloud_ws_max_bytes {
                self.inbound_split_state.remove(&msg.id);
                bail!(
                    "assembled split state exceeds cloud WS limit {} bytes",
                    self.cloud_ws_max_bytes
                );
            }
            entry.parts[idx] = Some(msg.data.clone());
            entry.have += 1;
            entry.notify.notify_waiters();
        }
        Ok(())
    }

    fn take_complete_inbound_split_state(&mut self, id: &str, total: u32) -> Option<String> {
        let ready = self
            .inbound_split_state
            .get(id)
            .is_some_and(|e| e.total == total && e.have == total);
        if !ready {
            return None;
        }
        let entry = self.inbound_split_state.remove(id)?;
        let mut out = String::with_capacity(
            entry.parts.iter().flatten().map(|s| s.len()).sum::<usize>(),
        );
        for part in entry.parts {
            out.push_str(&part?);
        }
        Some(out)
    }

    fn touch_server_activity(&mut self) {
        self.last_server_activity_ms = wall_now_ms();
    }

    fn cloud_link_stale(&self) -> bool {
        // Also fire before `registered`: a half-open TCP after connect, before
        // the server `ready` frame, used to sit in `read.next()` forever because
        // heartbeats only run once registered.
        cloud_link_is_stale(self.last_server_activity_ms, wall_now_ms())
    }

    fn disk_has_runtime(&self, runtime_or_id: &str) -> bool {
        let want = runtime_or_id.trim();
        if want.is_empty() {
            return false;
        }
        self.cached_disk_ready
            .iter()
            .any(|id| id.eq_ignore_ascii_case(want))
    }

    fn catalog_ready_on_disk(&self, model: &CatalogModel) -> bool {
        if model.is_image_job() {
            return crate::image::image_install_ready(model);
        }
        if model.is_tts_job() {
            return crate::tts::tts_install_ready(model);
        }
        if !self.disk_inventory_primed {
            // Unprimed: skip GGUF walks on the WS thread. Inventory fills this in
            // spawn_blocking; the agent re-registers once the scan lands.
            return false;
        }
        let runtime = if model.runtime_model.trim().is_empty() {
            model.model_id.as_str()
        } else {
            model.runtime_model.as_str()
        };
        self.disk_has_runtime(runtime) || self.disk_has_runtime(&model.model_id)
    }

    fn vram_config(&self) -> VramLifecycleConfig {
        VramLifecycleConfig::from_env()
    }

    fn evict_vram_cache(&self) {
        info!("evicting in-memory model weights from VRAM");
        if let Some(supervisor) = &self.supervisor {
            let supervisor = supervisor.clone();
            tokio::spawn(async move {
                supervisor.evict_all().await;
            });
        } else {
            crate::llm::evict_all();
        }
    }

    fn apply_max_completion_tokens(&mut self, raw: u32) {
        let next = if raw == 0 {
            1024
        } else {
            raw.clamp(16, crate::protocol::ABSOLUTE_MAX_COMPLETION_TOKENS)
        };
        if self.max_completion_tokens != next {
            info!(
                max_completion_tokens = next,
                "updated platform completion token ceiling"
            );
            self.max_completion_tokens = next;
        }
    }

    fn effective_max_tokens(&self, requested: u32) -> u32 {
        let req = if requested == 0 { 1024 } else { requested };
        req.min(self.max_completion_tokens)
            .clamp(1, crate::protocol::ABSOLUTE_MAX_COMPLETION_TOKENS)
    }

    fn apply_schedule(&mut self, schedule: AgentSchedule) -> ScheduleTransition {
        let transition = self.vram_lifecycle.apply_schedule(schedule);
        if transition.left_earning {
            self.evict_vram_cache();
        }
        transition
    }

    fn tick_vram_lifecycle(&mut self) {
        let config = self.vram_config();
        let action = self.vram_lifecycle.tick(self.job_state, &config);
        if action == VramTickAction::EvictVram {
            self.evict_vram_cache();
        }
    }

    fn instructed_warm_plan(&self) -> Option<(String, Vec<String>)> {
        let runtime = self.warm_runtime_model.as_ref()?.trim();
        if runtime.is_empty() {
            return None;
        }
        if should_skip_preload(runtime) {
            return None;
        }
        if self.catalog.iter().any(|m| {
            (m.is_image_job() || m.is_tts_job())
                && (m.runtime_model.trim() == runtime || m.model_id.trim() == runtime)
        }) {
            return None;
        }
        if self.disk_inventory_primed && !self.disk_has_runtime(runtime) {
            return None;
        }
        // Wait for slot targets from the router. Empty list is intentional (no fit).
        let slots = self.warm_slot_ids.clone()?;
        Some((runtime.to_string(), slots))
    }

    /// Server sent an explicit empty warm runtime ("stay cold").
    fn wants_cold_warm_plan(&self) -> bool {
        self.warm_runtime_model
            .as_ref()
            .is_some_and(|runtime| runtime.trim().is_empty())
    }

    fn effective_hf_token(&self, server_token: Option<String>) -> Option<String> {
        server_token
            .or_else(|| self.hf_token.clone())
            .or_else(|| std::env::var("SCALATTICE_HF_TOKEN").ok())
            .map(|token| token.trim().to_string())
            .filter(|token| !token.is_empty())
    }

    fn pending_weight_downloads(&self) -> Vec<CatalogModel> {
        self.eligible_catalog_models()
            .into_iter()
            .filter(|model| model.weights.is_some())
            .filter(|model| !self.catalog_ready_on_disk(model))
            .collect()
    }

    fn needs_reregister(&self) -> bool {
        self.register_model_ids() != self.advertised_models
    }

    fn sync_model_weights(&mut self, server_token: Option<String>, agent_token: &str) {
        let pending = self.pending_weight_downloads();
        if pending.is_empty() {
            if !self.logged_download_blockers {
                self.log_download_blockers();
                self.logged_download_blockers = true;
            }
            return;
        }
        if self.sync_in_flight.load(Ordering::Relaxed) {
            return;
        }
        let token = self.effective_hf_token(server_token);
        self.last_sync_token = token.clone();
        if let Some(token) = token.clone() {
            self.hf_token = Some(token);
        }
        info!(
            "starting model weight downloads for {} eligible model(s)",
            pending.len()
        );
        let enabled_ids: std::collections::HashSet<String> =
            pending.iter().map(|model| model.model_id.clone()).collect();
        self.sync_in_flight.store(true, Ordering::Relaxed);
        spawn_catalog_sync(
            pending,
            agent_token.to_string(),
            token,
            self.download_cancel.clone(),
            self.sync_in_flight.clone(),
            enabled_ids,
        );
    }

    fn log_download_blockers(&self) {}

    fn cancel_active_downloads(&mut self) {
        self.download_cancel.store(true, Ordering::Relaxed);
        self.download_cancel = Arc::new(AtomicBool::new(false));
        // Leave sync_in_flight set until the catalog-sync task actually exits
        // so a later sync_model_weights cannot start a second install on top
        // of downloads that are still dying.
        state::set_downloading_model(None);
    }

    fn cancel_installs_for_purge(&mut self, model_ids: &[String]) -> bool {
        if model_ids.is_empty() || !self.sync_in_flight.load(Ordering::Relaxed) {
            return false;
        }
        let downloading = crate::state::downloading_model();
        let should_stop = model_ids.iter().any(|id| {
            downloading.as_deref() == Some(id.as_str())
                || self.catalog.iter().any(|model| {
                    &model.model_id == id && !self.catalog_ready_on_disk(model)
                })
        });
        if !should_stop {
            return false;
        }
        self.cancel_active_downloads();
        true
    }

    fn prune_disabled_model_weights(&self) {
        for model in &self.catalog {
            if self.is_model_enabled(&model.model_id) {
                continue;
            }
            let runtime_model = if model.runtime_model.trim().is_empty() {
                model.model_id.as_str()
            } else {
                model.runtime_model.as_str()
            };
            purge_incomplete_model_weights(runtime_model);
        }
    }

    fn apply_model_policy(&mut self, models: &[ModelPolicyEntry]) -> bool {
        if models.is_empty() {
            return false;
        }
        let next: Vec<(String, bool)> = models
            .iter()
            .map(|model| (model.model_id.clone(), model.enabled))
            .collect();
        if self.model_policy == next {
            return false;
        }

        self.model_policy = next;
        self.logged_download_blockers = false;
        self.prune_disabled_model_weights();

        let mut cancelled = false;
        if let Some(downloading) = crate::state::downloading_model() {
            let still_enabled = self
                .model_policy
                .iter()
                .any(|(id, enabled)| id == &downloading && *enabled);
            if !still_enabled {
                self.cancel_active_downloads();
                cancelled = true;
            }
        }
        cancelled
    }

    /// Adopt cloud `maxWsMessageBytes` from ready/pong. Clamp to the local hard
    /// max so a buggy/malicious advertise cannot force multi‑GiB allocations.
    fn apply_cloud_ws_max_bytes(&mut self, advertised: Option<u64>) {
        let Some(raw) = advertised else {
            return;
        };
        if raw == 0 {
            return;
        }
        let capped = raw.min(WS_HARD_MAX_BYTES as u64);
        if capped != self.cloud_ws_max_bytes {
            info!(
                max_ws_message_bytes = capped,
                "applied cloud WS message ceiling"
            );
            self.cloud_ws_max_bytes = capped;
        }
    }

    /// Replace the in-memory catalog from a live policy/catalog push (no reconnect).
    /// Returns true when callers should schedule a background lattice rebind.
    fn apply_catalog(&mut self, catalog: Vec<CatalogModel>, cpu_ram_headroom_gb: Option<u32>) -> bool {
        if let Some(headroom) = cpu_ram_headroom_gb {
            if headroom > 0 {
                self.cpu_ram_headroom_gb = headroom;
            }
        }
        let same_ids = self.catalog.len() == catalog.len()
            && self
                .catalog
                .iter()
                .zip(catalog.iter())
                .all(|(a, b)| a.model_id == b.model_id && a.runtime_model == b.runtime_model);
        // Always adopt the payload so weight/VRAM floor edits land without a reconnect.
        self.catalog = catalog;
        self.logged_download_blockers = false;
        self.last_sync_token = None;
        self.prune_disabled_model_weights();
        if !same_ids {
            info!(
                catalog_models = self.catalog.len(),
                "applied live catalog update"
            );
        }
        // Rebind off the WS select task — SHA of multi-GB GGUFs must not stall
        // heartbeats / protocol pongs.
        true
    }

    /// Adopt cloud Lattice disk placement. Returns true when a background rebind
    /// should run (placement list changed).
    fn apply_placed_pieces(&mut self, pieces: Vec<crate::protocol::PlacedPiece>) -> bool {
        if placed_pieces_equivalent(&self.placed_pieces, &pieces) {
            return false;
        }
        self.placed_pieces = pieces;
        let specs: Vec<crate::lattice_piece::PlacedPieceSpec> = self
            .placed_pieces
            .iter()
            .filter_map(|p| {
                let model_id = p.model_id.trim();
                let shard_id = p.shard_id.trim();
                if model_id.is_empty() || shard_id.is_empty() {
                    return None;
                }
                Some(crate::lattice_piece::PlacedPieceSpec {
                    model_id: model_id.to_string(),
                    shard_id: shard_id.to_string(),
                    sha256: p.sha256.trim().to_ascii_lowercase(),
                    filename: p.filename.trim().to_string(),
                })
            })
            .collect();
        crate::lattice_piece::set_placed_pieces(specs);
        true
    }

    /// Models that need a lattice piece bind (enabled + on disk + placement/recipe).
    fn lattice_rebind_targets(&self) -> Vec<CatalogModel> {
        self.catalog
            .iter()
            .filter(|model| {
                if !self.is_model_enabled(&model.model_id) {
                    return false;
                }
                let has_placement = self
                    .placed_pieces
                    .iter()
                    .any(|p| p.model_id.trim() == model.model_id.trim());
                if !has_placement && model.lattice_pieces.is_empty() {
                    return false;
                }
                self.catalog_ready_on_disk(model)
            })
            .cloned()
            .collect()
    }

    fn runtime_for_model_id(&self, model_id: &str) -> String {
        self.catalog_for_advertised_id(model_id)
            .map(|model| {
                if model.runtime_model.trim().is_empty() {
                    model.model_id.clone()
                } else {
                    model.runtime_model.clone()
                }
            })
            .unwrap_or_else(|| model_id.replace("__", "/"))
    }

    /// Catalog row that backs an advertised id (exact SKU, or VL row for a text sibling).
    fn catalog_for_advertised_id(&self, model_id: &str) -> Option<&CatalogModel> {
        let id = model_id.trim();
        if id.is_empty() {
            return None;
        }
        if let Some(exact) = self.catalog.iter().find(|m| m.model_id == id) {
            return Some(exact);
        }
        self.catalog.iter().find(|m| {
            m.vision_model
                && m.text_sibling_model_id
                    .as_deref()
                    .map(|s| s.trim() == id)
                    .unwrap_or(false)
        })
    }

    /// Resolve catalog + runtime for an invoke. Text jobs may run on VL weights when
    /// the text GGUF is missing but a ready VL sibling declares this text id.
    fn resolve_invoke_catalog(&self, model_id: &str, runtime_hint: &str) -> (CatalogModel, String) {
        let fallback = CatalogModel {
            model_id: model_id.to_string(),
            display_name: model_id.to_string(),
            runtime_model: runtime_hint.to_string(),
            job_kind: String::new(),
            chat_template: String::new(),
            short_completion_cutoff: String::new(),
            controls: Vec::new(),
            usd_per_image: 0.0,
            image_max_n: 0,
            max_context_tokens: 4096,
            regions: vec![],
            weight_size_gb: None,
            min_vram_gb: None,
            min_vram_gb_vision: None,
            vision_model: false,
            text_sibling_model_id: None,
            min_ram_gb: None,
            kv_cache_gb: None,
            gpu_full_vram_gb: None,
            gpu_weights_vram_gb: None,
            mmproj_size_gb: None,
            vision_max_images: None,
            vision_max_image_side_px: None,
            vision_max_image_pixels: None,
            weights: None,
        lattice_pieces: Vec::new(),
        };

        let exact = self.catalog.iter().find(|m| m.model_id == model_id);
        if let Some(m) = exact {
            if self.catalog_ready_on_disk(m) {
                let runtime = if m.runtime_model.trim().is_empty() {
                    m.model_id.clone()
                } else {
                    m.runtime_model.clone()
                };
                return (m.clone(), runtime);
            }
            if !m.vision_model {
                if let Some(vl) = self.catalog.iter().find(|cand| {
                    cand.vision_model
                        && cand
                            .text_sibling_model_id
                            .as_deref()
                            .map(|s| s.trim() == model_id)
                            .unwrap_or(false)
                        && self.catalog_ready_on_disk(cand)
                }) {
                    let runtime = if vl.runtime_model.trim().is_empty() {
                        vl.model_id.clone()
                    } else {
                        vl.runtime_model.clone()
                    };
                    info!(
                        "invoke remap {} → {} (text sibling uses VL weights)",
                        model_id, vl.model_id
                    );
                    return (vl.clone(), runtime);
                }
            }
            let runtime = if !runtime_hint.trim().is_empty() {
                runtime_hint.to_string()
            } else if m.runtime_model.trim().is_empty() {
                m.model_id.clone()
            } else {
                m.runtime_model.clone()
            };
            return (m.clone(), runtime);
        }

        // Advertised text sibling with no text catalog row: only VL present.
        if let Some(vl) = self.catalog.iter().find(|cand| {
            cand.vision_model
                && cand
                    .text_sibling_model_id
                    .as_deref()
                    .map(|s| s.trim() == model_id)
                    .unwrap_or(false)
                && self.catalog_ready_on_disk(cand)
        }) {
            let runtime = if vl.runtime_model.trim().is_empty() {
                vl.model_id.clone()
            } else {
                vl.runtime_model.clone()
            };
            info!(
                "invoke remap {} → {} (VL-only host for text sibling)",
                model_id, vl.model_id
            );
            return (vl.clone(), runtime);
        }

        let runtime = if runtime_hint.trim().is_empty() {
            model_id.replace("__", "/")
        } else {
            runtime_hint.to_string()
        };
        (fallback, runtime)
    }

    fn apply_purge_models(&mut self, model_ids: &[String]) -> Vec<std::path::PathBuf> {
        if model_ids.is_empty() {
            return Vec::new();
        }
        let mut trash = Vec::new();
        for model_id in model_ids {
            // A stale purge must not delete a model the server has enabled again.
            if self.is_model_enabled(model_id)
                || self.catalog.iter().any(|model| {
                    self.is_model_enabled(&model.model_id)
                        && (model.model_id == *model_id
                            || model.runtime_model.trim() == model_id.as_str())
                })
            {
                info!("skipping purge for {model_id}; model is enabled");
                continue;
            }
            let runtime_model = self.runtime_for_model_id(model_id);
            let mut staged = Vec::new();
            if let Some(model) = self.catalog.iter().find(|m| m.model_id == *model_id) {
                if model.is_image_job() {
                    if let Some(repo) = crate::image::image_repo(model) {
                        if crate::image::keep_image_repo(
                            &self.catalog,
                            repo,
                            model_ids,
                            |id| self.is_model_enabled(id),
                        ) {
                            info!(
                                repo,
                                model_id,
                                "keeping image checkpoint; another image SKU still uses it"
                            );
                        } else if let Some(path) = crate::image::stage_purge_image_snapshot(repo) {
                            staged.push(path);
                        }
                    }
                }
            }
            if let Some(live) = crate::models::resolve_model_gguf(&runtime_model) {
                crate::lattice_piece::clear_piece_if_path(&live);
            }
            if let Some(path) = stage_purge_model_weights(&runtime_model) {
                staged.push(path);
            }
            if staged.is_empty() {
                continue;
            }
            info!("purging model weights for {model_id} ({runtime_model})");
            trash.append(&mut staged);
        }
        trash
    }

    fn is_model_enabled(&self, model_id: &str) -> bool {
        if self.model_policy.is_empty() {
            return true;
        }
        self.model_policy
            .iter()
            .find(|(id, _)| id == model_id)
            .map(|(_, enabled)| *enabled)
            .unwrap_or(false)
    }

    /// Models the server enabled for this machine. Fit is the server's decision.
    fn eligible_catalog_models(&self) -> Vec<CatalogModel> {
        self.catalog
            .iter()
            .filter(|model| self.is_model_enabled(&model.model_id))
            .cloned()
            .collect()
    }

    fn model_download_in_flight(model: &CatalogModel) -> bool {
        let Some(id) = crate::state::downloading_model() else {
            return false;
        };
        if id.eq_ignore_ascii_case(&model.model_id)
            || (!model.runtime_model.trim().is_empty()
                && id.eq_ignore_ascii_case(model.runtime_model.trim()))
        {
            return true;
        }
        crate::image::image_repo(model).is_some_and(|repo| id.eq_ignore_ascii_case(repo))
    }

    fn register_model_ids(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for model in self.eligible_catalog_models() {
            if !self.catalog_ready_on_disk(&model) {
                continue;
            }
            if Self::model_download_in_flight(&model) {
                continue;
            }
            out.push(model.model_id.clone());
            // VL weights also serve the text sibling the server enabled.
            if model.vision_model {
                if let Some(sib) = model
                    .text_sibling_model_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    if !out.iter().any(|id| id == sib) {
                        out.push(sib.to_string());
                    }
                }
            }
        }
        out.sort();
        out.dedup();
        out
    }

    fn apply_runtime_policy(&mut self, policy: Option<&crate::protocol::AgentRuntimePolicy>) {
        let Some(policy) = policy else {
            return;
        };
        self.runtime_policy = policy.clone();
        if !policy.lattice_ticket_secret.trim().is_empty() {
            crate::lattice_ticket::set_cloud_ticket_secret(&policy.lattice_ticket_secret);
        }
        if let Some(supervisor) = self.supervisor.as_ref() {
            supervisor.set_cancel_grace_ms(self.runtime_policy.cancel_grace().as_millis() as u64);
        }
    }

    fn apply_compute_devices(&mut self, devices: &[ComputeDevicePolicy]) {
        if devices.is_empty() {
            return;
        }
        let mut next: Vec<(String, bool)> = devices
            .iter()
            .map(|device| (device.id.clone(), device.enabled))
            .collect();
        // Order-independent compare: server may reshuffle the same set.
        next.sort_by(|a, b| a.0.cmp(&b.0));
        let mut current = self.compute_policy.clone();
        current.sort_by(|a, b| a.0.cmp(&b.0));
        if current == next {
            return;
        }
        let enabled = next.iter().filter(|(_, on)| *on).count();
        info!(
            enabled,
            total = next.len(),
            "dashboard compute device policy updated"
        );
        if enabled == 0 {
            warn!(
                "{} compute device(s) detected (none enabled in dashboard)",
                next.len()
            );
        }
        self.compute_policy = next;
        self.mark_specs_cache_stale();
        self.pending_supervisor_restart = true;
    }

    /// Mark the probe TTL expired so `refresh_specs_cache` re-runs off-thread.
    /// Do **not** clear the snapshot: clearing forced `enabled_devices()` to run
    /// nvidia-smi/powershell on the WS select task, which wedged the fleet for
    /// ~180s after every compute-policy change (ready/pong).
    fn mark_specs_cache_stale(&self) {
        if let Some((at, _)) = self.specs_cache.borrow_mut().as_mut() {
            // Force specs_cache_fresh() false without dropping the snapshot.
            if let Some(stale) = Instant::now().checked_sub(SPECS_CACHE_TTL + Duration::from_secs(1))
            {
                *at = stale;
            }
        }
    }

    fn store_specs_cache(&self, specs: MachineSpecs) {
        *self.specs_cache.borrow_mut() = Some((Instant::now(), specs));
    }

    fn cached_specs(&self) -> Option<MachineSpecs> {
        self.specs_cache
            .borrow()
            .as_ref()
            .map(|(_, specs)| specs.clone())
    }

    fn specs_cache_fresh(&self) -> bool {
        matches!(
            self.specs_cache.borrow().as_ref(),
            Some((at, _)) if at.elapsed() < SPECS_CACHE_TTL
        )
    }

    fn detect_enabled_devices(policy: &[(String, bool)]) -> MachineSpecs {
        let mut devices = detect_all_compute_devices();
        apply_compute_policy(&mut devices, policy);
        build_specs_from_devices(
            &devices,
            detect_hostname(),
            detect_cpu_model(),
            detect_ram_gb(),
            detect_driver_version(),
            detect_cuda_version(),
        )
    }

    /// Specs for heartbeats / register / tray. Never probes GPUs here.
    fn enabled_devices(&self) -> MachineSpecs {
        if let Some(specs) = self.cached_specs() {
            return specs;
        }
        // Cold cache (first seconds after process start): stub from policy only.
        // Background `refresh_specs_cache` fills the real snapshot.
        Self::policy_stub_specs(&self.compute_policy)
    }

    fn policy_stub_specs(policy: &[(String, bool)]) -> MachineSpecs {
        let devices: Vec<crate::specs::ComputeDevice> = policy
            .iter()
            .map(|(id, enabled)| crate::specs::ComputeDevice {
                id: id.clone(),
                kind: if id.starts_with("cpu") {
                    "cpu".into()
                } else {
                    "discrete".into()
                },
                name: id.clone(),
                vram_gb: None,
                vram_used_gb: None,
                util_pct: None,
                enabled: *enabled,
            })
            .collect();
        build_specs_from_devices(
            &devices,
            detect_hostname(),
            detect_cpu_model(),
            detect_ram_gb(),
            None,
            None,
        )
    }

    fn live_specs(&self) -> MachineSpecs {
        let mut specs = self.enabled_devices();
        if let Some(slot) = self
            .cached_slots
            .iter()
            .filter(|s| s.kind != "cpu" && s.healthy)
            .max_by_key(|s| s.vram_gb)
        {
            specs.gpu_name = Some(slot.display_name.clone());
            specs.vram_gb = Some(slot.vram_gb);
        } else if self.cached_slots.len() > 1 {
            let total: u32 = self.cached_slots.iter().map(|s| s.vram_gb).sum();
            if total > 0 {
                specs.vram_gb = Some(total);
                specs.gpu_name = Some(format!("{} compute slots", self.cached_slots.len()));
            }
        }
        specs
    }

    fn count_blocked_enabled_models(&self) -> usize {
        let specs = self.enabled_devices();
        if specs.compute_devices.iter().any(|device| device.enabled) {
            return 0;
        }
        self.catalog
            .iter()
            .filter(|model| self.is_model_enabled(&model.model_id))
            .filter(|model| model.weights.is_some())
            .count()
    }

    fn runtime(&self) -> crate::runtime::AgentRuntime {
        let specs = self.enabled_devices();
        // Always report disk-cached weights here. VRAM-resident models live on
        // slot status; substituting them made the dashboard flicker to "only the
        // running model is installed" under load.
        let mut loaded_models = if self.disk_inventory_primed {
            self.cached_disk_ready.clone()
        } else {
            // Never walk GGUFs on the WS/heartbeat path; inventory refreshes in the
            // background. Empty until the first off-thread scan completes.
            Vec::new()
        };
        // Image checkpoints are not GGUF folders. Report them once the weights
        // and scalattice-sd are both present so the cloud does not 409
        // model_not_installed while advertising the SKU.
        for model in &self.catalog {
            if !model.is_image_job() || !crate::image::image_install_ready(model) {
                continue;
            }
            let repo = crate::image::image_repo(model).unwrap_or(model.model_id.as_str());
            for id in [model.model_id.as_str(), repo] {
                if !loaded_models
                    .iter()
                    .any(|existing| existing.eq_ignore_ascii_case(id))
                {
                    loaded_models.push(id.to_string());
                }
            }
        }
        // Speech voices report ready once the GGUF and llama-tts are both present.
        for model in &self.catalog {
            if !model.is_tts_job() || !crate::tts::tts_install_ready(model) {
                continue;
            }
            let id = model.model_id.as_str();
            if !loaded_models
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(id))
            {
                loaded_models.push(id.to_string());
            }
        }
        let slot_fault = self
            .supervisor
            .as_ref()
            .is_some_and(|supervisor| supervisor.accelerator_incompatible());
        let runtime_fault = crate::specs::accelerator_runtime_incompatible();
        let driver_too_old =
            crate::specs::nvidia_driver_too_old(specs.cuda_version.as_deref());
        let usable = self
            .supervisor
            .as_ref()
            .is_some_and(|supervisor| supervisor.usable_accelerator_slot());
        // An init failure latches the process flag even when another card keeps
        // finishing jobs. That is a warning. It takes the machine out of ready
        // only when no graphics slot is actually up, or the driver is too old.
        let blocking = driver_too_old || slot_fault || (runtime_fault && !usable);
        let warning = runtime_fault && usable && !blocking;
        let message = crate::specs::accelerator_incompatible_message();
        let driver_fault = blocking.then_some(message);
        let reported_fault = (blocking || warning).then_some(message);
        let enabled_count = specs
            .compute_devices
            .iter()
            .filter(|device| device.enabled)
            .filter(|device| driver_fault.is_none() || device.kind != "discrete")
            .count();
        let downloading = crate::state::downloading_model();
        let draining = crate::state::update_draining();
        let blocked_models = if downloading.is_some() || !loaded_models.is_empty() {
            0
        } else if self.pending_weight_downloads().is_empty() {
            self.count_blocked_enabled_models()
        } else {
            0
        };

        // While draining for an update, advertise no free slots so the router
        // stops claiming work that would be abandoned on restart.
        let idle_slots = if draining { 0 } else { self.cached_idle_slots };

        // Slot workers own localhost GGML-RPC; fabric readiness comes from registered ports.

        let mut runtime = build_runtime(
            self.job_state,
            self.active_job_id.clone(),
            self.active_model_id.clone(),
            &loaded_models,
            enabled_count,
            downloading.as_deref(),
            blocked_models,
            self.cached_disk_gb,
            crate::runtime::serialize_model_disk_for_catalog(
                &self.cached_model_disk,
                &self.catalog,
            ),
            self.cached_slots.clone(),
            self.cached_max_jobs.max(1),
            idle_slots,
            self.cached_gpu_occupied,
            reported_fault,
        );
        if draining {
            runtime.status_label = if self.active_job_count > 0 {
                format!(
                    "Updating · finishing {} job(s)…",
                    self.active_job_count
                )
            } else {
                "Updating · applying…".to_string()
            };
            runtime.idle_slots = Some(0);
        }
        runtime
    }

    fn persist_local_state(&self) {
        let runtime = self.runtime();
        let devices = self.enabled_devices().compute_devices;
        state::update_connection_state(
            Some(runtime.status_label),
            runtime.downloading_model.clone(),
            self.node_id.clone(),
            true,
            self.registered,
            None,
            devices,
        );
    }
}

const TOKEN_UPDATED: &str = "token_updated";
const ALREADY_CONNECTED: &str = "already_connected";
/// Redis live TTL is 90s; Cloudflare idle is ~100s. 45s was short enough that
/// macOS App Nap / Metal shader compile made the agent reconnect and cancel
/// in-flight jobs (`agent disconnected: superseded`).
const COMMS_STALE_AFTER: Duration = Duration::from_secs(90);
/// `getaddrinfo` / TLS can hang for minutes after Wi-Fi or resolver flaps.
/// Bound every Cloud connect so the reconnect loop always gets another turn.
const WS_CONNECT_TIMEOUT: Duration = Duration::from_secs(25);
/// Half-open TCP after a local network drop: writes retransmit until the OS
/// gives up (often many minutes). Fail the session instead of sitting idle.
const WS_WRITE_TIMEOUT: Duration = Duration::from_secs(20);
/// Tiny pause so a dead server cannot pin a core in a tight reconnect loop.
const RECONNECT_DELAY: Duration = Duration::from_millis(500);
/// DNS/offline retries start here and double up to `RECONNECT_BACKOFF_MAX`.
/// Hammering systemd-resolved every 500ms after `EAI_AGAIN` keeps the lookup
/// failing even after the network is back.
const RECONNECT_BACKOFF_MIN: Duration = Duration::from_secs(1);
const RECONNECT_BACKOFF_MAX: Duration = Duration::from_secs(30);
const ALREADY_CONNECTED_DELAY: Duration = Duration::from_secs(8);
/// If the async loop stops ticking this long, exit so systemd / the Windows
/// tray watchdog can spawn a fresh process (native DNS can ignore cancellation).
const EVENT_LOOP_WEDGE_AFTER: Duration = Duration::from_secs(180);
const CATALOG_SYNC_CANCEL_WAIT: Duration = Duration::from_secs(90);

/// Shared with `EventLoopLiveness` so long awaits inside the WS select branch
/// (catalog cancel wait, etc.) can still refresh the wedge watchdog.
static EVENT_LOOP_LAST_TICK_MS: AtomicU64 = AtomicU64::new(0);

async fn wait_for_catalog_sync_idle(flag: &AtomicBool) {
    let deadline = Instant::now() + CATALOG_SYNC_CANCEL_WAIT;
    while flag.load(Ordering::Relaxed) {
        if Instant::now() >= deadline {
            warn!("timed out waiting for catalog install to stop after cancel");
            break;
        }
        // Keep the wedge watchdog fed: this await runs inside the WS select
        // branch, so heartbeat ticks cannot run until we return.
        EVENT_LOOP_LAST_TICK_MS.store(liveness_now_ms(), Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

pub async fn run_agent(mut config: AgentConfig) -> Result<()> {
    // Supervisor never touches CUDA: per-slot workers set CUDA_VISIBLE_DEVICES themselves.
    let specs = detect_machine_specs();
    info!("{}", crate::specs::status_line(&specs));
    sweep_staged_purge_dirs();
    crate::image::sweep_staged_image_purge_dirs();
    // Pre-seed RPC weight hash cache for every ready GGUF so the first
    // cross-machine shard skips Wi-Fi pushes.
    {
        let ready = crate::models::list_cached_runtime_models();
        for runtime in ready {
            if let Some(path) = crate::models::resolve_model_gguf(&runtime) {
                crate::llm::spawn_prime_runtime_model(runtime, path);
            }
        }
    }

    let supervisor = match Supervisor::start(&specs.compute_devices).await {
        Ok(supervisor) => supervisor,
        Err(err) => {
            warn!("start compute supervisor failed: {err:#}");
            return Err(err).context("start compute supervisor");
        }
    };
    info!(
        slots = supervisor.plan().slots.len(),
        "compute supervisor online"
    );
    // Shared across reconnects so a mid-session rebuild replaces the Arc that
    // the next session-start reconcile uses (avoids spawning onto a stale map).
    let supervisor_slot: Arc<Mutex<Arc<Supervisor>>> = Arc::new(Mutex::new(supervisor));

    let liveness = EventLoopLiveness::spawn();
    let mut backoff = RECONNECT_BACKOFF_MIN;

    loop {
        liveness.tick();
        if let Some(fresh) = read_saved_agent_token() {
            if fresh != config.token {
                info!(
                    "provider token changed on disk, using {}",
                    token_snippet(&fresh)
                );
                config.token = fresh;
            }
        }

        let supervisor = supervisor_slot.lock().await.clone();
        match run_agent_session(&config, supervisor, supervisor_slot.clone(), &liveness, &mut backoff)
            .await
        {
            // Only Ctrl+C / explicit shutdown returns Ok. A server Close, idle
            // proxy drop, or any other session end must reconnect — on Windows the
            // background process is a one-shot task, so exiting here used to stay
            // dead until the tray watchdog (or a reboot) started it again.
            Ok(()) => return Ok(()),
            Err(err) => {
                let err_str = format!("{err:#}");
                if err_str == TOKEN_UPDATED {
                    if let Some(fresh) = read_saved_agent_token() {
                        config.token = fresh;
                    }
                    state::mark_disconnected(Some("reconnecting with new token".to_string()));
                    info!(
                        "reconnecting with provider token {}",
                        token_snippet(&config.token)
                    );
                    tokio::time::sleep(RECONNECT_DELAY).await;
                    continue;
                }
                if err_str.contains(ALREADY_CONNECTED) {
                    state::mark_disconnected(Some(
                        "another session is still serving a job".to_string(),
                    ));
                    warn!(
                        "cloud refused this connection (job still running on another session); retrying in {}s",
                        ALREADY_CONNECTED_DELAY.as_secs()
                    );
                    tokio::time::sleep(ALREADY_CONNECTED_DELAY).await;
                    continue;
                }
                state::mark_disconnected(Some(err_str.clone()));
                if is_token_auth_error(&err_str) {
                    warn!(
                        "disconnected: {err_str} (token {}); reconnecting...",
                        token_snippet(&config.token)
                    );
                    if let Some(fresh) = read_saved_agent_token() {
                        if fresh != config.token {
                            info!("retrying with saved token {}", token_snippet(&fresh));
                            config.token = fresh;
                            continue;
                        }
                    }
                }
                let delay = if is_transient_network_error(&err_str) {
                    let delay = backoff;
                    backoff = next_reconnect_delay(backoff);
                    delay
                } else {
                    backoff = RECONNECT_BACKOFF_MIN;
                    RECONNECT_DELAY
                };
                if delay >= Duration::from_secs(1) {
                    warn!(
                        "disconnected: {err_str}; reconnecting in {}s...",
                        delay.as_secs()
                    );
                } else {
                    warn!("disconnected: {err_str}; reconnecting...");
                }
                tokio::time::sleep(delay).await;
            }
        }
    }
}

struct EventLoopLiveness;

impl EventLoopLiveness {
    fn spawn() -> Self {
        let now = liveness_now_ms();
        EVENT_LOOP_LAST_TICK_MS.store(now, Ordering::Relaxed);
        let _ = std::thread::Builder::new()
            .name("scalattice-liveness".into())
            .spawn(move || loop {
                let slept_from_wall = wall_now_ms();
                let slept_from_mono = liveness_now_ms();
                std::thread::sleep(Duration::from_secs(15));
                // If this 15s sleep took far longer, the whole process was suspended
                // (laptop sleep / modern standby). The event loop was frozen with us,
                // not wedged: give it a fresh grace period instead of exiting.
                let overslept_ms = wall_now_ms()
                    .saturating_sub(slept_from_wall)
                    .max(liveness_now_ms().saturating_sub(slept_from_mono));
                if overslept_ms > 45_000 {
                    info!(overslept_secs = overslept_ms / 1000, "process resumed from suspend; resetting wedge watchdog");
                    EVENT_LOOP_LAST_TICK_MS.store(liveness_now_ms(), Ordering::Relaxed);
                    continue;
                }
                let last = EVENT_LOOP_LAST_TICK_MS.load(Ordering::Relaxed);
                let hung_for = liveness_now_ms().saturating_sub(last);
                if hung_for >= EVENT_LOOP_WEDGE_AFTER.as_millis() as u64 {
                    let hung_secs = hung_for / 1000;
                    warn!(
                        hung_secs,
                        "event loop wedged; exiting so the service manager restarts the agent"
                    );
                    eprintln!(
                        "scalattice-agent: event loop wedged for {hung_secs}s; exiting for service restart"
                    );
                    // process::exit skips Drop: kill slot workers first or Windows
                    // treats orphans as a live agent and the tray never relaunches.
                    crate::service::prepare_wedge_restart(hung_secs);
                    std::process::exit(75);
                }
            });
        Self
    }

    fn tick(&self) {
        EVENT_LOOP_LAST_TICK_MS.store(liveness_now_ms(), Ordering::Relaxed);
    }
}

fn liveness_now_ms() -> u64 {
    // Monotonic: a laptop sleep must not look like a wedged event loop (wall
    // clock jumps of hours used to exit(75) and, on Windows, stay dead).
    monotonic_ms()
}

fn monotonic_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis() as u64
}

fn wall_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn cloud_link_is_stale(last_activity_ms: u64, now_ms: u64) -> bool {
    now_ms.saturating_sub(last_activity_ms) >= COMMS_STALE_AFTER.as_millis() as u64
}

fn is_token_auth_error(message: &str) -> bool {
    message.contains("invalid_agent_token")
        || message.contains("token_revoked")
        || message.contains("invalid agent token")
}

fn is_transient_network_error(message: &str) -> bool {
    let m = message.to_ascii_lowercase();
    m.contains("temporary failure in name resolution")
        || m.contains("failed to lookup address")
        || m.contains("name or service not known")
        || m.contains("nodename nor servname provided")
        || m.contains("no such host")
        || m.contains("network is unreachable")
        || m.contains("no route to host")
        || m.contains("connection refused")
        || m.contains("connection reset")
        || m.contains("network not ready")
        || m.contains("timed out")
        || m.contains("timeout")
        || m.contains("temporarily unavailable")
        || m.contains("try again")
        || m.contains("os error 110")
        || m.contains("os error 101")
        || m.contains("os error 111")
        || m.contains("os error 51")
        || m.contains("os error 64")
}

fn next_reconnect_delay(current: Duration) -> Duration {
    current
        .saturating_mul(2)
        .clamp(RECONNECT_BACKOFF_MIN, RECONNECT_BACKOFF_MAX)
}

/// Local hard ceiling for one assembled tier-2.5 KV transfer (and legacy
/// single-frame path). Never accept more than this even if a buggy server
/// advertises a larger value. Bootstrap connect uses this so an old router
/// can still deliver a large inline frame; new paths send chunks instead.
const WS_HARD_MAX_BYTES: usize = 1 << 30; // 1 GiB — matches current cloud default
/// Fallback product send limit when talking to older routers that omit the field.
const WS_DEFAULT_CLOUD_MAX_BYTES: u64 = WS_HARD_MAX_BYTES as u64;
/// Max `data` chars per invoke_split_state_chunk (proxy-friendly frame size).
const WS_STATE_CHUNK_CHARS: usize = 768 << 10; // 768 KiB
/// At or below this, state still rides in one invoke_split_result / stateB64.
const WS_STATE_INLINE_MAX: usize = WS_STATE_CHUNK_CHARS;
/// How long the upper segment waits for cloud→agent state chunks.
const WS_STATE_CHUNK_WAIT: Duration = Duration::from_secs(180);

fn agent_websocket_config() -> WebSocketConfig {
    WebSocketConfig {
        max_message_size: Some(WS_HARD_MAX_BYTES),
        max_frame_size: Some(WS_HARD_MAX_BYTES),
        ..WebSocketConfig::default()
    }
}

async fn connect_agent_websocket(
    request: impl IntoClientRequest + Unpin,
) -> Result<WebSocketStream<MaybeTlsStream<TcpStream>>> {
    match timeout(
        WS_CONNECT_TIMEOUT,
        connect_async_with_config(request, Some(agent_websocket_config()), true),
    )
    .await
    {
        Ok(Ok((ws, _))) => {
            configure_websocket_tcp(ws.get_ref());
            Ok(ws)
        }
        Ok(Err(err)) => Err(err).context("WebSocket connect failed (check token and network)"),
        Err(_) => bail!(
            "WebSocket connect timed out after {}s (DNS or network not ready yet)",
            WS_CONNECT_TIMEOUT.as_secs()
        ),
    }
}

fn configure_websocket_tcp(stream: &MaybeTlsStream<TcpStream>) {
    let tcp = match stream {
        MaybeTlsStream::Plain(tcp) => tcp,
        MaybeTlsStream::Rustls(tls) => tls.get_ref().0,
        _ => return,
    };
    let _ = tcp.set_nodelay(true);
    let sock = SockRef::from(tcp);
    let keepalive = TcpKeepalive::new()
        .with_time(Duration::from_secs(20))
        .with_interval(Duration::from_secs(5));
    if let Err(err) = sock.set_tcp_keepalive(&keepalive) {
        debug!("tcp keepalive not set: {err}");
    }
}

async fn send_ws_message_timed(write: &SharedWsWrite, message: Message) -> Result<()> {
    match timeout(WS_WRITE_TIMEOUT, async {
        write.lock().await.send(message).await
    })
    .await
    {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(err).context("websocket write failed"),
        Err(_) => bail!("websocket write timed out (network likely dropped)"),
    }
}

async fn run_agent_session(
    config: &AgentConfig,
    supervisor: Arc<Supervisor>,
    supervisor_slot: Arc<Mutex<Arc<Supervisor>>>,
    liveness: &EventLoopLiveness,
    reconnect_backoff: &mut Duration,
) -> Result<()> {
    struct StreamingGuard;
    impl Drop for StreamingGuard {
        fn drop(&mut self) {
            crate::cloud_log::set_streaming(false);
        }
    }
    let _streaming_guard = StreamingGuard;

    liveness.tick();
    let recovered = supervisor.reconcile_slots().await;
    liveness.tick();
    if recovered > 0 {
        info!(recovered, "reclaimed slot(s) at session start");
    }

    info!(
        "connecting with provider token {}",
        token_snippet(&config.token)
    );
    let state = Arc::new(Mutex::new(SessionState::new()));
    {
        let mut guard = state.lock().await;
        // Seed policy from the live supervisor so the first `ready` compute_devices
        // push does not force a full worker rebuild when nothing actually changed.
        guard.compute_policy = supervisor
            .devices()
            .iter()
            .map(|d| (d.id.clone(), true))
            .collect();
        guard.supervisor = Some(supervisor.clone());
        guard.supervisor_slot = Some(supervisor_slot);
    }
    refresh_slot_cache(&state).await;

    let ws_url = crate::config::agent_ws_url();
    let mut request = ws_url
        .as_str()
        .into_client_request()
        .context("invalid WebSocket URL")?;
    request
        .headers_mut()
        .insert("Authorization", format!("Bearer {}", config.token).parse()?);

    liveness.tick();
    let ws = connect_agent_websocket(request).await?;
    *reconnect_backoff = RECONNECT_BACKOFF_MIN;
    liveness.tick();

    {
        let mut guard = state.lock().await;
        guard.node_id = None;
        guard.registered = false;
        guard.persist_local_state();
    }

    let (write, mut read) = ws.split();
    let write = Arc::new(Mutex::new(write));
    // Prime specs once before the read loop so the first heartbeat/invoke is cheap.
    refresh_specs_cache(&state).await;
    // Disk inventory is slow (GGUF bounds checks). Do it off-thread so the first
    // invoke is not queued behind a cache walk.
    {
        let state_disk = state.clone();
        tokio::spawn(async move {
            refresh_disk_inventory(&state_disk).await;
        });
    }
    let mut heartbeat = interval(Duration::from_secs(12));
    heartbeat.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut logs_flush = interval(Duration::from_secs(1));
    logs_flush.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut fabric_flush = interval(Duration::from_millis(50));
    fabric_flush.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut token_poll = interval(Duration::from_secs(1));
    token_poll.tick().await;
    let mut stale_check = interval(Duration::from_secs(15));
    stale_check.set_missed_tick_behavior(MissedTickBehavior::Skip);
    // Only one background maintenance pass at a time so warm/refresh cannot
    // stack and starve the WS select loop (Cloudflare idle ~100s).
    let maintenance_busy = Arc::new(AtomicBool::new(false));

    loop {
        tokio::select! {
            msg = read.next() => {
                liveness.tick();
                let Some(msg) = msg else {
                    bail!("connection closed by server");
                };
                let msg = msg.context("websocket read error")?;
                handle_server_message(config, &state, &write, msg).await?;
            }
            _ = token_poll.tick() => {
                liveness.tick();
                if let Some(fresh) = read_saved_agent_token() {
                    if fresh != config.token {
                        info!(
                            "provider token saved, reconnecting with {}",
                            token_snippet(&fresh)
                        );
                        bail!(TOKEN_UPDATED);
                    }
                }
            }
            _ = stale_check.tick() => {
                liveness.tick();
                let (stale, busy) = {
                    let guard = state.lock().await;
                    (guard.cloud_link_stale(), guard.active_job_count > 0)
                };
                if stale {
                    // A dead socket during a job is already lost on the cloud side.
                    // Holding it used to pin the session forever (lied-about busy).
                    if busy {
                        warn!(
                            "no cloud response for {}s during in-flight job; reconnecting",
                            COMMS_STALE_AFTER.as_secs()
                        );
                    } else {
                        warn!(
                            "no cloud response for {}s; reconnecting",
                            COMMS_STALE_AFTER.as_secs()
                        );
                    }
                    bail!("cloud link stale (no server response)");
                }
            }
            _ = logs_flush.tick() => {
                liveness.tick();
                if crate::cloud_log::is_streaming() {
                    let _ = flush_live_logs(&write).await;
                }
            }
            _ = fabric_flush.tick() => {
                liveness.tick();
                let _ = flush_fabric_outbox(&write).await;
            }
            _ = heartbeat.tick() => {
                liveness.tick();
                crate::state::adopt_update_drain_request();
                {
                    let mut guard = state.lock().await;
                    crate::state::set_reported_active_jobs(guard.active_job_count);
                    if crate::state::update_draining() {
                        // Keep heartbeats advertising idleSlots=0 while an updater waits.
                        guard.cached_idle_slots = 0;
                    }
                }
                let registered = {
                    let mut guard = state.lock().await;
                    guard.tick_vram_lifecycle();
                    guard.registered
                };
                if registered {
                    // Keepalive frame FIRST: never await warm/supervisor work before
                    // putting bytes on the wire (edge proxies idle-close ~100s).
                    send_heartbeat(&state, &write).await?;
                    send_ws_message_timed(&write, Message::Ping(Vec::new())).await?;
                    {
                        let guard = state.lock().await;
                        guard.persist_local_state();
                    }
                    // Cheap stale-counter heal outside the maintenance gate so a
                    // wedged refresh_slot_cache cannot leave maxConcurrentJobs stuck.
                    heal_stale_active_job_count(&state).await;
                    if maintenance_busy
                        .compare_exchange(
                            false,
                            true,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        let state_bg = state.clone();
                        let write_bg = write.clone();
                        let token = config.token.clone();
                        let busy = maintenance_busy.clone();
                        tokio::spawn(async move {
                            let _guard = MaintenanceGuard(busy);
                            {
                                let mut guard = state_bg.lock().await;
                                let hf_token = guard.hf_token.clone();
                                guard.sync_model_weights(hf_token, &token);
                            }
                            refresh_specs_cache(&state_bg).await;
                            refresh_slot_cache(&state_bg).await;
                            refresh_disk_inventory(&state_bg).await;
                            apply_warm_plan(state_bg.clone()).await;
                            let reregister = state_bg.lock().await.needs_reregister();
                            if reregister {
                                if let Err(err) = send_register_message(&state_bg, &write_bg).await {
                                    debug!("background re-register failed: {err:#}");
                                }
                            }
                        });
                    }
                }
            }
            _ = tokio::signal::ctrl_c() => {
                info!("shutting down");
                return Ok(());
            }
        }
    }
}

struct MaintenanceGuard(Arc<AtomicBool>);
impl Drop for MaintenanceGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Clear a leaked `active_job_count` when the supervisor has no checkouts and
/// no busy workers. Runs on the heartbeat path without taking the maintenance
/// gate, so it still works if refresh_slot_cache is wedged.
async fn heal_stale_active_job_count(state: &Arc<Mutex<SessionState>>) {
    let Some(supervisor) = state.lock().await.supervisor.clone() else {
        return;
    };
    let needs = {
        let guard = state.lock().await;
        guard.active_job_count > 0
    };
    if !needs {
        return;
    }
    if supervisor.has_in_flight_work().await {
        return;
    }
    let slots = match tokio::time::timeout(Duration::from_secs(1), supervisor.slot_statuses()).await
    {
        Ok(slots) => slots,
        Err(_) => {
            warn!("stale active_job heal: slot_statuses timed out");
            return;
        }
    };
    if slots.iter().any(|s| s.busy) {
        return;
    }
    let mut guard = state.lock().await;
    if guard.active_job_count == 0 {
        return;
    }
    warn!(
        stale = guard.active_job_count,
        "clearing stale active_job_count; supervisor has no in-flight work"
    );
    guard.active_job_count = 0;
    crate::state::set_reported_active_jobs(0);
    guard.job_state = JobState::Idle;
    guard.active_job_id = None;
    guard.active_model_id = None;
    drop(guard);
    supervisor.cancel_all_invokes().await;
    supervisor.clear_all_job_cancels().await;
}

async fn refresh_slot_cache(state: &Arc<Mutex<SessionState>>) {
    // Restart workers when provider toggles devices, or when live device VRAM
    // has outgrown soft CUDA slot nameplates (see refresh_specs_cache).
    // Claim the pending flag immediately so concurrent refresh callers don't
    // start a second Supervisor::start in parallel.
    let policy = {
        let mut guard = state.lock().await;
        if !guard.pending_supervisor_restart {
            if let Some(specs) = guard.cached_specs() {
                let slot_nameplates: Vec<(String, u32)> = guard
                    .cached_slots
                    .iter()
                    .map(|s| (s.id.clone(), s.vram_gb))
                    .collect();
                if crate::compute_pool::cuda_slots_underreport_device_vram(
                    &slot_nameplates,
                    &specs.compute_devices,
                ) {
                    info!(
                        "compute device VRAM exceeds CUDA slot nameplates; scheduling supervisor rebuild"
                    );
                    guard.pending_supervisor_restart = true;
                }
            }
        }
        if !(guard.pending_supervisor_restart && guard.active_job_count == 0) {
            None
        } else {
            guard.pending_supervisor_restart = false;
            Some(guard.compute_policy.clone())
        }
    };
    if let Some(policy) = policy {
        let specs = match timeout(
            Duration::from_secs(30),
            tokio::task::spawn_blocking(move || SessionState::detect_enabled_devices(&policy)),
        )
        .await
        {
            Ok(Ok(specs)) => Some(specs),
            Ok(Err(_)) | Err(_) => {
                state.lock().await.pending_supervisor_restart = true;
                None
            }
        };
        if let Some(specs) = specs {
            // A job may have started during device detection. Leave the live
            // workers alone until the machine is idle again.
            let previous = {
                let mut guard = state.lock().await;
                if guard.active_job_count > 0 {
                    guard.pending_supervisor_restart = true;
                    None
                } else {
                    guard.supervisor_restarting = true;
                    Some(guard.supervisor.take())
                }
            };
            if let Some(previous) = previous {
                // Stop the old workers before start() reaps by process name.
                // The old order spawned the replacement first, then shutdown()
                // killed every `scalattice-slot-*` — including the new ones.
                // The next job wrote to that dead pipe: Broken pipe (os error
                // 32) on Unix, "The pipe is being closed" (os error 232) on Windows.
                if let Some(prev) = previous {
                    prev.shutdown().await;
                }
                match Supervisor::start(&specs.compute_devices).await {
                    Ok(supervisor) => {
                        let slot = {
                            let mut guard = state.lock().await;
                            guard.supervisor = Some(supervisor.clone());
                            guard.supervisor_restarting = false;
                            guard.supervisor_slot.clone()
                        };
                        if let Some(slot) = slot {
                            *slot.lock().await = supervisor;
                        }
                        info!("compute supervisor restarted (device policy or VRAM nameplate refresh)");
                    }
                    Err(err) => {
                        warn!("supervisor restart failed: {err:#}");
                        let mut guard = state.lock().await;
                        guard.supervisor_restarting = false;
                        guard.pending_supervisor_restart = true;
                    }
                }
            }
        }
    }

    let supervisor = state.lock().await.supervisor.clone();
    let Some(supervisor) = supervisor else {
        return;
    };
    let recovered = supervisor.reconcile_slots().await;
    if recovered > 0 {
        info!(recovered, "supervisor reclaimed stuck compute slot(s)");
    }
    let (catalog, advertised, ram_gb, headroom) = {
        let guard = state.lock().await;
        let advertised = if guard.advertised_models.is_empty() {
            guard
                .model_policy
                .iter()
                .filter(|(_, enabled)| *enabled)
                .map(|(id, _)| id.clone())
                .collect()
        } else {
            guard.advertised_models.clone()
        };
        (
            guard.catalog.clone(),
            advertised,
            guard.live_specs().ram_gb.unwrap_or(16),
            guard.cpu_ram_headroom_gb,
        )
    };
    let live_cuda = match timeout(
        Duration::from_secs(15),
        tokio::task::spawn_blocking(crate::specs::live_cuda_free_vram_by_index),
    )
    .await
    {
        Ok(Ok(map)) => map,
        Ok(Err(_)) | Err(_) => Default::default(),
    };
    supervisor
        .refresh_gpu_occupancy(&catalog, &advertised, ram_gb, headroom, live_cuda)
        .await;
    let slots = supervisor.slot_statuses().await;
    let idle = supervisor.routing_idle_slot_count().await;
    let gpu_occupied = supervisor.gpus_occupied().await;
    let max = supervisor.max_concurrent_jobs().await;
    let loaded = supervisor.loaded_models_union().await;
    let in_flight = supervisor.has_in_flight_work().await;
    let any_slot_busy = slots.iter().any(|s| s.busy);
    let heal_stale = {
        let mut guard = state.lock().await;
        guard.cached_slots = slots;
        guard.cached_idle_slots = idle;
        guard.cached_gpu_occupied = gpu_occupied;
        guard.cached_max_jobs = max;
        guard.cached_loaded_models = loaded;
        // Heal lied-about busy: counter says jobs remain but nothing is checked out
        // and no worker is busy. Orphan `job_cancels` from a wedged/canceled invoke
        // must not keep the machine Busy forever.
        if guard.active_job_count > 0 && !in_flight && !any_slot_busy {
            warn!(
                stale = guard.active_job_count,
                idle, "clearing stale active_job_count; supervisor has no in-flight work"
            );
            guard.active_job_count = 0;
            crate::state::set_reported_active_jobs(0);
            guard.job_state = JobState::Idle;
            guard.active_job_id = None;
            guard.active_model_id = None;
            true
        } else {
            false
        }
    };
    // Cancel / clear outside the session lock — never await supervisor under it.
    if heal_stale {
        supervisor.cancel_all_invokes().await;
        supervisor.clear_all_job_cancels().await;
    }
}

async fn refresh_specs_cache(state: &Arc<Mutex<SessionState>>) {
    let (policy, need_refresh) = {
        let guard = state.lock().await;
        let need = !guard.specs_cache_fresh();
        (guard.compute_policy.clone(), need)
    };
    if !need_refresh {
        return;
    }
    let specs = match timeout(
        Duration::from_secs(30),
        tokio::task::spawn_blocking(move || SessionState::detect_enabled_devices(&policy)),
    )
    .await
    {
        Ok(Ok(specs)) => specs,
        Ok(Err(err)) => {
            warn!("specs refresh task failed: {err:#}");
            return;
        }
        Err(_) => {
            warn!("specs refresh timed out after 30s (nvidia-smi/powershell hung?)");
            return;
        }
    };
    let mut guard = state.lock().await;
    let slot_nameplates: Vec<(String, u32)> = guard
        .cached_slots
        .iter()
        .map(|s| (s.id.clone(), s.vram_gb))
        .collect();
    let needs_vram_rebuild = crate::compute_pool::cuda_slots_underreport_device_vram(
        &slot_nameplates,
        &specs.compute_devices,
    );
    guard.store_specs_cache(specs);
    // Fleet: RTX PRO 4000 Blackwell — procfs/soft 1 GB slots while heartbeats
    // later report 24 GB used-nearly-empty. Rebuild so placement stops refusing
    // 3 GB models with "largest idle card is 1.0 GB".
    if needs_vram_rebuild && !guard.pending_supervisor_restart {
        info!(
            "compute device VRAM now exceeds CUDA slot nameplates; scheduling supervisor rebuild"
        );
        guard.pending_supervisor_restart = true;
    }
}

async fn apply_warm_plan(state: Arc<Mutex<SessionState>>) {
    let (runtime, slot_ids, supervisor) = {
        let guard = state.lock().await;
        if guard.active_job_count > 0 {
            return;
        }
        let config = guard.vram_config();
        if !guard.vram_lifecycle.should_preload(&config) {
            return;
        }
        let Some(supervisor) = guard.supervisor.clone() else {
            return;
        };
        if let Some((runtime, slot_ids)) = guard.instructed_warm_plan() {
            (runtime, slot_ids, supervisor)
        } else if guard.wants_cold_warm_plan() {
            // Server: empty runtime means stay cold (evict unauthorized residents).
            (String::new(), Vec::new(), supervisor)
        } else {
            return;
        }
    };
    if supervisor.has_in_flight_work().await {
        return;
    }
    let state_for_task = state.clone();
    tokio::spawn(async move {
        if state_for_task.lock().await.active_job_count > 0 {
            return;
        }
        if supervisor.has_in_flight_work().await {
            return;
        }
        if supervisor
            .preload_slots(&runtime, &slot_ids)
            .await
            .ok()
            == Some(true)
        {
            let mut guard = state_for_task.lock().await;
            guard.vram_lifecycle.on_vram_loaded();
        }
        refresh_slot_cache(&state_for_task).await;
    });
}

async fn send_register_message(
    state: &Arc<Mutex<SessionState>>,
    write: &SharedWsWrite,
) -> Result<()> {
    // Do not await supervisor restart here: that can stall the WS loop past edge
    // idle timeouts. Slot cache is refreshed on the background maintenance path.
    let register = {
        let mut guard = state.lock().await;
        let models = guard.register_model_ids();
        guard.advertised_models = models.clone();
        let specs = guard.live_specs();
        let runtime = guard.runtime();
        RegisterMessage {
            kind: "register",
            models,
            gpu_name: specs.gpu_name.clone(),
            vram_gb: specs.vram_gb,
            specs: Some(specs),
            runtime: Some(runtime),
        }
    };
    send_ws_message_timed(write, Message::Text(serde_json::to_string(&register)?)).await?;
    Ok(())
}

/// Snapshot has a hole: drop the SKU from offering and resume Hub download.
/// The current generate job must fail so the router can try another machine.
async fn withdraw_incomplete_image_snapshot(
    state: &Arc<Mutex<SessionState>>,
    write: &SharedWsWrite,
    model: &CatalogModel,
) {
    info!(
        model = %model.model_id,
        "image snapshot incomplete; stopping offer and resuming download"
    );
    let token = crate::config::read_saved_agent_token().unwrap_or_default();
    {
        let mut guard = state.lock().await;
        crate::state::set_downloading_model(Some(&model.model_id));
        let hf = guard.hf_token.clone();
        guard.sync_model_weights(hf, &token);
        guard.persist_local_state();
    }
    if let Err(err) = send_register_message(state, write).await {
        warn!("re-register after incomplete image snapshot failed: {err:#}");
    }
}

async fn send_heartbeat(state: &Arc<Mutex<SessionState>>, write: &SharedWsWrite) -> Result<()> {
    // Intentionally light: keepalive must not await supervisor/warm work.
    let (specs, runtime) = {
        let guard = state.lock().await;
        (guard.live_specs(), guard.runtime())
    };
    let hb = serde_json::to_string(&HeartbeatMessage {
        kind: "heartbeat",
        specs: Some(specs),
        runtime: Some(runtime),
    })?;
    send_ws_message_timed(write, Message::Text(hb)).await?;
    Ok(())
}

async fn refresh_disk_inventory(state: &Arc<Mutex<SessionState>>) {
    let snap = tokio::task::spawn_blocking(|| {
        (
            crate::models::list_cached_runtime_models(),
            crate::models::models_cache_disk_gb(),
            crate::models::list_model_disk_status(),
        )
    })
    .await;
    let Ok((ready, disk_gb, model_disk)) = snap else {
        return;
    };
    let mut guard = state.lock().await;
    guard.cached_disk_ready = ready;
    guard.cached_disk_gb = disk_gb;
    guard.cached_model_disk = model_disk;
    guard.disk_inventory_primed = true;
    crate::specs::refresh_disk_full_flag();
    guard.persist_local_state();
}

fn placed_pieces_equivalent(
    a: &[crate::protocol::PlacedPiece],
    b: &[crate::protocol::PlacedPiece],
) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let key = |p: &crate::protocol::PlacedPiece| {
        (
            p.model_id.trim().to_string(),
            p.shard_id.trim().to_string(),
            p.sha256.trim().to_ascii_lowercase(),
            p.filename.trim().to_string(),
        )
    };
    let mut aa: Vec<_> = a.iter().map(key).collect();
    let mut bb: Vec<_> = b.iter().map(key).collect();
    aa.sort();
    bb.sort();
    aa == bb
}

/// SHA-verify lattice GGUFs off the WebSocket select loop.
async fn rebind_lattice_pieces_async(state: &Arc<Mutex<SessionState>>) {
    let targets = {
        let guard = state.lock().await;
        guard.lattice_rebind_targets()
    };
    if targets.is_empty() {
        return;
    }
    let _ = tokio::task::spawn_blocking(move || {
        for model in targets {
            if let Err(err) = crate::lattice_piece::assign_from_catalog(&model) {
                warn!("lattice piece assign for {}: {err:#}", model.model_id);
            }
        }
    })
    .await;
}

/// Best-effort WS write. Returns Ok even if the peer already reset: invoke tasks
/// must not treat a dying socket as a logic failure that races the reconnect loop.
async fn ws_send_text(write: &SharedWsWrite, text: &str) -> Result<()> {
    match timeout(WS_WRITE_TIMEOUT, async {
        write
            .lock()
            .await
            .send(Message::Text(text.to_string()))
            .await
    })
    .await
    {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => {
            let msg = err.to_string().to_lowercase();
            if msg.contains("closed")
                || msg.contains("reset")
                || msg.contains("broken pipe")
                || msg.contains("connection")
            {
                debug!("websocket write skipped (connection closing): {err}");
                Ok(())
            } else {
                Err(err.into())
            }
        }
        Err(_) => {
            debug!("websocket write timed out (network likely dropped)");
            Ok(())
        }
    }
}

async fn handle_server_message(
    config: &AgentConfig,
    state: &Arc<Mutex<SessionState>>,
    write: &SharedWsWrite,
    msg: Message,
) -> Result<()> {
    match msg {
        Message::Text(text) => {
            state.lock().await.touch_server_activity();
            let data = text.as_bytes();
            let env = parse_envelope(data)?;
            match env.kind.as_str() {
                "ready" => {
                    let ready = parse_ready(data)?;
                    info!("assigned node {}", ready.node_id);
                    let canceled = {
                        let supervisor = state.lock().await.supervisor.clone();
                        if let Some(supervisor) = supervisor {
                            let n = supervisor
                                .cancel_all_invokes_and_drain(Duration::from_secs(20))
                                .await;
                            if n > 0 {
                                info!(canceled = n, "canceled orphan invoke(s) from prior session");
                            }
                            n
                        } else {
                            0
                        }
                    };
                    let hf_token = ready.hugging_face_token.clone();
                    let cancelled_install = {
                        let mut guard = state.lock().await;
                        guard.node_id = Some(ready.node_id.clone());
                        guard.apply_compute_devices(&ready.compute_devices);
                        guard.apply_max_completion_tokens(ready.max_completion_tokens);
                        guard.cpu_ram_headroom_gb = ready.cpu_ram_headroom_gb;
                        guard.apply_cloud_ws_max_bytes(ready.max_ws_message_bytes);
                        guard.apply_runtime_policy(ready.agent_runtime_policy.as_ref());
                        // Catalog before policy: policy sync reads the catalog.
                        guard.catalog = ready.catalog.clone();
                        let cancelled = guard.apply_model_policy(&ready.enabled_models);
                        let _ = guard.apply_placed_pieces(ready.placed_pieces.clone());
                        guard.warm_runtime_model = ready
                            .warm_runtime_model
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string());
                        guard.warm_slot_ids = ready.warm_slot_ids.clone().map(|ids| {
                            ids.into_iter()
                                .map(|id| id.trim().to_string())
                                .filter(|id| !id.is_empty())
                                .collect()
                        });
                        guard.last_sync_token = None;
                        guard.apply_schedule(ready.schedule.clone());
                        let wait_flag = if cancelled {
                            Some(guard.sync_in_flight.clone())
                        } else {
                            None
                        };
                        wait_flag
                    };
                    // Register immediately so the session stays alive. Catalog cancel
                    // wait + lattice SHA + weight sync + warm run in the background so
                    // this WS select branch cannot stall heartbeats for up to 90s.
                    send_register_message(state, write).await?;
                    let state_bg = state.clone();
                    let write_bg = write.clone();
                    let token_bg = config.token.clone();
                    tokio::spawn(async move {
                        if let Some(flag) = cancelled_install {
                            wait_for_catalog_sync_idle(&flag).await;
                        }
                        rebind_lattice_pieces_async(&state_bg).await;
                        {
                            let mut guard = state_bg.lock().await;
                            guard.sync_model_weights(hf_token, &token_bg);
                            guard.persist_local_state();
                        }
                        refresh_disk_inventory(&state_bg).await;
                        refresh_slot_cache(&state_bg).await;
                        // A reconnect that killed a live job must not immediately mmap
                        // another GGUF beside the dying worker (16 GB WS reset).
                        if canceled == 0 {
                            apply_warm_plan(state_bg.clone()).await;
                        }
                        if state_bg.lock().await.needs_reregister() {
                            if let Err(err) = send_register_message(&state_bg, &write_bg).await {
                                debug!("post-ready re-register failed: {err:#}");
                            }
                        }
                    });
                }
                "registered" => {
                    let reg = parse_registered(data)?;
                    {
                        let mut guard = state.lock().await;
                        guard.registered = true;
                        guard.node_id = Some(reg.node_id.clone());
                        guard.advertised_models = reg.models.clone();
                        guard.persist_local_state();
                    }
                    let runtime = state.lock().await.runtime();
                    info!(
                        "registered · node {} · models: {} · {}",
                        reg.node_id,
                        reg.models.join(", "),
                        runtime.status_label
                    );
                }
                "invoke" => {
                    let invoke = match parse_invoke(data) {
                        Ok(msg) => msg,
                        Err(err) => {
                            warn!("malformed invoke (keeping socket): {err:#}");
                            let id = crate::protocol::peek_invoke_id(data);
                            if !id.is_empty() {
                                let msg = InvokeErrorMessage {
                                    kind: "invoke_error",
                                    id,
                                    error: "invalid_invoke".into(),
                                    detail: Some(err.to_string()),
                                
                                    slot_id: None,
                                };
                                let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                            }
                            return Ok(());
                        }
                    };
                    let state = state.clone();
                    let write = write.clone();
                    tokio::spawn(async move {
                        if let Err(err) = respond_invoke(&state, &write, invoke).await {
                            warn!("invoke task failed: {err:#}");
                            let code = invoke_error_code(&err);
                            if !crate::invoke_code::code_of(&err).is_benign() {
                                state::record_inference_failure(code, &format!("{err:#}"));
                            }
                        }
                    });
                }
                "invoke_cancel" => {
                    if let Ok(msg) = parse_invoke_cancel(data) {
                        let supervisor = state.lock().await.supervisor.clone();
                        if let Some(supervisor) = supervisor {
                            if supervisor.cancel_invoke(&msg.id).await {
                                info!("canceled in-flight invoke {}", msg.id);
                            } else {
                                debug!("invoke_cancel for unknown/finished job {}", msg.id);
                            }
                        }
                    }
                }
                "fabric_offer" | "fabric_ready" | "fabric_reject" | "fabric_frame" | "fabric_close" => {
                    let kind = env.kind.clone();
                    let value: serde_json::Value = match serde_json::from_slice(data) {
                        Ok(v) => v,
                        Err(err) => {
                            warn!("malformed fabric message ({kind}): {err}");
                            return Ok(());
                        }
                    };
                    if let Err(err) = crate::llm::handle_fabric_message(&kind, &value) {
                        warn!("fabric handler ({kind}): {err:#}");
                    }
                    let _ = flush_fabric_outbox(write).await;
                }
                "invoke_split" => {
                    let invoke = match parse_invoke_split(data) {
                        Ok(msg) => msg,
                        Err(err) => {
                            warn!("malformed invoke_split (keeping socket): {err:#}");
                            let id = crate::protocol::peek_invoke_id(data);
                            if !id.is_empty() {
                                let msg = InvokeErrorMessage {
                                    kind: "invoke_error",
                                    id,
                                    error: "invalid_invoke".into(),
                                    detail: Some(err.to_string()),
                                
                                    slot_id: None,
                                };
                                let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                            }
                            return Ok(());
                        }
                    };
                    let state = state.clone();
                    let write = write.clone();
                    tokio::spawn(async move {
                        if let Err(err) = respond_invoke_split(&state, &write, invoke).await {
                            warn!("invoke_split task failed: {err:#}");
                            let code = invoke_error_code(&err);
                            if !crate::invoke_code::code_of(&err).is_benign() {
                                state::record_inference_failure(code, &format!("{err:#}"));
                            }
                        }
                    });
                }
                "invoke_split_state_chunk" => {
                    match parse_invoke_split_state_chunk(data) {
                        Ok(chunk) => {
                            if let Err(err) =
                                state.lock().await.push_inbound_split_chunk(&chunk)
                            {
                                warn!(
                                    "split state chunk {} rejected: {err:#}",
                                    chunk.id
                                );
                            }
                        }
                        Err(err) => {
                            warn!("malformed invoke_split_state_chunk (keeping socket): {err:#}");
                        }
                    }
                }
                "pong" | "policy" => {
                        if let Ok(pong) = parse_pong(data) {
                        if let Some(groups) = pong.blocked_slots.as_ref() {
                            let supervisor = state.lock().await.supervisor.clone();
                            if let Some(supervisor) = supervisor {
                                let pairs = groups
                                    .iter()
                                    .map(|group| (group.model_id.clone(), group.slot_ids.clone()))
                                    .collect();
                                supervisor.apply_server_blocks(Some(pairs)).await;
                            }
                        }
                        let purge_requested = !pong.purge_models.is_empty();
                        let catalog_updated = pong.catalog.is_some();
                        let hf_token = pong.hugging_face_token.clone();
                        let (_transition, wait_sync, need_lattice_rebind) = {
                            let mut guard = state.lock().await;
                            guard.apply_compute_devices(&pong.compute_devices);
                            let mut need_rebind = false;
                            if let Some(catalog) = pong.catalog.clone() {
                                need_rebind |= guard.apply_catalog(catalog, pong.cpu_ram_headroom_gb);
                            }
                            guard.apply_cloud_ws_max_bytes(pong.max_ws_message_bytes);
                            guard.apply_runtime_policy(pong.agent_runtime_policy.as_ref());
                            let cancelled_policy = guard.apply_model_policy(&pong.enabled_models);
                            if let Some(pieces) = pong.placed_pieces.clone() {
                                need_rebind |= guard.apply_placed_pieces(pieces);
                            }
                            let cancelled_purge =
                                guard.cancel_installs_for_purge(&pong.purge_models);
                            guard.apply_max_completion_tokens(pong.max_completion_tokens);
                            if let Some(raw) = pong.warm_runtime_model.as_deref() {
                                let trimmed = raw.trim();
                                guard.warm_runtime_model = if trimmed.is_empty() {
                                    None
                                } else {
                                    Some(trimmed.to_string())
                                };
                            }
                            if let Some(ids) = pong.warm_slot_ids.clone() {
                                guard.warm_slot_ids = Some(
                                    ids.into_iter()
                                        .map(|id| id.trim().to_string())
                                        .filter(|id| !id.is_empty())
                                        .collect(),
                                );
                            }
                            let transition = guard.apply_schedule(pong.schedule.clone());
                            let wait_sync = if cancelled_policy || cancelled_purge {
                                Some(guard.sync_in_flight.clone())
                            } else {
                                None
                            };
                            (transition, wait_sync, need_rebind)
                        };
                        let trash = {
                            let mut guard = state.lock().await;
                            // Purge only after the cancelled download has closed its file.
                            // Renaming the directory while the writer is still open leaves
                            // the download filling a deleted inode.
                            let trash = if wait_sync.is_none() {
                                guard.apply_purge_models(&pong.purge_models)
                            } else {
                                Vec::new()
                            };
                            if wait_sync.is_none() {
                                guard.sync_model_weights(hf_token.clone(), &config.token);
                            }
                            guard.tick_vram_lifecycle();
                            guard.persist_local_state();
                            trash
                        };
                        if let Some(flag) = wait_sync {
                            let state_sync = state.clone();
                            let token_sync = config.token.clone();
                            let purge_models = pong.purge_models.clone();
                            tokio::spawn(async move {
                                wait_for_catalog_sync_idle(&flag).await;
                                let trash = {
                                    let mut guard = state_sync.lock().await;
                                    let trash = guard.apply_purge_models(&purge_models);
                                    guard.sync_model_weights(hf_token, &token_sync);
                                    guard.persist_local_state();
                                    trash
                                };
                                spawn_delete_staged_dirs(trash);
                            });
                        }
                        spawn_delete_staged_dirs(trash);
                        // Lattice SHA + warm preload stay off the WS select task.
                        let state_warm = state.clone();
                        tokio::spawn(async move {
                            if need_lattice_rebind {
                                rebind_lattice_pieces_async(&state_warm).await;
                            }
                            apply_warm_plan(state_warm).await;
                        });
                        if state.lock().await.needs_reregister() {
                            send_register_message(state, write).await?;
                        } else if catalog_updated {
                            // Catalog push: advertise ASAP. Do NOT heartbeat solely for
                            // purge_requested — staged deletes are async and the disk
                            // inventory is still stale, so the next pong would still list
                            // the same purges and we'd tight-loop platform heartbeats.
                            send_heartbeat(state, write).await?;
                        } else if purge_requested {
                            // Let the regular 12s heartbeat carry the post-purge disk view.
                            debug!("purge requested; waiting for staged delete before re-heartbeat");
                        }
                    }
                }
                "error" => {
                    let err = parse_error(data)?;
                    let message = err
                        .get("error")
                        .and_then(|v| v.as_str())
                        .unwrap_or("unknown error");
                    if is_token_auth_error(message) {
                        return Err(anyhow!(
                            "server error: {message} (token {})",
                            token_snippet(&config.token)
                        ));
                    }
                    if message == ALREADY_CONNECTED {
                        return Err(anyhow!("{ALREADY_CONNECTED}"));
                    }
                    return Err(anyhow!("server error: {message}"));
                }
                "logs_subscribe" => {
                    if let Ok(msg) = serde_json::from_slice::<LogsSubscribeMessage>(data) {
                        handle_logs_subscribe(&write, &msg.action, msg.verbose).await?;
                    }
                }
                "control" => {
                    if let Ok(msg) = serde_json::from_slice::<ControlMessage>(data) {
                        handle_remote_control(&state, &write, &msg.action).await?;
                    }
                }
                other => {
                    info!("ignored message type: {other}");
                }
            }
        }
        Message::Ping(payload) => {
            // Proxy/WebSocket pings are not Cloud application activity.
            send_ws_message_timed(write, Message::Pong(payload)).await?;
        }
        Message::Pong(_) => {}
        Message::Close(_) => bail!("server closed websocket"),
        _ => {}
    }
    Ok(())
}

async fn handle_logs_subscribe(write: &SharedWsWrite, action: &str, verbose: bool) -> Result<()> {
    let action = action.trim().to_ascii_lowercase();
    if action == "unsubscribe" || action == "stop" || action == "off" {
        if crate::cloud_log::is_streaming() {
            crate::cloud_log::set_streaming(false);
            info!("cloud log streaming stopped");
        }
        return Ok(());
    }
    let was_streaming = crate::cloud_log::is_streaming();
    let prev_verbose = crate::cloud_log::is_streaming_verbose();
    crate::cloud_log::set_streaming(true);
    crate::cloud_log::set_streaming_verbose(verbose);
    // Verbose toggles (and reconnect resumes) re-subscribe often; only log edges
    // so the dashboard is not flooded with start/stop noise between jobs.
    if !was_streaming {
        info!(
            "cloud log streaming started ({})",
            if verbose { "verbose" } else { "simplified" }
        );
    } else if prev_verbose != verbose {
        info!(
            "cloud log mode → {}",
            if verbose { "verbose" } else { "simplified" }
        );
    }
    let lines: Vec<LogsLinePayload> = crate::cloud_log::snapshot(verbose)
        .into_iter()
        .map(|l| LogsLinePayload {
            ts_ms: l.ts_ms,
            level: l.level,
            msg: l.msg,
        })
        .collect();
    // Snapshot already includes the "started" line; drop pending so the next
    // live flush does not send the same line again (duplicate on the dashboard).
    let _ = crate::cloud_log::drain_pending();
    let batch = LogsBatchMessage {
        kind: "logs_batch",
        mode: "snapshot",
        lines,
    };
    let _ = ws_send_text(write, &serde_json::to_string(&batch)?).await;
    Ok(())
}

async fn flush_fabric_outbox(write: &SharedWsWrite) -> Result<()> {
    let msgs = crate::llm::drain_fabric_outbox();
    let started = Instant::now();
    for (idx, msg) in msgs.iter().enumerate() {
        let text = serde_json::to_string(msg)?;
        if let Err(err) = ws_send_text(write, &text).await {
            warn!("fabric frame send failed: {err:#}");
            crate::llm::requeue_fabric_outbox(msgs[idx..].to_vec());
            return Ok(());
        }
        // A long flush used to hold the websocket loop past the 180s wedge
        // exit, which restarted the agent in the middle of a shard upload.
        EVENT_LOOP_LAST_TICK_MS.store(liveness_now_ms(), Ordering::Relaxed);
        if started.elapsed() >= Duration::from_millis(200) && idx + 1 < msgs.len() {
            crate::llm::requeue_fabric_outbox(msgs[idx + 1..].to_vec());
            break;
        }
    }
    Ok(())
}

async fn flush_live_logs(write: &SharedWsWrite) -> Result<()> {
    let pending = crate::cloud_log::drain_pending();
    if pending.is_empty() {
        return Ok(());
    }
    let lines: Vec<LogsLinePayload> = pending
        .into_iter()
        .map(|l| LogsLinePayload {
            ts_ms: l.ts_ms,
            level: l.level,
            msg: l.msg,
        })
        .collect();
    let batch = LogsBatchMessage {
        kind: "logs_batch",
        mode: "live",
        lines,
    };
    let _ = ws_send_text(write, &serde_json::to_string(&batch)?).await;
    Ok(())
}

async fn handle_remote_control(
    state: &Arc<Mutex<SessionState>>,
    write: &SharedWsWrite,
    action: &str,
) -> Result<()> {
    let action = action.trim().to_ascii_lowercase();
    match action.as_str() {
        "cancel_jobs" | "stop_jobs" => {
            let supervisor = state.lock().await.supervisor.clone();
            let canceled = if let Some(ref supervisor) = supervisor {
                let n = supervisor.cancel_all_invokes().await;
                tokio::time::sleep(Duration::from_millis(500)).await;
                let recovered = supervisor.reconcile_slots().await;
                if recovered > 0 {
                    info!(recovered, "reclaimed slot(s) after cancel_jobs");
                }
                n
            } else {
                0
            };
            // Drop lied session counters if supervisor is idle.
            let clear_counter = match &supervisor {
                Some(supervisor) => !supervisor.has_in_flight_work().await,
                None => true,
            };
            if clear_counter {
                let mut guard = state.lock().await;
                guard.active_job_count = 0;
                crate::state::set_reported_active_jobs(0);
                guard.job_state = JobState::Idle;
                guard.active_job_id = None;
                guard.active_model_id = None;
            }
            let ack = ControlAckMessage {
                kind: "control_ack",
                action: "cancel_jobs".to_string(),
                ok: true,
                detail: Some(format!("Canceled {canceled} in-flight job(s)")),
            };
            let _ = ws_send_text(write, &serde_json::to_string(&ack)?).await;
            info!("remote control: cancel_jobs ({canceled})");
        }
        "restart" => {
            if !crate::state::begin_lifecycle_control() {
                let ack = ControlAckMessage {
                    kind: "control_ack",
                    action: "restart".to_string(),
                    ok: true,
                    detail: Some("Restart already in progress.".to_string()),
                };
                let _ = ws_send_text(write, &serde_json::to_string(&ack)?).await;
                return Ok(());
            }
            // Clear tray "connected/Ready" immediately so a failed handoff cannot
            // leave the UI claiming cloud is up (fleet: DESKTOP-SJVL4OL).
            crate::state::mark_disconnected(Some("Restarting…".to_string()));
            let ack = ControlAckMessage {
                kind: "control_ack",
                action: "restart".to_string(),
                ok: true,
                detail: Some("Restarting agent…".to_string()),
            };
            let _ = ws_send_text(write, &serde_json::to_string(&ack)?).await;
            info!("remote control: restart requested");
            // Detach so the WS ack can flush before this process is replaced.
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(400)).await;
                match tokio::task::spawn_blocking(|| {
                    crate::service::restart_runtime_from_saved_token()
                })
                .await
                {
                    Ok(Ok(())) => {
                        // Helper (Windows) or systemd (Linux) brings us back; exit.
                        // Must reap workers first: process::exit skips kill_on_drop.
                        info!("remote control: restart scheduled; exiting");
                        crate::service::prepare_process_exit_cleanup();
                        std::process::exit(0);
                    }
                    Ok(Err(err)) => {
                        crate::state::end_lifecycle_control();
                        crate::state::mark_disconnected(Some(format!(
                            "restart failed: {err:#}"
                        )));
                        warn!("remote restart failed: {err:#}");
                    }
                    Err(err) => {
                        crate::state::end_lifecycle_control();
                        crate::state::mark_disconnected(Some(format!(
                            "restart failed: {err:#}"
                        )));
                        warn!("remote restart task failed: {err:#}");
                    }
                }
            });
        }
        "update" => {
            if !crate::state::begin_lifecycle_control() {
                let ack = ControlAckMessage {
                    kind: "control_ack",
                    action: "update".to_string(),
                    ok: true,
                    detail: Some("Update already in progress.".to_string()),
                };
                let _ = ws_send_text(write, &serde_json::to_string(&ack)?).await;
                return Ok(());
            }
            let ack = ControlAckMessage {
                kind: "control_ack",
                action: "update".to_string(),
                ok: true,
                detail: Some("Checking for agent update…".to_string()),
            };
            let _ = ws_send_text(write, &serde_json::to_string(&ack)?).await;
            info!("remote control: update requested");
            let write = write.clone();
            tokio::spawn(async move {
                let result = async {
                    let outcome = crate::update::check_for_update().await?;
                    if !outcome.info().update_available {
                        anyhow::Ok((
                            false,
                            format!("Already on latest ({})", outcome.info().current_version),
                        ))
                    } else {
                        let latest = outcome.info().latest_version.clone();
                        crate::update::install_latest_update().await?;
                        anyhow::Ok((true, format!("Updated to {latest}; restarting…")))
                    }
                }
                .await;
                match result {
                    Ok((will_restart, detail)) => {
                        let ack = ControlAckMessage {
                            kind: "control_ack",
                            action: "update".to_string(),
                            ok: true,
                            detail: Some(detail),
                        };
                        let _ =
                            ws_send_text(&write, &serde_json::to_string(&ack).unwrap_or_default())
                                .await;
                        if will_restart {
                            tokio::time::sleep(Duration::from_millis(800)).await;
                            // Linux: systemctl restart is atomic (systemd respawns).
                            // macOS: must not launchctl bootout from inside the job  - 
                            // that unloads it and the agent never comes back. The
                            // macOS helper kickstarts in-place (or KeepAlive after exit).
                            match tokio::task::spawn_blocking(|| {
                                crate::service::restart_runtime_from_saved_token()
                            })
                            .await
                            {
                                Ok(Ok(())) => {}
                                Ok(Err(err)) => {
                                    warn!("post-update restart failed (exiting anyway): {err:#}");
                                }
                                Err(err) => {
                                    warn!(
                                        "post-update restart task failed (exiting anyway): {err:#}"
                                    );
                                }
                            }
                            // process::exit skips Drop — reap CUDA workers or they orphan.
                            crate::service::prepare_process_exit_cleanup();
                            std::process::exit(0);
                        }
                        crate::state::end_lifecycle_control();
                    }
                    Err(err) => {
                        crate::state::end_update_drain();
                        crate::state::end_lifecycle_control();
                        warn!("remote update failed: {err:#}");
                        let ack = ControlAckMessage {
                            kind: "control_ack",
                            action: "update".to_string(),
                            ok: false,
                            detail: Some(format!("{err:#}").chars().take(240).collect()),
                        };
                        let _ =
                            ws_send_text(&write, &serde_json::to_string(&ack).unwrap_or_default())
                                .await;
                    }
                }
            });
        }
        other => {
            let ack = ControlAckMessage {
                kind: "control_ack",
                action: other.to_string(),
                ok: false,
                detail: Some("Unknown control action".to_string()),
            };
            let _ = ws_send_text(write, &serde_json::to_string(&ack)?).await;
        }
    }
    Ok(())
}

async fn respond_invoke(
    state: &Arc<Mutex<SessionState>>,
    write: &SharedWsWrite,
    invoke: crate::protocol::InvokeMessage,
) -> Result<()> {
    info!(
        "invoke {} · model {} · runtime {} · stream={}",
        invoke.id, invoke.model_id, invoke.runtime_model, invoke.stream
    );
    if !invoke.lattice_ticket.trim().is_empty() {
        if let Err(err) = crate::lattice_ticket::verify_ticket(
            invoke.lattice_ticket.trim(),
            &invoke.model_id,
            invoke.lattice_shard_id.trim(),
            invoke.lattice_sha256.trim(),
        ) {
            warn!("lattice ticket rejected for invoke {}: {err:#}", invoke.id);
            let msg = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke.id.clone(),
                error: if err.to_string().contains("lattice_ticket_secret_unset") {
                    "lattice_ticket_secret_unset".into()
                } else {
                    "lattice_ticket_invalid".into()
                },
                detail: Some(err.to_string()),
                slot_id: None,
            };
            let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
            return Ok(());
        }
        if !invoke.lattice_shard_id.trim().is_empty() {
            if let Err(err) = crate::lattice_piece::admit_for_invoke(
                &invoke.model_id,
                &invoke.runtime_model,
                invoke.lattice_shard_id.trim(),
                invoke.lattice_sha256.trim(),
            ) {
                warn!(
                    "lattice piece admit for invoke {} shard={}: {err:#}",
                    invoke.id, invoke.lattice_shard_id
                );
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke.id.clone(),
                    error: "lattice_piece_rejected".into(),
                    detail: Some(err.to_string()),
                    slot_id: None,
                };
                let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                return Ok(());
            }
        }
    }
    // Push the invoke line to live cloud logs immediately (don't wait for the 1s ticker).
    let _ = flush_live_logs(write).await;

    let (supervisor, catalog_model, runtime_model, ram_gb, headroom, max_tokens, hf_token, mut job_lease) = {
        let mut guard = state.lock().await;
        crate::state::adopt_update_drain_request();
        if guard.supervisor_restarting {
            let msg = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke.id.clone(),
                error: "agent_busy".to_string(),
                detail: Some(
                    "agent_busy: compute workers are restarting; try another machine".to_string(),
                ),
                slot_id: None,
            };
            let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
            return Ok(());
        }
        if crate::state::update_draining() {
            let msg = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke.id.clone(),
                error: "agent_busy".to_string(),
                detail: Some("agent_busy: agent is draining for an update".to_string()),
                slot_id: None,
            };
            let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
            return Ok(());
        }
        let max_jobs = guard.cached_max_jobs.max(1);
        if guard.active_job_count >= max_jobs {
            // Defense in depth: router claim can free while we still run stragglers.
            let msg = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke.id.clone(),
                error: "agent_busy".to_string(),
                detail: Some("agent_busy: max concurrent jobs reached".to_string()),
                slot_id: None,
            };
            let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
            return Ok(());
        }
        guard.active_job_count = guard.active_job_count.saturating_add(1);
        crate::state::set_reported_active_jobs(guard.active_job_count);
        guard.job_state = JobState::Busy;
        guard.active_job_id = Some(invoke.id.clone());
        guard.active_model_id = Some(invoke.model_id.clone());
        if guard.cached_idle_slots > 0 {
            guard.cached_idle_slots = guard.cached_idle_slots.saturating_sub(1);
        }
        guard.vram_lifecycle.on_job_started();
        let lease = ActiveJobLease::new(state.clone());
        let supervisor = guard
            .supervisor
            .clone()
            .context("compute supervisor not started")?;
        let (catalog_model, runtime_model) =
            guard.resolve_invoke_catalog(&invoke.model_id, &invoke.runtime_model);
        let specs = guard.enabled_devices();
        let ram_gb = specs.ram_gb.or(detect_ram_gb()).unwrap_or(0);
        let headroom = guard.cpu_ram_headroom_gb;
        let max_tokens = guard.effective_max_tokens(invoke.max_tokens);
        let hf_token = guard.effective_hf_token(None);
        (
            supervisor,
            catalog_model,
            runtime_model,
            ram_gb,
            headroom,
            max_tokens,
            hf_token,
            lease,
        )
    };
    // Do not heartbeat per-invoke: under concurrency that floods the WS with
    // heartbeat/pong/policy traffic and resets the provider connection.

    let invoke_id = invoke.id.clone();
    let stream = invoke.stream;

    let result = async {
        let write_delta = write.clone();
        let invoke_id_cb = invoke_id.clone();
        let (delta_tx, mut delta_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let delta_writer = tokio::spawn(async move {
            while let Some(text) = delta_rx.recv().await {
                let _ = write_delta.lock().await.send(Message::Text(text)).await;
            }
        });
        let delta_tx_cb = delta_tx.clone();
        let supervisor_progress = supervisor.clone();
        let on_delta: Option<Box<dyn FnMut(String) + Send>> =
            Some(Box::new(move |delta: String| {
                let invoke_id = invoke_id_cb.clone();
                let forward_tokens = stream;
                let text = if let Some(rest) = delta.strip_prefix('\u{1e}') {
                    let mut parts = rest.split('\u{1e}');
                    let phase = parts.next().unwrap_or("working").to_string();
                    let pct = parts
                        .next()
                        .and_then(|s| s.parse::<f32>().ok())
                        .filter(|v| *v >= 0.0);
                    if let Some(p) = pct {
                        supervisor_progress.note_job_progress(&invoke_id, &phase, p);
                    }
                    serde_json::to_string(&crate::protocol::InvokeProgressMessage {
                        kind: "invoke_progress",
                        id: invoke_id,
                        phase,
                        pct,
                    })
                } else if delta.is_empty() || !forward_tokens {
                    serde_json::to_string(&crate::protocol::InvokeProgressMessage {
                        kind: "invoke_progress",
                        id: invoke_id,
                        phase: if delta.is_empty() {
                            "working".into()
                        } else {
                            "decode".into()
                        },
                        pct: None,
                    })
                } else {
                    serde_json::to_string(&InvokeDeltaMessage {
                        kind: "invoke_delta",
                        id: invoke_id,
                        delta,
                    })
                };
                if let Ok(text) = text {
                    let _ = delta_tx_cb.send(text);
                }
            }));

        if let Some((code, detail)) = catalog_model.invoke_job_kind_error(&invoke.job_kind) {
            let msg = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke_id.clone(),
                error: code.to_string(),
                detail: Some(detail.to_string()),
            
                slot_id: None,
            };
            drop(delta_tx);
            let _ = delta_writer.await;
            let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
            return Ok(());
        }

        if catalog_model.is_tts_job() {
            let text = if !invoke.prompt.trim().is_empty() {
                invoke.prompt.clone()
            } else {
                invoke
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .map(|m| m.content.clone())
                    .unwrap_or_default()
            };
            let stream_audio = invoke.stream;
            let audio_tx = delta_tx.clone();
            let audio_id = invoke_id.clone();
            let mut forward_audio = if stream_audio {
                Some(move |chunk: &[u8]| {
                    if chunk.is_empty() {
                        return;
                    }
                    use base64::Engine as _;
                    let Ok(text) = serde_json::to_string(
                        &crate::protocol::InvokeAudioDeltaMessage {
                            kind: "invoke_audio_delta",
                            id: audio_id.clone(),
                            data: base64::engine::general_purpose::STANDARD.encode(chunk),
                        },
                    ) else {
                        return;
                    };
                    let _ = audio_tx.send(text);
                })
            } else {
                None
            };
            let on_chunk: Option<&mut (dyn FnMut(&[u8]) + Send)> = match forward_audio.as_mut() {
                Some(cb) => Some(cb),
                None => None,
            };
            let tts_out = if !crate::tts::tts_weights_ready(&catalog_model) {
                Err(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::ModelNotInstalled,
                    "Speech weights are incomplete. This machine will fill missing files."
                        .to_string(),
                ))
            } else if !crate::tts::runner::runtime_available(&catalog_model) {
                Err(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::TtsRuntimeMissing,
                    "no speech runner for this model. Speech models are GGUF and run through llama-tts (scripts/build-tts.sh)."
                        .to_string(),
                ))
            } else {
                let started = std::time::Instant::now();
                let pin = invoke.preferred_slot_id.trim();
                let pin = if pin.is_empty() { None } else { Some(pin) };
                supervisor
                    .invoke_tts(
                        &invoke.id,
                        &catalog_model,
                        crate::tts::TtsJob {
                            text,
                            voice: invoke.voice.clone(),
                            speed: invoke.speed,
                            model: catalog_model.clone(),
                        },
                        ram_gb,
                        headroom,
                        pin,
                        on_chunk,
                    )
                    .await
                    .map(|(out, slot)| (out, started.elapsed().as_millis() as u64, slot))
            };
            drop(forward_audio);
            drop(delta_tx);
            let _ = delta_writer.await;
            match tts_out {
                Ok((out, total_ms, slot_id)) => {
                    info!(
                        chars = out.characters,
                        seconds = out.seconds,
                        "invoke {} tts completed",
                        invoke_id
                    );
                    let result = InvokeResultMessage {
                        kind: "invoke_result",
                        id: invoke_id.clone(),
                        content: String::new(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        images: Vec::new(),
                        image_count: 0,
                        // Chunks already went out as invoke_audio_delta. The full clip
                        // would repeat them and can blow the socket limit.
                        audio: if stream_audio {
                            None
                        } else {
                            use base64::Engine as _;
                            Some(crate::protocol::GeneratedAudio {
                                mime: "audio/wav".to_string(),
                                data: base64::engine::general_purpose::STANDARD
                                    .encode(&out.wav),
                            })
                        },
                        audio_seconds: out.seconds,
                        characters: out.characters,
                        timings: Some(InvokeTimings {
                            total_ms: Some(total_ms),
                            ..Default::default()
                        }),
                        slot_id: Some(slot_id),
                    };
                    return ws_send_text(write, &serde_json::to_string(&result)?).await;
                }
                Err(err) => {
                    let code = invoke_error_code(&err);
                    if code == "model_not_installed" {
                        info!("invoke {} tts not installed: {err:#}", invoke_id);
                    } else {
                        warn!("tts invoke failed: {err:#}");
                        state::record_inference_failure(code, &format!("{err:#}"));
                    }
                    let msg = InvokeErrorMessage {
                        kind: "invoke_error",
                        id: invoke_id.clone(),
                        error: code.to_string(),
                        detail: Some(crate::protocol::cloud_invoke_error_detail(&err)),
                        slot_id: None,
                    };
                    let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                    return Ok(());
                }
            }
        }

        if catalog_model.is_image_job() {
            if invoke.stream {
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke_id.clone(),
                    error: "image_stream_unsupported".to_string(),
                    detail: Some("Image generation does not stream.".to_string()),
                
                    slot_id: None,
                };
                drop(delta_tx);
                let _ = delta_writer.await;
                let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                return Ok(());
            }
            let prompt = if !invoke.prompt.trim().is_empty() {
                invoke.prompt.clone()
            } else {
                invoke
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "user")
                    .map(|m| m.content.clone())
                    .unwrap_or_default()
            };
            let repo = catalog_model
                .weights
                .as_ref()
                .map(|w| w.repo.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_default();
            let named_file = catalog_model
                .weights
                .as_ref()
                .is_some_and(|w| !w.filename.trim().is_empty());
            if repo.is_empty() && !named_file {
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke_id.clone(),
                    error: "model_load_failed".to_string(),
                    detail: Some(
                        "Catalog image models need weights.filename (a checkpoint) or a Hugging Face repo."
                            .to_string(),
                    ),
                
                    slot_id: None,
                };
                drop(delta_tx);
                let _ = delta_writer.await;
                let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                return Ok(());
            }
            if !crate::image::image_weights_ready(&catalog_model) {
                withdraw_incomplete_image_snapshot(state, write, &catalog_model).await;
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke_id.clone(),
                    error: "model_not_installed".to_string(),
                    detail: Some(format!(
                        "Image checkpoint is incomplete for {repo}. This machine will fill missing files."
                    )),
                
                    slot_id: None,
                };
                drop(delta_tx);
                let _ = delta_writer.await;
                let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                return Ok(());
            }
            let revision = catalog_model
                .weights
                .as_ref()
                .map(|w| w.revision.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "main".to_string());
            let n = if invoke.n == 0 {
                1
            } else {
                invoke.n.min(catalog_model.image_max_n())
            };
            let input_images: Vec<_> = invoke
                .input_images
                .iter()
                .take(4)
                .filter(|img| !img.data.trim().is_empty())
                .map(|img| crate::protocol::GeneratedImage {
                    mime: img.mime.clone(),
                    data: img.data.clone(),
                })
                .collect();
            let (width, height) = crate::image::resolve_image_job_size(
                &repo,
                invoke.width,
                invoke.height,
                !input_images.is_empty(),
            );
            let job = crate::image::ImageJob {
                prompt,
                width,
                height,
                n,
                seed: invoke.seed,
                repo,
                revision,
                hf_token,
                input_images,
            };
            let image_out = supervisor
                .invoke_image(
                    &invoke.id,
                    &catalog_model,
                    job,
                    ram_gb,
                    headroom,
                    on_delta,
                    {
                        let pin = invoke.preferred_slot_id.trim();
                        if pin.is_empty() {
                            None
                        } else {
                            Some(pin)
                        }
                    },
                )
                .await;
            drop(delta_tx);
            let _ = delta_writer.await;
            match image_out {
                Ok((images, timings, slot_id)) => {
                    info!(slot = %slot_id, n = images.len(), "invoke {} image completed", invoke_id);
                    let image_count = images.len() as u32;
                    let result = InvokeResultMessage {
                        kind: "invoke_result",
                        id: invoke_id.clone(),
                        content: String::new(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        images,
                        image_count,
                        audio: None,
                        audio_seconds: 0.0,
                        characters: 0,
                        timings: Some(timings),
                        slot_id: Some(slot_id),
                    };
                    return ws_send_text(write, &serde_json::to_string(&result)?).await;
                }
                Err(err) => {
                    let code = invoke_error_code(&err);
                    if code == "model_not_installed" {
                        withdraw_incomplete_image_snapshot(state, write, &catalog_model).await;
                    }
                    if crate::invoke_code::InvokeErrorCode::parse(code)
                        .is_some_and(|c| c.is_benign())
                    {
                        info!("invoke {} image capacity miss · {code}: {err:#}", invoke_id);
                    } else if code == "request_canceled" {
                        info!("image invoke canceled: {err:#}");
                    } else {
                        warn!("image invoke failed: {err:#}");
                        state::record_inference_failure(code, &format!("{err:#}"));
                    }
                    let msg = InvokeErrorMessage {
                        kind: "invoke_error",
                        id: invoke_id.clone(),
                        error: code.to_string(),
                        detail: Some(crate::protocol::cloud_invoke_error_detail(&err)),
                    
                        slot_id: None,
                    };
                    let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                    return Ok(());
                }
            }
        }

        if !invoke.input_images.is_empty() {
            let msg = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke_id.clone(),
                error: "chat_model_image_unsupported".to_string(),
                detail: Some(
                    "Chat and vision models do not accept image-generation reference pictures."
                        .to_string(),
                ),
            
                slot_id: None,
            };
            drop(delta_tx);
            let _ = delta_writer.await;
            let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
            return Ok(());
        }

        let mut rpc_peers = invoke.lattice_rpc_peers.clone();
        if !invoke.lattice_fabric_peers.is_empty() {
            let fabric_peers = invoke.lattice_fabric_peers.clone();
            // Keep the WS loop free to relay fabric_* while dials wait.
            let opened = tokio::task::spawn_blocking(move || {
                crate::llm::open_coordinator_peers(&fabric_peers)
            })
            .await
            .unwrap_or_else(|e| Err(anyhow::anyhow!("fabric dial join: {e}")));
            match opened {
                Ok(local) => {
                    info!(peers = local.len(), "lattice fabric tunnels ready");
                    rpc_peers.extend(local);
                }
                Err(err) => {
                    warn!("lattice fabric dial failed for invoke {}: {err:#}", invoke_id);
                    let msg = InvokeErrorMessage {
                        kind: "invoke_error",
                        id: invoke_id.clone(),
                        error: "lattice_fabric_failed".to_string(),
                        detail: Some(format!("{err:#}")),
                        slot_id: None,
                    };
                    drop(delta_tx);
                    let _ = delta_writer.await;
                    let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                    return Ok(());
                }
            }
        }
        let invoke_out = supervisor
            .invoke(
                &invoke.id,
                &invoke.model_id,
                &runtime_model,
                &invoke.messages,
                max_tokens,
                &catalog_model,
                ram_gb,
                headroom,
                on_delta,
                {
                    let pin = invoke.preferred_slot_id.trim();
                    if pin.is_empty() {
                        None
                    } else {
                        Some(pin)
                    }
                },
                invoke.n_ctx,
                &invoke.controls,
                &rpc_peers,
            )
            .await;
        if !invoke.lattice_fabric_peers.is_empty() {
            crate::llm::close_coordinator_peers();
        }
        drop(delta_tx);
        let _ = delta_writer.await;
        supervisor.clear_job_progress(&invoke_id);

        match invoke_out {
            Ok((content, prompt_tokens, completion_tokens, timings, slot_id)) => {
                info!(slot = %slot_id, "invoke {} completed", invoke_id);
                let result = InvokeResultMessage {
                    kind: "invoke_result",
                    id: invoke_id.clone(),
                    content,
                    prompt_tokens,
                    completion_tokens,
                    images: Vec::new(),
                    image_count: 0,
                    audio: None,
                    audio_seconds: 0.0,
                    characters: 0,
                    timings: Some(timings),
                    slot_id: Some(slot_id),
                };
                ws_send_text(write, &serde_json::to_string(&result)?).await
            }
            Err(err) => {
                let code = invoke_error_code(&err);
                if crate::invoke_code::InvokeErrorCode::parse(code)
                    .is_some_and(|c| c.is_benign() && c != crate::invoke_code::InvokeErrorCode::RequestCanceled)
                {
                    // INFO so live/cloud logs show why an invoke vanished after the
                    // start line (placement miss never claims a slot / runs llama).
                    info!("invoke {} capacity miss · {code}: {err:#}", invoke_id);
                } else if code == "request_canceled" {
                    info!("inference invoke canceled: {err:#}");
                } else {
                    warn!("inference invoke failed: {err:#}");
                    state::record_inference_failure(code, &format!("{err:#}"));
                }
                if code == "model_load_failed" {
                    handle_weight_load_failure(&runtime_model, &err);
                }
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke_id.clone(),
                    error: code.to_string(),
                    detail: Some(crate::protocol::cloud_invoke_error_detail(&err)),
                    slot_id: slot_id_from_error(&err),
                };
                // Capacity rejects must not tear down the session if the socket is racing.
                let _ = ws_send_text(write, &serde_json::to_string(&msg)?).await;
                Ok(())
            }
        }
    }
    .await;

    {
        let mut guard = state.lock().await;
        guard.active_job_count = guard.active_job_count.saturating_sub(1);
        crate::state::set_reported_active_jobs(guard.active_job_count);
        if guard.active_job_count == 0 {
            guard.job_state = JobState::Idle;
            guard.active_job_id = None;
            guard.active_model_id = None;
            guard.vram_lifecycle.on_job_finished();
        }
        // Restore idle capacity immediately so platform views catch up before the
        // next 12s heartbeat. Router routing uses its own slot reservations; this
        // helps backend/admin/stipend views that still read idleSlots / slots[].
        if let Some(supervisor) = guard.supervisor.clone() {
            drop(guard);
            let idle = supervisor.idle_slot_ids().await.len() as u32;
            let mut guard = state.lock().await;
            guard.cached_idle_slots = idle;
        }
    }
    job_lease.disarm();
    // Debounced job-end heartbeat so platform slot busy flags clear promptly
    // without stacking on the per-token WS path (router drops heartbeats <3s apart).
    {
        let state_hb = state.clone();
        let write_hb = write.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(3200)).await;
            refresh_slot_cache(&state_hb).await;
            if let Err(err) = send_heartbeat(&state_hb, &write_hb).await {
                debug!("job-end heartbeat failed: {err:#}");
            }
        });
    }
    result
}

async fn respond_invoke_split(
    state: &Arc<Mutex<SessionState>>,
    write: &SharedWsWrite,
    invoke: crate::protocol::InvokeSplitMessage,
) -> Result<()> {
    // Split inference stays in-process on the best idle single slot via a temporary engine.
    // Cross-node KV handoff is unchanged; local multi-GPU split uses one worker card.
    info!(
        "invoke_split {} · segment {} · model {}",
        invoke.id, invoke.segment, invoke.model_id
    );

    let mut invoke = invoke;
    if invoke.state_chunk_total > 0 {
        match wait_inbound_split_state(state, &invoke.id, invoke.state_chunk_total).await {
            Ok(assembled) => {
                invoke.state_b64 = assembled;
            }
            Err(err) => {
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke.id.clone(),
                    error: "prompt_too_long".into(),
                    detail: Some(format!("{err:#}")),
                    slot_id: None,
                };
                ws_send_text(write, &serde_json::to_string(&msg)?).await?;
                return Ok(());
            }
        }
    }

    let (supervisor, catalog_model, runtime_model, ram_gb, headroom) = {
        let guard = state.lock().await;
        let (catalog_model, runtime_model) =
            guard.resolve_invoke_catalog(&invoke.model_id, &invoke.runtime_model);
        let specs = guard.enabled_devices();
        let ram_gb = specs.ram_gb.or(detect_ram_gb()).unwrap_or(0);
        (
            guard.supervisor.clone(),
            catalog_model,
            runtime_model,
            ram_gb,
            guard.cpu_ram_headroom_gb,
        )
    };

    if catalog_model.is_tts_job() {
        let err = InvokeErrorMessage {
            kind: "invoke_error",
            id: invoke.id.clone(),
            error: "tts_model_chat_unsupported".to_string(),
            detail: Some("TTS models do not support split inference.".to_string()),
            slot_id: None,
        };
        ws_send_text(write, &serde_json::to_string(&err)?).await?;
        return Ok(());
    }

    if catalog_model.is_image_job() {
        let err = InvokeErrorMessage {
            kind: "invoke_error",
            id: invoke.id.clone(),
            error: "image_model_chat_unsupported".to_string(),
            detail: Some("Image models do not support split inference.".to_string()),
            slot_id: None,
        };
        ws_send_text(write, &serde_json::to_string(&err)?).await?;
        return Ok(());
    }

    // Pick one placeable slot (never the full TP pool) before marking busy.
    let split_devices = if let Some(ref supervisor) = supervisor {
        match supervisor
            .devices_for_split(&catalog_model, ram_gb, headroom)
            .await
        {
            Ok(devices) => devices,
            Err(err) => {
                let code = invoke_error_code(&err);
                info!(
                    "invoke_split {} capacity miss · {code}: {err:#}",
                    invoke.id
                );
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke.id.clone(),
                    error: code.to_string(),
                    detail: Some(crate::protocol::cloud_invoke_error_detail(&err)),
                    slot_id: slot_id_from_error(&err),
                };
                ws_send_text(write, &serde_json::to_string(&msg)?).await?;
                return Ok(());
            }
        }
    } else {
        let specs = state.lock().await.enabled_devices();
        // No supervisor: still avoid loading every GPU — take the first enabled accel.
        let mut devices = specs.compute_devices;
        devices.retain(|d| d.enabled);
        if devices.len() > 1 {
            devices.truncate(1);
        }
        devices
    };

    {
        let mut guard = state.lock().await;
        crate::state::adopt_update_drain_request();
        if guard.supervisor_restarting {
            let err = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke.id.clone(),
                error: "agent_busy".to_string(),
                detail: Some(
                    "agent_busy: compute workers are restarting; try another machine".to_string(),
                ),
                slot_id: None,
            };
            ws_send_text(write, &serde_json::to_string(&err)?).await?;
            return Ok(());
        }
        if crate::state::update_draining() {
            let err = InvokeErrorMessage {
                kind: "invoke_error",
                id: invoke.id.clone(),
                error: "agent_busy".to_string(),
                detail: Some("agent_busy: agent is draining for an update".to_string()),
                slot_id: None,
            };
            ws_send_text(write, &serde_json::to_string(&err)?).await?;
            return Ok(());
        }
        guard.active_job_count = guard.active_job_count.saturating_add(1);
        crate::state::set_reported_active_jobs(guard.active_job_count);
        guard.job_state = JobState::Busy;
        guard.active_job_id = Some(invoke.id.clone());
        guard.active_model_id = Some(invoke.model_id.clone());
        if guard.cached_idle_slots > 0 {
            guard.cached_idle_slots = guard.cached_idle_slots.saturating_sub(1);
        }
        guard.vram_lifecycle.on_job_started();
    }

    // Hold the mmap gate for the whole split so concurrent tier2.5 jobs cannot
    // double-mmap a large GGUF in the parent and drop the cloud WebSocket.
    let _mmap_gate = if let Some(ref supervisor) = supervisor {
        match supervisor.lock_mmap_gate().await {
            Ok(guard) => Some(guard),
            Err(err) => {
                let code = invoke_error_code(&err);
                let msg = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke.id.clone(),
                    error: code.to_string(),
                    detail: Some(crate::protocol::cloud_invoke_error_detail(&err)),
                    slot_id: None,
                };
                // Undo busy accounting before returning.
                {
                    let mut guard = state.lock().await;
                    guard.active_job_count = guard.active_job_count.saturating_sub(1);
                    crate::state::set_reported_active_jobs(guard.active_job_count);
                    if guard.active_job_count == 0 {
                        guard.job_state = JobState::Idle;
                        guard.active_job_id = None;
                        guard.active_model_id = None;
                        guard.vram_lifecycle.on_job_finished();
                    }
                }
                ws_send_text(write, &serde_json::to_string(&msg)?).await?;
                return Ok(());
            }
        }
    } else {
        None
    };

    let engine = InferenceEngine::new(&split_devices)
        .context("no enabled compute devices for split inference")?;

    let segment = invoke.segment.to_lowercase();
    let result = async {
        match segment.as_str() {
            "lower" => match engine
                .invoke_split_lower(&runtime_model, &invoke.prompt_token_ids)
                .await
            {
                Ok(output) => {
                    let result = crate::protocol::InvokeSplitResultMessage {
                        kind: "invoke_split_result",
                        id: invoke.id.clone(),
                        state_b64: output.state_b64,
                        content: String::new(),
                        prompt_tokens: output.prompt_tokens,
                        completion_tokens: 0,
                    };
                    send_invoke_split_result(state, write, &engine, result).await
                }
                Err(err) => send_invoke_split_error(write, &invoke.id, &engine, err).await,
            },
            "upper" => {
                let max_tokens = {
                    let guard = state.lock().await;
                    guard.effective_max_tokens(invoke.max_tokens)
                };
                match engine
                    .invoke_split_upper(&runtime_model, &invoke.state_b64, max_tokens)
                    .await
                {
                    Ok(output) => {
                        let result = crate::protocol::InvokeSplitResultMessage {
                            kind: "invoke_split_result",
                            id: invoke.id.clone(),
                            state_b64: String::new(),
                            content: output.content,
                            prompt_tokens: output.prompt_tokens,
                            completion_tokens: output.completion_tokens,
                        };
                        send_invoke_split_result(state, write, &engine, result).await
                    }
                    Err(err) => send_invoke_split_error(write, &invoke.id, &engine, err).await,
                }
            }
            "warm" => match engine.invoke_split_warm(&runtime_model).await {
                Ok(()) => {
                    let result = crate::protocol::InvokeSplitResultMessage {
                        kind: "invoke_split_result",
                        id: invoke.id.clone(),
                        state_b64: String::new(),
                        content: String::new(),
                        prompt_tokens: 0,
                        completion_tokens: 0,
                    };
                    send_invoke_split_result(state, write, &engine, result).await
                }
                Err(err) => send_invoke_split_error(write, &invoke.id, &engine, err).await,
            },
            other => {
                let err = InvokeErrorMessage {
                    kind: "invoke_error",
                    id: invoke.id,
                    error: "inference_failed".to_string(),
                    detail: Some(format!("unknown split segment: {other}")),
                    slot_id: None,
                };
                write
                    .lock()
                    .await
                    .send(Message::Text(serde_json::to_string(&err)?))
                    .await?;
                Ok(())
            }
        }
    }
    .await;

    {
        let mut guard = state.lock().await;
        guard.active_job_count = guard.active_job_count.saturating_sub(1);
        crate::state::set_reported_active_jobs(guard.active_job_count);
        if guard.active_job_count == 0 {
            guard.job_state = JobState::Idle;
            guard.active_job_id = None;
            guard.active_model_id = None;
            guard.vram_lifecycle.on_job_finished();
        }
    }
    result
}

async fn wait_inbound_split_state(
    state: &Arc<Mutex<SessionState>>,
    id: &str,
    total: u32,
) -> Result<String> {
    let deadline = Instant::now() + WS_STATE_CHUNK_WAIT;
    loop {
        let notify = {
            let mut guard = state.lock().await;
            if let Some(assembled) = guard.take_complete_inbound_split_state(id, total) {
                return Ok(assembled);
            }
            let entry = guard
                .inbound_split_state
                .entry(id.to_string())
                .or_insert_with(|| InboundSplitState {
                    total,
                    parts: vec![None; total as usize],
                    have: 0,
                    notify: Arc::new(Notify::new()),
                });
            if entry.total != total {
                bail!("split state chunk total mismatch for {id}");
            }
            entry.notify.clone()
        };
        let remain = deadline.saturating_duration_since(Instant::now());
        if remain.is_zero() {
            state.lock().await.inbound_split_state.remove(id);
            bail!("timed out waiting for split state chunks ({total} pieces)");
        }
        let _ = timeout(remain, notify.notified()).await;
    }
}

async fn send_invoke_split_result(
    state: &Arc<Mutex<SessionState>>,
    write: &SharedWsWrite,
    engine: &InferenceEngine,
    result: crate::protocol::InvokeSplitResultMessage,
) -> Result<()> {
    let max = state.lock().await.cloud_ws_max_bytes;
    let state_len = result.state_b64.len() as u64;
    if state_len > max {
        let id = result.id.clone();
        let err = crate::invoke_code::coded(
            crate::invoke_code::InvokeErrorCode::PromptTooLong,
            format!("split state {state_len} bytes exceeds cloud WS limit {max} bytes"),
        );
        return send_invoke_split_error(write, &id, engine, err).await;
    }
    if result.state_b64.len() <= WS_STATE_INLINE_MAX {
        return ws_send_text(write, &serde_json::to_string(&result)?).await;
    }

    // Large KV: send proxy-friendly chunks instead of one giant JSON frame.
    // state_b64 is ASCII base64 — byte chunks are character-safe.
    let id = result.id.clone();
    let parts: Vec<&str> = result
        .state_b64
        .as_bytes()
        .chunks(WS_STATE_CHUNK_CHARS)
        .map(|c| std::str::from_utf8(c).expect("stateB64 is ascii base64"))
        .collect();
    let total = parts.len() as u32;
    if total == 0 {
        return ws_send_text(write, &serde_json::to_string(&result)?).await;
    }
    for (i, part) in parts.into_iter().enumerate() {
        let last = i + 1 == total as usize;
        let chunk = InvokeSplitStateChunkMessage {
            kind: "invoke_split_state_chunk".into(),
            id: id.clone(),
            index: i as u32,
            total,
            data: part.to_string(),
            is_final: last,
            prompt_tokens: if last { result.prompt_tokens } else { 0 },
            completion_tokens: if last { result.completion_tokens } else { 0 },
            content: if last {
                result.content.clone()
            } else {
                String::new()
            },
        };
        ws_send_text(write, &serde_json::to_string(&chunk)?).await?;
    }
    Ok(())
}

async fn send_invoke_split_error(
    write: &SharedWsWrite,
    id: &str,
    engine: &InferenceEngine,
    err: anyhow::Error,
) -> Result<()> {
    warn!(
        "split inference failed on pool {}: {err:#}",
        engine.pool().display_name
    );
    let code = invoke_error_code(&err);
    if !crate::invoke_code::InvokeErrorCode::parse(code)
        .is_some_and(|c| c.is_benign())
    {
        state::record_inference_failure(code, &format!("{err:#}"));
    }
    let err = InvokeErrorMessage {
        kind: "invoke_error",
        id: id.to_string(),
        error: code.to_string(),
        detail: Some(crate::protocol::cloud_invoke_error_detail(&err)),
        slot_id: slot_id_from_error(&err),
    };
    write
        .lock()
        .await
        .send(Message::Text(serde_json::to_string(&err)?))
        .await?;
    Ok(())
}

fn invoke_error_code(err: &anyhow::Error) -> &'static str {
    crate::invoke_code::wire_code(err)
}

fn slot_id_from_error(err: &anyhow::Error) -> Option<String> {
    for cause in err.chain() {
        let text = cause.to_string();
        if let Some(rest) = text.strip_prefix("slot_id=") {
            let id = rest.trim();
            if !id.is_empty() {
                return Some(id.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod invoke_error_code_tests {
    use super::invoke_error_code;

    #[test]
    fn load_model_null_result_is_insufficient_vram_not_corrupt() {
        let err = anyhow::anyhow!(
            "load model C:\\Users\\x\\.cache\\scalattice\\models\\Qwen__Qwen3.5-9B\\Qwen_Qwen3.5-9B-Q4_K_M.gguf: null result from llama cpp"
        );
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
    }

    #[test]
    fn load_model_insufficient_vram_stays_capacity() {
        let err = anyhow::anyhow!(
            "load model /home/x/.cache/scalattice/models/Qwen__Qwen3-8B/Qwen_Qwen3-8B-Q4_K_M.gguf: insufficient_vram: GPU slot has no placeable offload (live free VRAM too small)"
        );
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
    }

    #[test]
    fn bare_null_result_is_insufficient_vram() {
        let err = anyhow::anyhow!("null result from llama cpp");
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
    }

    #[test]
    fn corrupt_gguf_null_result_stays_model_load_failed() {
        let err = anyhow::anyhow!(
            "load model /tmp/model.gguf: null result from llama cpp: corrupted or incomplete GGUF (tensor payloads exceed file size)"
        );
        assert_eq!(invoke_error_code(&err), "model_load_failed");
    }

    #[test]
    fn unknown_architecture_is_model_load_failed() {
        let err = anyhow::anyhow!("unknown model architecture: 'qwen35'");
        assert_eq!(invoke_error_code(&err), "model_load_failed");
    }

    #[test]
    fn corrupt_image_is_invalid_image_not_inference_failed() {
        let err = anyhow::anyhow!("invalid_image: Bitmap creation returned null");
        assert_eq!(invoke_error_code(&err), "invalid_image");
    }

    #[test]
    fn vision_vram_miss_is_insufficient_vram_not_busy() {
        let err = anyhow::anyhow!(
            "insufficient_vram: need 8 GB GPU for vision job qwen-3-vl-8b; largest idle slot 4 GB (2 idle accelerator slot(s))"
        );
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
    }

    #[test]
    fn llama_context_oom_is_insufficient_vram_not_busy() {
        let err = anyhow::anyhow!("create llama context: null reference from llama.cpp");
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
    }

    #[test]
    fn incomplete_image_snapshot_is_model_not_installed() {
        let err = anyhow::anyhow!(
            "model_not_installed: image checkpoint is incomplete for stabilityai/sdxl-turbo (missing unet/diffusion_pytorch_model.fp16.safetensors)"
        );
        assert_eq!(invoke_error_code(&err), "model_not_installed");
        let err = anyhow::anyhow!(
            "Candle load failed for stabilityai/sdxl-turbo: No such file or directory: text_encoder/model.fp16.safetensors"
        );
        assert_eq!(invoke_error_code(&err), "model_not_installed");
    }

    #[test]
    fn mps_image_oom_is_insufficient_vram() {
        let err = anyhow::anyhow!(
            "insufficient_vram: not enough GPU memory to load UNet: Metal out of memory"
        );
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
        let err = anyhow::anyhow!(
            "model_load_failed: Candle load failed for stabilityai/sdxl-turbo: unexpected dtype"
        );
        assert_eq!(invoke_error_code(&err), "model_load_failed");
        let err = anyhow::anyhow!(
            "insufficient_vram: image worker ran out of memory (killed by the OS)"
        );
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
        let err = crate::invoke_code::coded(
            crate::invoke_code::InvokeErrorCode::InsufficientVram,
            "image worker ran out of memory (killed by the OS)",
        );
        assert_eq!(invoke_error_code(&err), "insufficient_vram");
    }

    #[test]
    fn vision_worker_stdout_close_is_inference_failed_not_busy() {
        let err = anyhow::anyhow!("worker closed stdout during invoke");
        assert_eq!(invoke_error_code(&err), "inference_failed");
    }

    #[test]
    fn enospc_checkpoint_write_is_disk_full() {
        let err = anyhow::anyhow!(
            "write hub/models--stabilityai--sdxl-turbo/blobs/abc.part: No space left on device (os error 28)"
        );
        assert_eq!(invoke_error_code(&err), "disk_full");
        let err = anyhow::anyhow!(
            "disk_full: this machine has no free disk space for image jobs"
        );
        assert_eq!(invoke_error_code(&err), "disk_full");
    }
}

#[cfg(test)]
mod reconnect_tests {
    use super::{
        cloud_link_is_stale, is_transient_network_error, next_reconnect_delay, COMMS_STALE_AFTER,
        RECONNECT_BACKOFF_MAX, RECONNECT_BACKOFF_MIN,
    };
    use std::time::Duration;

    #[test]
    fn dns_lookup_failure_is_transient() {
        assert!(is_transient_network_error(
            "WebSocket connect failed (check token and network): IO error: failed to lookup address information: Temporary failure in name resolution"
        ));
    }

    #[test]
    fn connect_timeout_is_transient() {
        assert!(is_transient_network_error(
            "WebSocket connect timed out after 25s (DNS or network not ready yet)"
        ));
    }

    #[test]
    fn write_timeout_is_transient() {
        assert!(is_transient_network_error(
            "websocket write timed out (network likely dropped)"
        ));
    }

    #[test]
    fn token_error_is_not_transient() {
        assert!(!is_transient_network_error("invalid_agent_token"));
    }

    #[test]
    fn backoff_doubles_then_caps() {
        let mut delay = RECONNECT_BACKOFF_MIN;
        delay = next_reconnect_delay(delay);
        assert_eq!(delay, Duration::from_secs(2));
        delay = next_reconnect_delay(delay);
        assert_eq!(delay, Duration::from_secs(4));
        for _ in 0..8 {
            delay = next_reconnect_delay(delay);
        }
        assert_eq!(delay, RECONNECT_BACKOFF_MAX);
    }

    #[test]
    fn cloud_link_stale_after_ninety_seconds() {
        let stale_ms = COMMS_STALE_AFTER.as_millis() as u64;
        assert!(!cloud_link_is_stale(1_000, 1_000 + stale_ms - 1));
        assert!(cloud_link_is_stale(1_000, 1_000 + stale_ms));
    }

    #[test]
    fn cloud_link_stale_detects_wall_clock_jump() {
        // Sleep/wake: last activity is hours ago on the wall clock.
        assert!(cloud_link_is_stale(1_000, 1_000 + 8 * 60 * 60 * 1000));
    }
}

#[cfg(test)]
mod image_purge_tests {
    use super::SessionState;
    use crate::protocol::{CatalogModel, ModelWeights};

    fn image_sku(id: &str, repo: &str) -> CatalogModel {
        CatalogModel {
            model_id: id.into(),
            job_kind: "image".into(),
            weights: Some(ModelWeights {
                source: "huggingface".into(),
                repo: repo.into(),
                filename: String::new(),
                companion_filenames: vec![],
                revision: "main".into(),
                download_via: None,
                mirror_url: None,
                sha256: None,
                companion_sha256: vec![],
            }),
            ..Default::default()
        }
    }

    #[test]
    fn purge_keeps_shared_checkpoint_when_another_image_sku_remains() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let root = std::env::temp_dir().join(format!(
            "scalattice-purge-keep-{}-{nonce}",
            std::process::id()
        ));
        let models = root.join("models");
        std::fs::create_dir_all(&models).unwrap();
        let prev_models = std::env::var("SCALATTICE_MODELS_DIR").ok();
        std::env::set_var("SCALATTICE_MODELS_DIR", &models);

        std::fs::create_dir_all(crate::image::hub_repo_dir("org/a")).unwrap();
        std::fs::create_dir_all(crate::image::hub_repo_dir("org/b")).unwrap();
        std::fs::create_dir_all(crate::image::hub_repo_dir("org/shared")).unwrap();

        let mut session = SessionState::new();
        session.catalog = vec![
            image_sku("img-a", "org/a"),
            image_sku("img-b", "org/b"),
            image_sku("img-c", "org/shared"),
            image_sku("img-d", "org/shared"),
        ];
        session.model_policy = vec![
            ("img-a".into(), false),
            ("img-b".into(), true),
            ("img-c".into(), false),
            ("img-d".into(), true),
        ];
        session.apply_purge_models(&["img-a".to_string(), "img-c".to_string()]);

        assert!(
            !crate::image::hub_repo_dir("org/a").exists(),
            "purged image checkpoint should be staged away"
        );
        assert!(
            crate::image::hub_repo_dir("org/b").exists(),
            "remaining image checkpoint must stay"
        );
        assert!(
            crate::image::hub_repo_dir("org/shared").exists(),
            "checkpoint shared with an enabled sibling SKU must stay"
        );

        session.model_policy = vec![("img-b".into(), false), ("img-d".into(), false)];
        session.apply_purge_models(&[
            "img-b".to_string(),
            "img-c".to_string(),
            "img-d".to_string(),
        ]);
        assert!(!crate::image::hub_repo_dir("org/b").exists());
        assert!(!crate::image::hub_repo_dir("org/shared").exists());

        let _ = std::fs::remove_dir_all(&root);
        match prev_models {
            Some(v) => std::env::set_var("SCALATTICE_MODELS_DIR", v),
            None => std::env::remove_var("SCALATTICE_MODELS_DIR"),
        }
    }
}

#[cfg(test)]
mod cloud_ws_max_tests {
    use super::{SessionState, WS_DEFAULT_CLOUD_MAX_BYTES, WS_HARD_MAX_BYTES};
    use crate::protocol::InvokeSplitStateChunkMessage;

    #[test]
    fn apply_cloud_ws_max_clamps_and_ignores_empty() {
        let mut session = SessionState::new();
        assert_eq!(session.cloud_ws_max_bytes, WS_DEFAULT_CLOUD_MAX_BYTES);

        session.apply_cloud_ws_max_bytes(None);
        assert_eq!(session.cloud_ws_max_bytes, WS_DEFAULT_CLOUD_MAX_BYTES);

        session.apply_cloud_ws_max_bytes(Some(0));
        assert_eq!(session.cloud_ws_max_bytes, WS_DEFAULT_CLOUD_MAX_BYTES);

        session.apply_cloud_ws_max_bytes(Some(64 << 20));
        assert_eq!(session.cloud_ws_max_bytes, 64 << 20);

        session.apply_cloud_ws_max_bytes(Some((WS_HARD_MAX_BYTES as u64) * 4));
        assert_eq!(session.cloud_ws_max_bytes, WS_HARD_MAX_BYTES as u64);
    }

    #[test]
    fn inbound_split_chunks_assemble() {
        let mut session = SessionState::new();
        let id = "job-1";
        session
            .push_inbound_split_chunk(&InvokeSplitStateChunkMessage {
                kind: "invoke_split_state_chunk".into(),
                id: id.into(),
                index: 0,
                total: 2,
                data: "AAA".into(),
                is_final: false,
                prompt_tokens: 0,
                completion_tokens: 0,
                content: String::new(),
            })
            .unwrap();
        assert!(session
            .take_complete_inbound_split_state(id, 2)
            .is_none());
        session
            .push_inbound_split_chunk(&InvokeSplitStateChunkMessage {
                kind: "invoke_split_state_chunk".into(),
                id: id.into(),
                index: 1,
                total: 2,
                data: "BBB".into(),
                is_final: true,
                prompt_tokens: 3,
                completion_tokens: 0,
                content: String::new(),
            })
            .unwrap();
        assert_eq!(
            session.take_complete_inbound_split_state(id, 2).as_deref(),
            Some("AAABBB")
        );
    }
}
