use crate::supervisor::SlotStatus;
use serde::Serialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobState {
    Idle,
    Busy,
}

impl JobState {
    pub fn as_str(self) -> &'static str {
        match self {
            JobState::Idle => "idle",
            JobState::Busy => "busy",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AgentRuntime {
    pub ready: bool,
    #[serde(rename = "jobState")]
    pub job_state: String,
    #[serde(rename = "activeJobId", skip_serializing_if = "Option::is_none")]
    pub active_job_id: Option<String>,
    #[serde(rename = "activeModelId", skip_serializing_if = "Option::is_none")]
    pub active_model_id: Option<String>,
    #[serde(rename = "statusLabel")]
    pub status_label: String,
    #[serde(rename = "downloadingModel", skip_serializing_if = "Option::is_none")]
    pub downloading_model: Option<String>,
    #[serde(rename = "loadedModels", skip_serializing_if = "Vec::is_empty")]
    pub loaded_models: Vec<String>,
    #[serde(rename = "modelsDiskGb", skip_serializing_if = "Option::is_none")]
    pub models_disk_gb: Option<u32>,
    #[serde(rename = "modelDisk", skip_serializing_if = "HashMap::is_empty")]
    pub model_disk: HashMap<String, SerializedModelDiskStatus>,
    #[serde(rename = "diskFull")]
    pub disk_full: bool,
    /// Agent can emit invoke_delta tokens for true SSE streaming.
    #[serde(rename = "supportsStream")]
    pub supports_stream: bool,
    /// Dashboard can request live logs / remote restart / update (1.1.14+).
    #[serde(rename = "supportsRemoteControl")]
    pub supports_remote_control: bool,
    /// Independent compute slots (per GPU / Vulkan / CPU).
    #[serde(rename = "slots", skip_serializing_if = "Vec::is_empty")]
    pub slots: Vec<SlotStatus>,
    /// Max concurrent invokes this machine can accept.
    #[serde(rename = "maxConcurrentJobs", skip_serializing_if = "Option::is_none")]
    pub max_concurrent_jobs: Option<u32>,
    /// Idle healthy slots available for new work.
    #[serde(rename = "idleSlots", skip_serializing_if = "Option::is_none")]
    pub idle_slots: Option<u32>,
    /// Foreign VRAM is using every placeable GPU. Not a Scalattice job.
    #[serde(rename = "gpuOccupied", skip_serializing_if = "std::ops::Not::not")]
    pub gpu_occupied: bool,
    /// Graphics cards are installed but cannot run this agent (driver too old).
    #[serde(rename = "acceleratorFault", skip_serializing_if = "Option::is_none")]
    pub accelerator_fault: Option<String>,
    /// Localhost/LAN GGML-RPC endpoint (`host:port`) for diagnostics. Omitted when RPC is off.
    #[serde(rename = "rpcEndpoint", skip_serializing_if = "Option::is_none")]
    pub rpc_endpoint: Option<String>,
    /// Naked LAN RPC enabled (lab dual-gate). Ineligible for production fabric.
    #[serde(rename = "rpcInsecure")]
    pub rpc_insecure: bool,
    /// Can accept router-relayed fabric sessions (localhost RPC on a slot).
    #[serde(rename = "fabricReady")]
    pub fabric_ready: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SerializedModelDiskStatus {
    #[serde(rename = "diskGb")]
    pub disk_gb: f64,
    pub complete: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub fn build_runtime(
    job_state: JobState,
    active_job_id: Option<String>,
    active_model_id: Option<String>,
    loaded_models: &[String],
    enabled_compute_devices: usize,
    downloading_model: Option<&str>,
    blocked_enabled_models: usize,
    models_disk_gb: u32,
    model_disk: HashMap<String, SerializedModelDiskStatus>,
    slots: Vec<SlotStatus>,
    max_concurrent_jobs: u32,
    idle_slots: u32,
    gpu_occupied: bool,
    accelerator_fault: Option<&str>,
) -> AgentRuntime {
    let ready = enabled_compute_devices > 0 && !loaded_models.is_empty();
    let fault = accelerator_fault
        .map(str::trim)
        .filter(|value| !value.is_empty());
    // Report real busyness for dashboards. Routing uses claim slots / idleSlots,
    // not this flag: forcing Idle whenever any slot (often cpu-0) was free hid
    // active GPU jobs as "in the inference pool".
    // idle_slots==0 alone used to mark Busy forever when a worker was checked out
    // by an abandoned invoke; prefer the session job flag, and only use empty
    // idle as a secondary signal when we also have an active job id.
    let any_slot_busy = slots.iter().any(|s| s.busy);
    let reported_state = if job_state == JobState::Busy {
        JobState::Busy
    } else if idle_slots == 0 && max_concurrent_jobs > 0 && active_job_id.is_some() {
        JobState::Busy
    } else if gpu_occupied {
        JobState::Idle
    } else if any_slot_busy {
        // Slot map is authoritative when workers report busy.
        JobState::Busy
    } else if idle_slots == 0 && max_concurrent_jobs > 0 && fault.is_none() && slots.is_empty() {
        // Transient only while the slot map is still empty during checkout.
        // A stale idle_slots=0 with every reported worker idle is not a job —
        // that used to leave dashboards flashing Busy after a failed invoke.
        JobState::Busy
    } else {
        JobState::Idle
    };
    let mut status_label = status_label(
        ready,
        reported_state,
        active_model_id.as_deref(),
        enabled_compute_devices,
        downloading_model,
        blocked_enabled_models,
        idle_slots,
        max_concurrent_jobs.max(1),
        slots.len() as u32,
        slots.iter().any(|s| s.busy),
        gpu_occupied,
    );
    let disk_full = crate::state::disk_full();
    if disk_full && downloading_model.is_none() && reported_state != JobState::Busy {
        status_label = "Disk full: paused model downloads".to_string();
    }
    if let Some(fault) = fault {
        if reported_state != JobState::Busy {
            status_label = fault.to_string();
        }
    }

    AgentRuntime {
        ready,
        job_state: reported_state.as_str().to_string(),
        active_job_id: if reported_state == JobState::Busy || job_state == JobState::Busy {
            active_job_id
        } else {
            None
        },
        active_model_id: if job_state == JobState::Busy || reported_state == JobState::Busy {
            active_model_id
        } else {
            None
        },
        status_label,
        downloading_model: downloading_model.map(str::to_string),
        loaded_models: loaded_models.to_vec(),
        models_disk_gb: if models_disk_gb > 0 {
            Some(models_disk_gb)
        } else {
            None
        },
        model_disk,
        disk_full,
        supports_stream: true,
        supports_remote_control: true,
        slots,
        max_concurrent_jobs: Some(max_concurrent_jobs.max(1)),
        idle_slots: Some(idle_slots),
        gpu_occupied,
        accelerator_fault: fault.map(str::to_string),
        rpc_endpoint: crate::llm::advertised_endpoint()
            .or_else(|| crate::llm::any_slot_rpc_port().map(|p| format!("127.0.0.1:{p}"))),
        rpc_insecure: crate::llm::rpc_insecure_allowed(),
        fabric_ready: crate::llm::fabric_ready(),
    }
}

pub fn serialize_model_disk(
    entries: &[(String, crate::models::ModelDiskStatus)],
) -> HashMap<String, SerializedModelDiskStatus> {
    entries
        .iter()
        .map(|(runtime_model, status)| {
            let disk_gb = (status.bytes as f64) / 1024.0 / 1024.0 / 1024.0;
            let disk_gb = ((disk_gb * 10.0).round() / 10.0).max(0.1);
            (
                runtime_model.clone(),
                SerializedModelDiskStatus {
                    disk_gb,
                    complete: status.complete,
                    state: Some(status.state.clone()),
                    error: status.error.clone(),
                },
            )
        })
        .collect()
}

/// Heartbeat inventory is keyed by HF repo (`Qwen/Qwen-Image-2512`). Also
/// publish the catalog SKU (`qwen-image-2512`) so the cloud can match it.
pub fn serialize_model_disk_for_catalog(
    entries: &[(String, crate::models::ModelDiskStatus)],
    catalog: &[crate::protocol::CatalogModel],
) -> HashMap<String, SerializedModelDiskStatus> {
    let mut map = serialize_model_disk(entries);
    for model in catalog {
        if !model.is_image_job() {
            continue;
        }
        let Some(repo) = crate::image::image_repo(model) else {
            continue;
        };
        let Some(status) = map
            .get(repo)
            .cloned()
            .or_else(|| {
                map.iter()
                    .find(|(key, _)| key.eq_ignore_ascii_case(repo))
                    .map(|(_, status)| status.clone())
            })
        else {
            continue;
        };
        map.entry(model.model_id.clone()).or_insert(status);
    }
    map
}

fn status_label(
    ready: bool,
    job_state: JobState,
    active_model_id: Option<&str>,
    enabled_compute_devices: usize,
    downloading_model: Option<&str>,
    blocked_enabled_models: usize,
    idle_slots: u32,
    // Routing capacity (matches idle_slots; usually excludes hidden CPU).
    routing_slots: u32,
    // All compute slots including CPU (Ready label only).
    display_slots: u32,
    // True when any worker reports busy. Optimistic idle_slots alone must not
    // show "N/M slots free".
    any_slot_busy: bool,
    gpu_occupied: bool,
) -> String {
    if job_state == JobState::Busy {
        let model = active_model_id.unwrap_or("inference");
        let total = routing_slots.max(1);
        if total > 1 && any_slot_busy && idle_slots < total {
            if idle_slots == 0 {
                return format!("Running {model} · all {total} slots busy");
            }
            return format!("Running {model} · {idle_slots}/{total} slots free");
        }
        // Job accepted but no worker busy yet (placement/load), or all routing
        // slots still free in the cache — don't invent a free-slot fraction.
        return format!("Running {model}");
    }
    if gpu_occupied {
        return "GPUs in use".to_string();
    }
    // Do not infer "Running" from idle_slots < display_slots while Idle.
    // routing_idle_slot_count hides CPU when a GPU is healthy, but display_slots
    // still counts cpu-0 — so a fully idle laptop (2 GPU slots free + CPU)
    // used to show "Running inference · 2/3 slots free".
    if let Some(model) = downloading_model {
        return format!("Downloading {model}");
    }
    if ready {
        if display_slots > 1 {
            return format!("Ready · {display_slots} compute slots");
        }
        return "Ready for inference".to_string();
    }
    if enabled_compute_devices == 0 {
        return "No compute enabled".to_string();
    }
    if blocked_enabled_models > 0 {
        if blocked_enabled_models == 1 {
            return "Enabled model won't fit this machine".to_string();
        }
        return format!("{blocked_enabled_models} enabled models won't fit this machine");
    }
    if enabled_compute_devices > 1 {
        return format!("Waiting for model weights ({enabled_compute_devices} devices)");
    }
    "Waiting for model weights".to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CatalogModel, ModelWeights};

    fn image_model() -> CatalogModel {
        CatalogModel {
            model_id: "qwen-image-2512".into(),
            display_name: "Qwen Image".into(),
            runtime_model: "qwen-image-2512".into(),
            job_kind: "image".into(),
            chat_template: String::new(),
            short_completion_cutoff: String::new(),
            controls: Vec::new(),
            usd_per_image: 0.03,
            image_max_n: 1,
            max_context_tokens: 0,
            regions: vec![],
            weight_size_gb: Some(40.0),
            min_vram_gb: Some(16.0),
            min_vram_gb_vision: None,
            vision_model: false,
            text_sibling_model_id: None,
            min_ram_gb: Some(16.0),
            kv_cache_gb: None,
            gpu_full_vram_gb: None,
            gpu_weights_vram_gb: None,
            mmproj_size_gb: None,
            vision_max_images: None,
            vision_max_image_side_px: None,
            vision_max_image_pixels: None,
            weights: Some(ModelWeights {
                source: "huggingface".into(),
                repo: "Qwen/Qwen-Image-2512".into(),
                filename: String::new(),
                companion_filenames: vec![],
                revision: "main".into(),
                download_via: None,
                mirror_url: None,
                sha256: None,
                companion_sha256: vec![],
            }),
            lattice_pieces: Vec::new(),
        }
    }

    #[test]
    fn image_disk_also_keys_catalog_id() {
        let entries = vec![(
            "Qwen/Qwen-Image-2512".into(),
            crate::models::ModelDiskStatus {
                bytes: 40 * 1024 * 1024 * 1024,
                complete: true,
                state: "ok".into(),
                error: None,
            },
        )];
        let map = serialize_model_disk_for_catalog(&entries, &[image_model()]);
        assert_eq!(map.get("qwen-image-2512").map(|s| s.complete), Some(true));
        assert_eq!(
            map.get("Qwen/Qwen-Image-2512").map(|s| s.complete),
            Some(true)
        );
    }

    fn dummy_slots(n: usize) -> Vec<SlotStatus> {
        (0..n)
            .map(|i| SlotStatus {
                id: format!("slot-{i}"),
                kind: if i == n - 1 {
                    "cpu".into()
                } else {
                    "discrete_cuda".into()
                },
                strategy: "single".into(),
                display_name: format!("Slot {i}"),
                vram_gb: 4,
                busy: false,
                healthy: true,
                loaded_models: Vec::new(),
                device_ids: vec![format!("dev:{i}")],
                tp_group: None,
                occupied_external: false,
                progress_phase: None,
                progress_pct: None,
                pid: None,
                rss_mb: None,
                vram_used_mb: None,
                util_pct: None,
                vram_free_gb: None,
            })
            .collect()
    }

    #[test]
    fn occupancy_reports_idle_gpus_in_use() {
        let runtime = build_runtime(
            JobState::Idle,
            None,
            None,
            &["qwen-3.8-27b".into()],
            2,
            None,
            0,
            16,
            HashMap::new(),
            vec![],
            2,
            0,
            true,
            None,
        );
        assert_eq!(runtime.job_state, "idle");
        assert_eq!(runtime.status_label, "GPUs in use");
        assert!(runtime.gpu_occupied);
        assert_eq!(runtime.idle_slots, Some(0));
    }

    #[test]
    fn idle_laptop_with_cpu_hidden_from_routing_does_not_say_running() {
        // routing_idle_slot_count excludes cpu-0 while healthy GPUs exist, so
        // idle_slots=2 with total_slots=3 is the normal idle laptop shape.
        let runtime = build_runtime(
            JobState::Idle,
            None,
            None,
            &["ornith-ai/Ornith-1.5-9B".into()],
            3,
            None,
            0,
            16,
            HashMap::new(),
            dummy_slots(3),
            3,
            2,
            false,
            None,
        );
        assert_eq!(runtime.job_state, "idle");
        assert_eq!(runtime.status_label, "Ready · 3 compute slots");
        assert!(!runtime.status_label.starts_with("Running"));
    }

    #[test]
    fn busy_partial_slots_still_says_running() {
        let mut slots = dummy_slots(3);
        slots[0].busy = true;
        let runtime = build_runtime(
            JobState::Busy,
            Some("job-1".into()),
            Some("ornith-1.5-9b".into()),
            &["ornith-ai/Ornith-1.5-9B".into()],
            3,
            None,
            0,
            16,
            HashMap::new(),
            slots,
            2,
            1,
            false,
            None,
        );
        assert_eq!(runtime.job_state, "busy");
        assert_eq!(
            runtime.status_label,
            "Running ornith-1.5-9b · 1/2 slots free"
        );
    }

    #[test]
    fn busy_without_busy_worker_omits_free_fraction() {
        // Optimistic idle decrement used to show "1/3 slots free" while every
        // worker was still idle (stuck placement / pre-checkout).
        let runtime = build_runtime(
            JobState::Busy,
            Some("job-1".into()),
            Some("ornith-1.5-9b".into()),
            &["ornith-ai/Ornith-1.5-9B".into()],
            3,
            None,
            0,
            16,
            HashMap::new(),
            dummy_slots(3),
            2,
            1,
            false,
            None,
        );
        assert_eq!(runtime.status_label, "Running ornith-1.5-9b");
    }

    #[test]
    fn stale_idle_slots_zero_with_idle_workers_is_not_busy() {
        // After a failed/abandoned invoke, idle_slots can stick at 0 while every
        // worker reports idle. Do not keep reporting Busy for the dashboard flash.
        let runtime = build_runtime(
            JobState::Idle,
            None,
            None,
            &["ornith-ai/Ornith-1.5-9B".into()],
            3,
            None,
            0,
            16,
            HashMap::new(),
            dummy_slots(3),
            2,
            0,
            false,
            None,
        );
        assert_eq!(runtime.job_state, "idle");
        assert!(!runtime.status_label.starts_with("Running"));
    }
}
