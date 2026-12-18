use super::ipc::{WorkerBootConfig, WorkerRequest, WorkerResponse};
use super::placement::{
    accelerator_live_can_place, pick_placement_with_cpu, pick_resident_placement,
    placement_for_required_slot, placement_miss_detail, Placement,
};
use crate::compute_pool::{build_compute_slots, ComputePlan, ComputeSlot, PoolStrategy};
use crate::gpu_occupancy::{
    slot_live_free_gb, smallest_advertised_need_gb, OccupancyWatch, SlotOccupancyView,
};
use crate::protocol::{CatalogModel, ChatMessage, GeneratedImage, InvokeTimings};
use crate::specs::ComputeDevice;
use anyhow::{anyhow, bail, Context, Result};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::{Mutex, Notify};
use tracing::{debug, info, warn};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_req_id() -> String {
    format!("r{}", REQ_SEQ.fetch_add(1, Ordering::Relaxed))
}

/// Ephemeral localhost port reserved for a slot worker's GGML-RPC listener.
fn allocate_slot_rpc_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
        .filter(|p| *p > 0)
        .unwrap_or(50_052)
}

fn warm_model_weight_mb(runtime_model: &str) -> u64 {
    let Some(path) = crate::models::resolve_model_gguf(runtime_model) else {
        return u64::MAX / 4;
    };
    std::fs::metadata(path)
        .map(|m| m.len() / (1024 * 1024))
        .unwrap_or(u64::MAX / 4)
}

fn force_kill_pid(pid: u32) {
    if pid == 0 {
        return;
    }
    #[cfg(unix)]
    unsafe {
        libc::kill(pid as i32, libc::SIGKILL);
    }
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/F", "/T"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SlotStatus {
    pub id: String,
    pub kind: String,
    pub strategy: String,
    #[serde(rename = "displayName")]
    pub display_name: String,
    #[serde(rename = "vramGb")]
    pub vram_gb: u32,
    pub busy: bool,
    pub healthy: bool,
    #[serde(rename = "loadedModels", skip_serializing_if = "Vec::is_empty")]
    pub loaded_models: Vec<String>,
    #[serde(rename = "deviceIds")]
    pub device_ids: Vec<String>,
    #[serde(rename = "tpGroup", skip_serializing_if = "Option::is_none")]
    pub tp_group: Option<String>,
    /// Foreign / leftover VRAM is using this idle GPU; not a Scalattice job.
    #[serde(
        rename = "occupiedExternal",
        skip_serializing_if = "std::ops::Not::not"
    )]
    pub occupied_external: bool,
    /// Current invoke phase (`load` / `prefill` / `decode` / …).
    #[serde(rename = "progressPhase", skip_serializing_if = "Option::is_none")]
    pub progress_phase: Option<String>,
    /// Phase-local progress in `0.0..=1.0` (decode = tokens / max_tokens).
    #[serde(rename = "progressPct", skip_serializing_if = "Option::is_none")]
    pub progress_pct: Option<f32>,
    /// OS pid of the live slot worker (or checked-out invoke process).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    /// Resident set size of that process in MiB (best-effort; Linux + Windows).
    #[serde(rename = "rssMb", skip_serializing_if = "Option::is_none")]
    pub rss_mb: Option<u32>,
    /// GPU / unified memory held by that process on this slot's card(s), MiB.
    #[serde(rename = "vramUsedMb", skip_serializing_if = "Option::is_none")]
    pub vram_used_mb: Option<u32>,
    /// This process's share of device util (GPU SM/CU % or CPU %), when sampled.
    #[serde(rename = "utilPct", skip_serializing_if = "Option::is_none")]
    pub util_pct: Option<u8>,
    /// Live free VRAM for this slot (GiB), from nvidia-smi total−used max.
    /// Preferred over floor(device.total − device.used) on the server (WDDM).
    #[serde(rename = "vramFreeGb", skip_serializing_if = "Option::is_none")]
    pub vram_free_gb: Option<f64>,
}

/// Best-effort RSS for a worker pid. Used in slot status so the dashboard can
/// show what each live process is actually holding.
fn process_rss_mb(pid: u32) -> Option<u32> {
    if pid == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
        for line in status.lines() {
            let Some(rest) = line.strip_prefix("VmRSS:") else {
                continue;
            };
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())?;
            return Some(((kb + 512) / 1024) as u32);
        }
        None
    }
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid.to_string()])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let kb: u64 = String::from_utf8_lossy(&output.stdout).trim().parse().ok()?;
        if kb == 0 {
            return None;
        }
        Some(((kb + 512) / 1024) as u32)
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let output = std::process::Command::new("powershell")
            .creation_flags(CREATE_NO_WINDOW)
            .args([
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                &format!(
                    "(Get-Process -Id {pid} -ErrorAction SilentlyContinue).WorkingSet64"
                ),
            ])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        let bytes: u64 = text.trim().parse().ok()?;
        if bytes == 0 {
            return None;
        }
        Some(((bytes + 512 * 1024) / (1024 * 1024)) as u32)
    }
    #[cfg(all(
        not(target_os = "linux"),
        not(target_os = "macos"),
        not(windows)
    ))]
    {
        let _ = pid;
        None
    }
}

/// GPU indices this slot owns for vendor process maps (CUDA ordinals or amd:N).
fn slot_vendor_gpu_indices(spec: &ComputeSlot) -> Vec<u32> {
    if !spec.cuda_visible.is_empty() {
        return spec.cuda_visible.clone();
    }
    spec.card
        .devices
        .iter()
        .filter_map(|d| {
            d.id.strip_prefix("amd:")
                .or_else(|| d.id.strip_prefix("nvidia:"))
                .and_then(|s| s.parse::<u32>().ok())
        })
        .collect()
}

/// True when process RSS is a fair proxy for accelerator memory (unified / shared iGPU).
fn slot_uses_rss_as_accelerator_mem(spec: &ComputeSlot) -> bool {
    matches!(spec.card.strategy, PoolStrategy::Metal)
        || spec.kind.eq_ignore_ascii_case("integrated")
        || spec.kind.eq_ignore_ascii_case("metal")
}

/// Attribute vendor/OS process-memory maps to this slot's worker pid.
/// When slot GPU indices miss (WDDM `phys_N` ≠ CUDA ordinal), fall back to any
/// sample for this pid so Scalattice usage still shows on single-GPU boxes.
fn process_vram_used_mb(
    pid: u32,
    gpu_indices: &[u32],
    by_gpu_pid: &HashMap<(u32, u32), u32>,
) -> Option<u32> {
    if pid == 0 || by_gpu_pid.is_empty() {
        return None;
    }
    let sum_for = |indices: Option<&[u32]>| -> u32 {
        by_gpu_pid
            .iter()
            .filter(|((gpu, p), _)| {
                *p == pid && indices.map(|idxs| idxs.contains(gpu)).unwrap_or(true)
            })
            .map(|(_, mb)| *mb)
            .fold(0_u32, u32::saturating_add)
    };
    let mut sum = if gpu_indices.is_empty() {
        sum_for(None)
    } else {
        sum_for(Some(gpu_indices))
    };
    if sum == 0 && !gpu_indices.is_empty() {
        sum = sum_for(None);
    }
    if sum == 0 {
        None
    } else {
        Some(sum)
    }
}

fn process_accel_util_pct(
    pid: u32,
    gpu_indices: &[u32],
    by_gpu_pid: &HashMap<(u32, u32), u8>,
) -> Option<u8> {
    if pid == 0 || by_gpu_pid.is_empty() {
        return None;
    }
    let best_for = |indices: Option<&[u32]>| -> Option<u8> {
        let mut best: Option<u8> = None;
        for ((gpu, p), pct) in by_gpu_pid {
            if *p != pid {
                continue;
            }
            if let Some(idxs) = indices {
                if !idxs.contains(gpu) {
                    continue;
                }
            }
            best = Some(best.map(|b| b.max(*pct)).unwrap_or(*pct));
        }
        best
    };
    best_for(if gpu_indices.is_empty() {
        None
    } else {
        Some(gpu_indices)
    })
    .or_else(|| {
        if gpu_indices.is_empty() {
            None
        } else {
            best_for(None)
        }
    })
}

/// Process CPU util % via consecutive samples (Linux /proc or Windows Get-Process).
fn process_cpu_util_pct(pid: u32) -> Option<u8> {
    if pid == 0 {
        return None;
    }
    #[cfg(target_os = "linux")]
    {
        use std::sync::{Mutex, OnceLock};
        use std::time::Instant;
        static PREV: OnceLock<Mutex<HashMap<u32, (u64, u64, Instant)>>> = OnceLock::new();
        let prev = PREV.get_or_init(|| Mutex::new(HashMap::new()));
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let close = stat.rfind(')')?;
        let after = stat.get(close + 2..)?;
        let fields: Vec<&str> = after.split_whitespace().collect();
        // utime (14) stime (15) are fields 11.. after comm — 0-based index 11,12 in `after`.
        let utime: u64 = fields.get(11)?.parse().ok()?;
        let stime: u64 = fields.get(12)?.parse().ok()?;
        let proc_j = utime.saturating_add(stime);
        let total_j = {
            let text = std::fs::read_to_string("/proc/stat").ok()?;
            let cpu = text.lines().next()?;
            let parts: Vec<&str> = cpu.split_whitespace().collect();
            // cpu user nice system idle iowait irq softirq steal
            parts
                .iter()
                .skip(1)
                .take(8)
                .filter_map(|s| s.parse::<u64>().ok())
                .sum::<u64>()
        };
        let now = Instant::now();
        let mut guard = prev.lock().ok()?;
        let Some((prev_proc, prev_total, prev_at)) = guard.get(&pid).copied() else {
            guard.insert(pid, (proc_j, total_j, now));
            return None;
        };
        guard.insert(pid, (proc_j, total_j, now));
        if now.duration_since(prev_at).as_millis() < 200 {
            return None;
        }
        let d_proc = proc_j.saturating_sub(prev_proc);
        let d_total = total_j.saturating_sub(prev_total);
        if d_total == 0 {
            return None;
        }
        // `cpu` line jiffies already sum every core — this is % of the whole machine.
        let pct = ((d_proc as f64 / d_total as f64) * 100.0)
            .round()
            .clamp(0.0, 100.0);
        Some(pct as u8)
    }
    #[cfg(windows)]
    {
        use std::sync::{Mutex, OnceLock};
        use std::time::Instant;
        static PREV: OnceLock<Mutex<HashMap<u32, (f64, Instant)>>> = OnceLock::new();
        let prev = PREV.get_or_init(|| Mutex::new(HashMap::new()));
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let output = std::process::Command::new("powershell")
            .creation_flags(CREATE_NO_WINDOW)
            .args([
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-Command",
                &format!(
                    "(Get-Process -Id {pid} -ErrorAction SilentlyContinue).CPU"
                ),
            ])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let cpu_s: f64 = String::from_utf8_lossy(&output.stdout).trim().parse().ok()?;
        let now = Instant::now();
        let mut guard = prev.lock().ok()?;
        let Some((prev_cpu, prev_at)) = guard.get(&pid).copied() else {
            guard.insert(pid, (cpu_s, now));
            return None;
        };
        guard.insert(pid, (cpu_s, now));
        let dt = now.duration_since(prev_at).as_secs_f64();
        if dt < 0.2 {
            return None;
        }
        let cores = std::thread::available_parallelism()
            .map(|n| n.get() as f64)
            .unwrap_or(1.0)
            .max(1.0);
        let pct = (((cpu_s - prev_cpu).max(0.0) / dt) / cores * 100.0)
            .round()
            .clamp(0.0, 100.0);
        Some(pct as u8)
    }
    #[cfg(target_os = "macos")]
    {
        use std::sync::{Mutex, OnceLock};
        use std::time::Instant;
        static PREV: OnceLock<Mutex<HashMap<u32, (f64, Instant)>>> = OnceLock::new();
        let prev = PREV.get_or_init(|| Mutex::new(HashMap::new()));
        // ps %cpu is averaged since process start — keep a delta via cumulative time if possible.
        let output = std::process::Command::new("ps")
            .args(["-o", "%cpu=", "-p", &pid.to_string()])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let pct: f64 = String::from_utf8_lossy(&output.stdout).trim().parse().ok()?;
        let now = Instant::now();
        let mut guard = prev.lock().ok()?;
        // Seed once so the first heartbeat after spawn does not flash a lifetime average.
        if !guard.contains_key(&pid) {
            guard.insert(pid, (pct, now));
            return None;
        }
        guard.insert(pid, (pct, now));
        Some(pct.round().clamp(0.0, 100.0) as u8)
    }
    #[cfg(all(
        not(target_os = "linux"),
        not(target_os = "macos"),
        not(windows)
    ))]
    {
        let _ = pid;
        None
    }
}

struct SlotWorker {
    spec: ComputeSlot,
    child: Child,
    stdin: ChildStdin,
    reader: BufReader<ChildStdout>,
    busy: bool,
    healthy: bool,
    loaded_models: Vec<String>,
}

/// Worker removed from the map for an in-flight invoke (or warm).
struct SlotCheckout {
    job_id: String,
    since: Instant,
    pid: Option<u32>,
    /// System RAM this job budgets (layer spill / KV-in-RAM / CPU load), held
    /// for the whole checkout. `available_sys_ram_gb` nets this worker's RSS
    /// out of OS "used" so the reservation is not double-counted.
    reserved_sys_ram_gb: u32,
    /// GPU job with layers or KV in system RAM: it computes on CPU cores, so
    /// the CPU slot must stay idle. Warm spills reserve 0 GB but still set this.
    cpu_spill: bool,
    /// Residents at checkout time — status still reports these while the worker
    /// is out of the map for an in-flight invoke.
    loaded_models: Vec<String>,
}

/// Latching cancel for an in-flight invoke.
///
/// Plain `Notify::notify_waiters()` is lost if cancel arrives before the task
/// awaits. This flag sticks so a late waiter still observes the cancel — needed
/// when the invoke is blocked in reconcile / prep before `cancelled().await`.
pub struct JobCancel {
    flag: AtomicBool,
    notify: Notify,
    registered: Instant,
}

/// An invoke spends up to this long in prep/placement before any checkout
/// exists; younger cancel registrations are live work, not orphans.
const JOB_PREP_GRACE: Duration = Duration::from_secs(60);

impl JobCancel {
    fn new() -> Self {
        Self {
            flag: AtomicBool::new(false),
            notify: Notify::new(),
            registered: Instant::now(),
        }
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }

    /// Resolves once cancelled, including if cancel already happened.
    pub async fn cancelled(&self) {
        loop {
            let notified = self.notify.notified();
            if self.is_cancelled() {
                return;
            }
            notified.await;
        }
    }
}

pub struct Supervisor {
    plan: ComputePlan,
    devices: Vec<ComputeDevice>,
    workers: Mutex<HashMap<String, SlotWorker>>,
    changed: Notify,
    /// In-flight job_id → latching cancel (kill worker when router abandons).
    job_cancels: Mutex<HashMap<String, Arc<JobCancel>>>,
    /// Slots whose worker is currently owned by an invoke/warm stack frame.
    checkouts: Mutex<HashMap<String, SlotCheckout>>,
    /// job_id → (phase, pct 0..=1). Sync so invoke_progress callbacks can update it.
    job_progress: std::sync::Mutex<HashMap<String, (String, f32)>>,
    ram_gb: u32,
    /// Held across "check free RAM → record reservation" so two slots cannot
    /// both pass the check for the same RAM (concurrent spill / CPU jobs).
    ram_ledger: Mutex<()>,
    /// On tight RAM, two concurrent GGUF mmaps OOM the box and drop the WebSocket.
    mmap_gate: Mutex<()>,
    occupancy: Mutex<OccupancyWatch>,
    /// NVIDIA slots we refused to start because the driver cannot run this CUDA.
    unusable_slots: HashSet<String>,
    /// Slot ids the server says must not run a model. Replaced on each pong.
    server_blocks: Mutex<HashMap<String, HashSet<String>>>,
    /// Slot ids this process has already seen fail. Kept across pongs.
    local_blocks: Mutex<HashMap<String, HashSet<String>>>,
    /// Metal slots whose GPU decode collapsed/failed; respawned workers skip GPU tiers.
    metal_gpu_unreliable: Mutex<HashSet<String>>,
    /// Windows Job Object: closing this (or supervisor death) kills every slot worker.
    worker_job: crate::supervisor::worker_job::WorkerJob,
    /// Cooperative-cancel wait before hard-kill (cloud `agentRuntimePolicy.cancelGraceMs`).
    cancel_grace_ms: AtomicU64,
}

/// Give up only when the worker stops sending progress/token lines.
/// Decode reports every token (throttled to 400ms). 30s is a missed-beat kill
/// once tokens are flowing, not a limit on opening a large model file.
const WORKER_DECODE_SILENCE: Duration = Duration::from_secs(30);
const WORKER_LOAD_SILENCE: Duration = Duration::from_secs(30);
/// Cold open of a large GGUF, and CPU-heavy prefill, can sit quiet for more
/// than 30s before the next progress line. 30s killed a 27B load and Coder on 8 GB.
const WORKER_PREFILL_SILENCE: Duration = Duration::from_secs(180);
/// While waiting on load/prefill, still ping the cloud ≤ every 15s so the router
/// 30s stall timer cannot cancel a healthy cold mmap (fleet: poorweave).
const WORKER_CLOUD_KEEPALIVE: Duration = Duration::from_secs(15);
/// Absolute wall from invoke start. Phase walls alone still let jobs run 45+ min
/// and outlive clients (fleet: onsite / shunno / SJVL).
/// Shard fabric uploads on Wi‑Fi can need ~15–20 minutes for a couple of GiB.
const WORKER_INVOKE_DEADLINE: Duration = Duration::from_secs(20 * 60);
/// Decode ceiling, measured from the first token. Slow cards with the cache in
/// system RAM were still generating when 12 minutes cut them off.
const WORKER_DECODE_WALL: Duration = Duration::from_secs(10 * 60);
/// Cold weight load wall. Sharing the 12m prefill wall let LAPTOP/SJVL sit in
/// `load_from_file` mmap with 1–2 GB free VRAM until the fleet 6m poll timeout.
const WORKER_LOAD_WALL: Duration = Duration::from_secs(90);
/// Shard loads copy remote layer weights over the fabric. A moving upload is
/// slower than a local mmap; Wi‑Fi can need most of the invoke deadline.
const WORKER_SHARD_LOAD_WALL: Duration = Duration::from_secs(18 * 60);
/// llama.cpp prints nothing during SET_TENSOR. Without a longer silence the
/// 180s load silence killed a live fabric upload after the remote buffer alloc.
const WORKER_SHARD_LOAD_SILENCE: Duration = Duration::from_secs(18 * 60);
/// No first token yet: hop as agent_busy so the router tries another machine
/// instead of stacking invoke_timeout. Same rule for every accelerator — we do
/// not special-case GPU SKUs (slow cards, wedged offload, bad drivers all hop).
const WORKER_FIRST_TOKEN_HOP: Duration = Duration::from_secs(4 * 60);
/// Must exceed invoke deadline or Full Debug reclaim kills mid-decode.
const STUCK_CHECKOUT: Duration = Duration::from_secs(30 * 60);

/// System RAM never handed to jobs: the OS and the owner's apps keep at least
/// 4 GB or 15% of RAM, whichever is larger.
fn os_ram_floor_gb(ram_gb: u32) -> u32 {
    (ram_gb.saturating_mul(15).div_ceil(100)).max(4)
}

#[cfg(test)]
fn worker_silence_for_phase(phase: &str) -> Duration {
    worker_silence_for_phase_kind(phase, false)
}

fn worker_silence_for_phase_kind(phase: &str, shard_load: bool) -> Duration {
    match phase.to_ascii_lowercase().as_str() {
        "decode" => WORKER_DECODE_SILENCE,
        // "start"/"load"/"evict" — opening, mmap, or tearing down a large GGUF can
        // sit quiet well past 30s (fleet: poorweave 27B unload → one-strike damage).
        // The phase wall below still caps a wedged progress-pinging mmap.
        "prefill" | "context" | "load" | "start" | "evict" | "resolve" if shard_load => {
            WORKER_SHARD_LOAD_SILENCE
        }
        "prefill" | "context" | "load" | "start" | "evict" | "resolve" => WORKER_PREFILL_SILENCE,
        _ => WORKER_LOAD_SILENCE,
    }
}

fn fault_text(code: &str, detail: &str) -> String {
    format!("{code} {detail}").to_ascii_lowercase()
}

fn slot_resource_failure(text: &str) -> bool {
    text.contains("invoke_timeout")
        || text.contains("provider_timeout")
        || text.contains("insufficient_vram")
        || text.contains("no_vision_capacity")
        || text.contains("out of memory")
        || text.contains("out_of_memory")
        || text.contains("model_out_of_memory")
        || text.contains("provider_out_of_memory")
        || text.contains("cudamalloc")
        || text.contains("cuda malloc")
        || text.contains("failed to allocate")
        || text.contains("out of device memory")
        || text.contains("mps backend out of memory")
        || text
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "oom")
}

fn shared_weight_failure(text: &str) -> bool {
    if text.contains("disk_full")
        || text.contains("disk full")
        || text.contains("no space left")
        || text.contains("model_not_installed")
        || text.contains("model not installed")
        || text.contains("weights not found")
        || text.contains("unknown architecture")
        || text.contains("unknown model architecture")
    {
        return true;
    }
    let missing = text.contains("no such file") || text.contains("failed to open");
    let weight = text.contains("gguf") || text.contains("safetensors") || text.contains("weight");
    missing && weight
}

fn load_failure(text: &str) -> bool {
    text.contains("model_load_failed")
        || text.contains("diffusers load failed")
        || text.contains("diffusers snapshot missing")
}

fn family_from_text(text: &str) -> Option<&'static str> {
    if text.contains("ptx")
        || text.contains("failed to initialize cuda")
        || text.contains("cuda driver")
        || text.contains("libcuda")
        || text.contains("libnvidia")
        || text.contains("cublas")
        || text.contains("nvidia driver")
        || text.contains("isn't compatible with the graphics")
    {
        return Some("nvidia");
    }
    if text.contains("rocm")
        || text.contains("amdgpu")
        || text.contains("hsa_")
        || text.contains("hip error")
        || text.contains("amd driver")
    {
        return Some("amd");
    }
    if text.contains("level-zero")
        || text.contains("level zero")
        || text.contains("ze_result")
        || text.contains("oneapi")
        || text.contains("intel arc")
        || text.contains("intel gpu")
    {
        return Some("intel");
    }
    if text.contains("failed to initialize metal")
        || text.contains("metal shader")
        || text.contains("metal library")
        || text.contains("apple gpu")
    {
        return Some("apple");
    }
    None
}

fn generic_driver_failure(text: &str) -> bool {
    text.contains("graphics driver") || text.contains("driver is too old")
}

/// `slot`, `machine`, `nvidia`, `amd`, `intel`, `apple`, or `origin` (same vendor as the card that failed).
fn fault_scope(code: &str, detail: &str) -> &'static str {
    let text = fault_text(code, detail);
    if slot_resource_failure(&text) {
        return "slot";
    }
    if shared_weight_failure(&text) {
        return "machine";
    }
    if let Some(family) = family_from_text(&text) {
        return family;
    }
    if load_failure(&text) {
        return "machine";
    }
    if generic_driver_failure(&text) {
        return "origin";
    }
    "slot"
}

fn slot_family(slot: &ComputeSlot) -> Option<&'static str> {
    if slot.kind == "cpu" || matches!(slot.card.strategy, PoolStrategy::CpuOnly) {
        return None;
    }
    if slot.kind == "metal" || matches!(slot.card.strategy, PoolStrategy::Metal) {
        return Some("apple");
    }
    let mut intel = false;
    let mut amd = false;
    let mut nvidia = false;
    for device in &slot.card.devices {
        let id = device.id.to_ascii_lowercase();
        if id.contains("intel") {
            intel = true;
        } else if id.contains("amd:") || id.contains("pci-amd") || id.contains("amdgpu") {
            amd = true;
        } else if id.contains("nvidia:") {
            nvidia = true;
        }
    }
    if intel {
        return Some("intel");
    }
    if amd {
        return Some("amd");
    }
    if nvidia || slot_requires_nvidia_cuda(slot) {
        return Some("nvidia");
    }
    None
}

fn slots_in_family<'a>(slots: &'a [ComputeSlot], family: &str) -> Vec<String> {
    slots
        .iter()
        .filter(|slot| slot_family(slot) == Some(family))
        .map(|slot| slot.id.clone())
        .collect()
}

fn slot_requires_nvidia_cuda(slot: &ComputeSlot) -> bool {
    matches!(
        slot.card.strategy,
        PoolStrategy::Single | PoolStrategy::TensorParallel
    )
}

fn nvidia_slots_unusable(slots: &[ComputeSlot], unusable: &HashSet<String>) -> bool {
    slots
        .iter()
        .any(|slot| unusable.contains(&slot.id) && slot_requires_nvidia_cuda(slot))
}

fn worker_wall_for_phase_kind(phase: &str, shard_load: bool) -> Duration {
    match phase.to_ascii_lowercase().as_str() {
        "decode" => WORKER_DECODE_WALL,
        // Evict is weight teardown (same class as cold load), not decode.
        "load" | "start" | "evict" if shard_load => WORKER_SHARD_LOAD_WALL,
        "load" | "start" | "evict" => WORKER_LOAD_WALL,
        // prefill / context — soft hop before first token (not a 12‑minute burn)
        _ => WORKER_FIRST_TOKEN_HOP,
    }
}

fn phase_before_first_token(phase: &str) -> bool {
    !matches!(phase.to_ascii_lowercase().as_str(), "decode")
}

/// Phases that may sit quiet for a long time without a real progress tick — still
/// ping the cloud so the router stall timer does not cancel a healthy cold path.
fn phase_sends_cloud_keepalive(phase: &str) -> bool {
    matches!(
        phase.to_ascii_lowercase().as_str(),
        "start" | "load" | "prefill" | "context" | "evict"
    )
}

/// Pre-token phases (incl. evict/load) hop as agent_busy; decode is a real timeout.
fn phase_limit_error(phase: &str, timeout_detail: &str) -> anyhow::Error {
    if phase_before_first_token(phase) {
        crate::invoke_code::coded(
            crate::invoke_code::InvokeErrorCode::AgentBusy,
            format!("accelerator stalled in {phase}; trying another machine"),
        )
    } else {
        crate::invoke_code::coded(
            crate::invoke_code::InvokeErrorCode::InvokeTimeout,
            timeout_detail.to_string(),
        )
    }
}

fn silence_kill_error(phase: &str) -> anyhow::Error {
    phase_limit_error(phase, "worker made no progress")
}

fn wall_kill_error(phase: &str) -> anyhow::Error {
    phase_limit_error(phase, "exceeded wall-clock limit")
}

fn deadline_kill_error(phase: &str, deadline_secs: u64) -> anyhow::Error {
    if phase_before_first_token(phase) {
        crate::invoke_code::coded(
            crate::invoke_code::InvokeErrorCode::AgentBusy,
            format!(
                "accelerator too slow before first token ({deadline_secs}s); trying another machine"
            ),
        )
    } else {
        crate::invoke_code::coded(
            crate::invoke_code::InvokeErrorCode::InvokeTimeout,
            format!("exceeded absolute invoke deadline ({deadline_secs}s)"),
        )
    }
}

impl Supervisor {
    /// Kill every tracked slot worker and reap leftover role-image processes.
    /// Safe to call while other Arcs still exist — clears this instance's map.
    pub async fn shutdown(&self) {
        let mut workers = self.workers.lock().await;
        let ids: Vec<String> = workers.keys().cloned().collect();
        for id in ids {
            if let Some(mut w) = workers.remove(&id) {
                let _ = w.child.kill().await;
                let _ = w.child.wait().await;
            }
        }
        workers.clear();
        drop(workers);
        // Checked-out workers sit outside `workers`. Kill those PIDs only.
        // Do not reap by image name here: a replacement supervisor may already
        // have spawned `scalattice-slot-{id}`, and a name reap kills that live
        // process. The next write then fails with Broken pipe (os error 32)
        // or "The pipe is being closed" (os error 232). Orphans are reaped
        // at the start of the next `spawn_worker`, before the new process exists.
        let checkout_pids: Vec<u32> = self
            .checkouts
            .lock()
            .await
            .values()
            .filter_map(|c| c.pid)
            .collect();
        for pid in checkout_pids {
            force_kill_pid(pid);
        }
        self.checkouts.lock().await.clear();
    }

    pub async fn start(devices: &[ComputeDevice]) -> Result<Arc<Self>> {
        let plan = build_compute_slots(devices)?;
        info!(
            slots = plan.slots.len(),
            tp_groups = plan.tp_groups.len(),
            "compute supervisor partitioning slots"
        );
        // Reap orphans from a previous supervisor Arc / failed handshake before
        // we spawn — otherwise Task Manager shows two scalattice-slot-cuda-0.
        for slot in &plan.slots {
            crate::supervisor::worker_job::reap_slot_image_processes(&slot.id);
        }
        let cuda_version = crate::specs::detect_cuda_version();
        let block_nvidia = crate::specs::nvidia_driver_too_old(cuda_version.as_deref());
        if block_nvidia {
            warn!(
                cuda = cuda_version.as_deref().unwrap_or(""),
                "{}",
                crate::specs::accelerator_incompatible_message()
            );
        }
        let worker_job = crate::supervisor::worker_job::WorkerJob::create()
            .context("create slot-worker job object (orphan prevention)")?;
        let worker_job = Arc::new(worker_job);
        let mut workers = HashMap::new();
        let mut unusable_slots = HashSet::new();
        let mut spawn_futs = Vec::new();
        for slot in &plan.slots {
            if block_nvidia && slot_requires_nvidia_cuda(slot) {
                warn!(
                    slot = %slot.id,
                    "graphics slot not started; NVIDIA driver cannot run this agent"
                );
                unusable_slots.insert(slot.id.clone());
                continue;
            }
            let slot = slot.clone();
            let worker_job = Arc::clone(&worker_job);
            spawn_futs.push(async move {
                let id = slot.id.clone();
                let kind = slot.kind.clone();
                let needs_nvidia = slot_requires_nvidia_cuda(&slot);
                let outcome = spawn_worker(&slot, false, worker_job.as_ref()).await;
                (id, kind, needs_nvidia, outcome)
            });
        }
        for (id, kind, needs_nvidia, outcome) in futures_util::future::join_all(spawn_futs).await {
            match outcome {
                Ok(w) => {
                    if w.healthy {
                        info!(slot = %id, kind = %kind, "slot worker ready");
                    } else {
                        if needs_nvidia {
                            warn!(
                                slot = %id,
                                "{}",
                                crate::specs::accelerator_incompatible_message()
                            );
                        } else {
                            warn!(slot = %id, "graphics slot not started");
                        }
                        unusable_slots.insert(id.clone());
                    }
                    workers.insert(id, w);
                }
                Err(err) => {
                    warn!(slot = %id, error = %err, "failed to spawn slot worker");
                }
            }
        }
        if workers.is_empty() && unusable_slots.is_empty() {
            bail!("no compute slot workers started");
        }
        let ram_gb = crate::specs::detect_ram_gb().unwrap_or(16);
        // All spawn tasks finished, so this should be the sole Arc owner.
        let worker_job = Arc::try_unwrap(worker_job)
            .map_err(|_| anyhow::anyhow!("worker job Arc still shared after parallel spawn"))?;
        Ok(Arc::new(Self {
            plan,
            devices: devices.to_vec(),
            workers: Mutex::new(workers),
            changed: Notify::new(),
            job_cancels: Mutex::new(HashMap::new()),
            checkouts: Mutex::new(HashMap::new()),
            job_progress: std::sync::Mutex::new(HashMap::new()),
            ram_gb,
            ram_ledger: Mutex::new(()),
            mmap_gate: Mutex::new(()),
            occupancy: Mutex::new(OccupancyWatch::new()),
            unusable_slots,
            server_blocks: Mutex::new(HashMap::new()),
            local_blocks: Mutex::new(HashMap::new()),
            metal_gpu_unreliable: Mutex::new(HashSet::new()),
            worker_job,
            cancel_grace_ms: AtomicU64::new(8_000),
        }))
    }

    pub fn set_cancel_grace_ms(&self, ms: u64) {
        let clamped = if ms == 0 {
            8_000
        } else {
            ms.clamp(500, 60_000)
        };
        self.cancel_grace_ms.store(clamped, Ordering::Relaxed);
    }

    fn cancel_grace(&self) -> Duration {
        Duration::from_millis(self.cancel_grace_ms.load(Ordering::Relaxed).max(500))
    }

    async fn metal_gpu_unreliable_for(&self, slot_id: &str) -> bool {
        self.metal_gpu_unreliable.lock().await.contains(slot_id)
    }

    async fn note_metal_decode_failure(&self, slot_id: &str, error: &str) {
        let is_metal = self
            .plan
            .slots
            .iter()
            .any(|s| s.id == slot_id && matches!(s.card.strategy, PoolStrategy::Metal));
        if !is_metal {
            return;
        }
        let detail = error.to_ascii_lowercase();
        if !(detail.contains("vocab_zero_collapse")
            || detail.contains("decode error -3")
            || detail.contains("unknown(-3)")
            || (detail.contains("decode prompt") && detail.contains("decode error")))
        {
            return;
        }
        if self
            .metal_gpu_unreliable
            .lock()
            .await
            .insert(slot_id.to_string())
        {
            info!(
                slot = %slot_id,
                "Metal GPU decode marked unreliable; future workers skip GPU tiers"
            );
        }
    }

    async fn spawn_plan_worker(&self, slot: &ComputeSlot) -> Result<SlotWorker> {
        let metal = self.metal_gpu_unreliable_for(&slot.id).await;
        spawn_worker(slot, metal, &self.worker_job).await
    }

    /// Refuse a router preferred pin that cannot host this job on nameplate or
    /// live free VRAM — before claim / progress so stream failover can hop.
    async fn preferred_pin_capacity_error(
        plan: &ComputePlan,
        placement: &Placement,
        model: &CatalogModel,
        need_vision: bool,
        _n_ctx: u32,
        workers: &Mutex<HashMap<String, SlotWorker>>,
    ) -> Option<anyhow::Error> {
        if matches!(placement.card.strategy, PoolStrategy::CpuOnly) {
            return None;
        }
        let pin_label = placement
            .slot_ids
            .first()
            .map(|s| s.as_str())
            .unwrap_or("?");
        if need_vision {
            // Image-job floor / nameplate only. Requiring gpu_full here falsely
            // refuses mid-cards (RTX 5050 8 GB) that serve VL with KV offload —
            // same hosts pass the unpinned path (fleet: DESKTOP-SJVL4OL).
            let need = crate::models::image_job_min_vram_gb(model);
            if !crate::models::can_serve_vision_on_card(model, &placement.card) {
                return Some(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::InsufficientVram,
                    format!(
                        "preferred slot {pin_label} cannot serve vision for {} (need {need} GB GPU)",
                        model.model_id
                    ),
                ));
            }
        }
        let live_cuda = crate::specs::live_cuda_free_vram_by_index();
        let guard = workers.lock().await;
        for sid in &placement.slot_ids {
            let Some(slot) = plan.slots.iter().find(|s| s.id == *sid) else {
                continue;
            };
            let reclaim_our_warm = guard.get(sid).is_some_and(|w| !w.loaded_models.is_empty());
            if !accelerator_live_can_place(slot, &live_cuda, model, reclaim_our_warm) {
                let free = slot_live_free_gb(slot, &live_cuda)
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "unknown".into());
                return Some(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::InsufficientVram,
                    format!(
                        "preferred slot {sid}: insufficient_vram: GPU slot has no placeable offload (live free VRAM too small, free={free} GB, nameplate={} GB)",
                        slot.card.total_vram_gb
                    ),
                ));
            }
        }
        None
    }

    /// Prefer a healthy idle worker for a pinned claim. Respawn once if unhealthy.
    async fn claim_pin_slot_error(
        &self,
        sid: &str,
        blocked: &HashSet<String>,
        occupied: &HashSet<String>,
    ) -> Option<anyhow::Error> {
        if blocked.contains(sid) {
            return Some(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                format!("preferred slot {sid} is blocked for this model"),
            ));
        }
        if occupied.contains(sid) {
            return Some(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                format!("preferred slot {sid} is occupied externally"),
            ));
        }
        {
            let workers = self.workers.lock().await;
            if workers.get(sid).is_none() {
                drop(workers);
                return Some(self.err_missing_slot_worker(sid).await);
            }
            let worker = workers.get(sid).expect("worker present");
            if worker.busy {
                return Some(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                    format!("preferred slot {sid} is busy"),
                ));
            }
            if worker.healthy {
                return None;
            }
        }
        // Unhealthy: kill + respawn once, then re-check.
        let Some(spec) = self.plan.slots.iter().find(|s| s.id == sid).cloned() else {
            return Some(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                format!("preferred slot {sid} is not on this machine"),
            ));
        };
        {
            let mut workers = self.workers.lock().await;
            if let Some(mut old) = workers.remove(sid) {
                let _ = old.child.kill().await;
                let _ = old.child.wait().await;
            }
        }
        match self.spawn_plan_worker(&spec).await {
            Ok(mut w) => {
                w.busy = false;
                w.healthy = true;
                self.workers.lock().await.insert(sid.to_string(), w);
                info!(slot = %sid, "respawned unhealthy slot worker before pin claim");
                self.changed.notify_waiters();
                None
            }
            Err(err) => {
                warn!(
                    slot = %sid,
                    error = %err,
                    "failed to respawn unhealthy slot worker before pin claim"
                );
                Some(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                    format!("preferred slot {sid} is unhealthy"),
                ))
            }
        }
    }

    pub fn plan(&self) -> &ComputePlan {
        &self.plan
    }

    pub fn devices(&self) -> &[ComputeDevice] {
        &self.devices
    }

    /// Devices for in-process tier-2.5 split: always **one** idle slot.
    ///
    /// Never hand the parent the full multi-GPU TP pool — that loads every card
    /// in-process (fleet: ornith tier2.5 → OOM / WebSocket reset / false DAMAGED).
    pub async fn devices_for_split(
        &self,
        model: &crate::protocol::CatalogModel,
        ram_gb: u32,
        cpu_ram_headroom_gb: u32,
    ) -> Result<Vec<ComputeDevice>, anyhow::Error> {
        let idle = self.routing_idle_slot_ids().await;
        if idle.is_empty() {
            return Err(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                format!("no idle compute slot for {}", model.model_id),
            ));
        }
        let live_cuda = crate::specs::live_cuda_free_vram_by_index();
        let reclaimable = self.reclaimable_warm_slot_ids(&idle).await;

        // Prefer a single accelerator that can place on live free VRAM.
        let mut best_live: Option<&crate::compute_pool::ComputeSlot> = None;
        for slot in &self.plan.slots {
            if slot.kind == "cpu" || !idle.iter().any(|id| id == &slot.id) {
                continue;
            }
            if !accelerator_live_can_place(slot, &live_cuda, model, reclaimable.contains(&slot.id))
            {
                continue;
            }
            best_live = Some(match best_live {
                None => slot,
                Some(cur) => {
                    if slot.card.total_vram_gb > cur.card.total_vram_gb {
                        slot
                    } else if slot.card.total_vram_gb == cur.card.total_vram_gb
                        && slot.priority < cur.priority
                    {
                        slot
                    } else {
                        cur
                    }
                }
            });
        }

        let slot = if let Some(slot) = best_live {
            slot
        } else {
            let sys_avail = self.available_sys_ram_gb().await;
            let reclaim_ram = self.reclaimable_warm_sys_ram_gb(&reclaimable).await;
            let placement = pick_placement_with_cpu(
                &self.plan,
                &idle,
                model,
                ram_gb,
                cpu_ram_headroom_gb,
                &self.devices,
                false,
                crate::specs::cpu_logical_cores(),
                sys_avail,
                &reclaimable,
                &reclaim_ram,
                false,
                0,
            );
            let Some(placement) = placement else {
                return Err(placement_miss_detail(
                    &self.plan,
                    &idle,
                    model,
                    false,
                    &reclaimable,
                    sys_avail,
                    &reclaim_ram,
                    ram_gb,
                    cpu_ram_headroom_gb,
                    0,
                )
                .into());
            };
            // Collapse TP / multi-slot placements to the first sibling only.
            let sid = placement.slot_ids.first().cloned().unwrap_or_default();
            self.plan
                .slots
                .iter()
                .find(|s| s.id == sid)
                .ok_or_else(|| {
                    anyhow::anyhow!("split placement slot {sid} missing from compute plan")
                })?
        };

        let device = self
            .device_for_slot(slot)
            .ok_or_else(|| anyhow::anyhow!("no compute device for split slot {}", slot.id))?;
        Ok(vec![device])
    }

    fn device_for_slot(&self, slot: &crate::compute_pool::ComputeSlot) -> Option<ComputeDevice> {
        if let Some(pd) = slot.card.devices.first() {
            if let Some(d) = self.devices.iter().find(|d| d.id == pd.id) {
                let mut out = d.clone();
                out.enabled = true;
                return Some(out);
            }
        }
        if let Some(idx) = slot.cuda_visible.first() {
            let want = format!("nvidia:{idx}");
            if let Some(d) = self.devices.iter().find(|d| d.id == want) {
                let mut out = d.clone();
                out.enabled = true;
                return Some(out);
            }
        }
        self.devices.iter().find(|d| d.id == slot.id).map(|d| {
            let mut out = d.clone();
            out.enabled = true;
            out
        })
    }

    /// Serialize heavy GGUF mmaps (including in-process split) so two loads cannot
    /// OOM the parent and drop the cloud WebSocket.
    pub async fn lock_mmap_gate(&self) -> Result<tokio::sync::MutexGuard<'_, ()>, anyhow::Error> {
        match tokio::time::timeout(Duration::from_secs(45), self.mmap_gate.lock()).await {
            Ok(guard) => Ok(guard),
            Err(_) => Err(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::AgentBusy,
                "agent_busy: waiting for mmap gate",
            )),
        }
    }

    /// `None` is an old server and must not wipe blocks learned earlier.
    pub async fn apply_server_blocks(&self, blocks: Option<Vec<(String, Vec<String>)>>) {
        let Some(blocks) = blocks else {
            return;
        };
        let mut map = HashMap::new();
        for (model, slots) in blocks {
            let key = model.trim().to_ascii_lowercase();
            if key.is_empty() {
                continue;
            }
            let set = map.entry(key).or_insert_with(HashSet::new);
            for slot in slots {
                let id = slot.trim();
                if !id.is_empty() {
                    set.insert(id.to_string());
                }
            }
        }
        *self.server_blocks.lock().await = map.clone();
        // The server list is the durable set. Drop a local block it has cleared.
        *self.local_blocks.lock().await = map;
    }

    async fn blocked_slot_ids(&self, model_id: &str) -> HashSet<String> {
        let key = model_id.trim().to_ascii_lowercase();
        let mut out = HashSet::new();
        if let Some(ids) = self.server_blocks.lock().await.get(&key) {
            out.extend(ids.iter().cloned());
        }
        if let Some(ids) = self.local_blocks.lock().await.get(&key) {
            out.extend(ids.iter().cloned());
        }
        out
    }

    async fn note_slot_failure(&self, model_id: &str, slot_id: &str, code: &str, detail: &str) {
        let scope = fault_scope(code, detail);
        let mut ids = Vec::new();
        match scope {
            "machine" => ids.extend(self.plan.slots.iter().map(|slot| slot.id.clone())),
            "nvidia" | "amd" | "intel" | "apple" => {
                ids.extend(slots_in_family(&self.plan.slots, scope));
                if ids.is_empty() && !slot_id.is_empty() {
                    ids.push(slot_id.to_string());
                }
            }
            "origin" => {
                let family = self
                    .plan
                    .slots
                    .iter()
                    .find(|slot| slot.id == slot_id)
                    .and_then(slot_family);
                if let Some(family) = family {
                    ids.extend(slots_in_family(&self.plan.slots, family));
                }
            }
            _ => {}
        }
        if ids.is_empty() && !slot_id.is_empty() && scope != "machine" {
            let text = fault_text(code, detail);
            if slot_resource_failure(&text) {
                ids.push(slot_id.to_string());
            }
        }
        if ids.is_empty() {
            return;
        }
        let key = model_id.trim().to_ascii_lowercase();
        if key.is_empty() {
            return;
        }
        let mut local = self.local_blocks.lock().await;
        let set = local.entry(key).or_insert_with(HashSet::new);
        for id in ids {
            set.insert(id);
        }
    }

    async fn register_job_cancel(&self, job_id: &str) -> Arc<JobCancel> {
        let cancel = Arc::new(JobCancel::new());
        self.job_cancels
            .lock()
            .await
            .insert(job_id.to_string(), cancel.clone());
        cancel
    }

    async fn clear_job_cancel(&self, job_id: &str) {
        self.job_cancels.lock().await.remove(job_id);
    }

    /// Kill an in-flight invoke (router abandon / timeout). Returns true if a job was signaled.
    pub async fn cancel_invoke(&self, job_id: &str) -> bool {
        let Some(cancel) = self.job_cancels.lock().await.get(job_id).cloned() else {
            return false;
        };
        cancel.cancel();
        true
    }

    /// Signal every registered in-flight job to abort (admin stop-all / session reconnect).
    pub async fn cancel_all_invokes(&self) -> usize {
        let cancels: Vec<Arc<JobCancel>> =
            self.job_cancels.lock().await.values().cloned().collect();
        let n = cancels.len();
        for cancel in cancels {
            cancel.cancel();
        }
        n
    }

    /// Cancel in-flight work and wait for workers to die so the next load does
    /// not mmap beside a still-resident GGUF (16 GB boxes reset the WebSocket).
    pub async fn cancel_all_invokes_and_drain(&self, timeout: Duration) -> usize {
        let n = self.cancel_all_invokes().await;
        let deadline = Instant::now() + timeout;
        while !self.checkouts.lock().await.is_empty() {
            if Instant::now() >= deadline {
                let checkouts = self.checkouts.lock().await;
                for (slot, checkout) in checkouts.iter() {
                    if let Some(pid) = checkout.pid {
                        warn!(slot = %slot, pid, "force-killing leftover checkout after cancel");
                        force_kill_pid(pid);
                    }
                }
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        n
    }

    async fn lock_mmap_if_needed(
        &self,
        incoming_weight_gb: f64,
    ) -> Option<tokio::sync::MutexGuard<'_, ()>> {
        if self.ram_has_room_for_mmap(incoming_weight_gb) {
            return None;
        }
        // Bound wait so a long Warm holding the gate cannot stall the supervisor
        // forever; preload skips this round and the next tick retries.
        match tokio::time::timeout(Duration::from_secs(45), self.mmap_gate.lock()).await {
            Ok(guard) => Some(guard),
            Err(_) => {
                warn!(
                    need_gb = format!("{incoming_weight_gb:.1}"),
                    "timed out waiting for mmap gate; skipping preload this pass"
                );
                None
            }
        }
    }

    /// True when remaining system RAM can hold `incoming_weight_gb` on top of
    /// what is already used, after OS reserve. Not a machine-size class.
    fn ram_has_room_for_mmap(&self, incoming_weight_gb: f64) -> bool {
        if incoming_weight_gb <= 0.0 {
            return true;
        }
        let ram = f64::from(self.ram_gb.max(1));
        let used = f64::from(crate::specs::detect_ram_used_gb().unwrap_or(0));
        let reserve = crate::specs::system_ram_reserve_gb(self.ram_gb);
        let avail = (ram - used).max(0.0);
        avail + 0.05 >= incoming_weight_gb + reserve
    }

    async fn any_slot_has_runtime(&self, runtime_model: &str, model_id: &str) -> bool {
        // Never block placement prep on a wedged workers mutex (fleet: SJVL /
        // Laptop "timed out preparing placement" while slots looked idle).
        let workers = match tokio::time::timeout(Duration::from_secs(2), self.workers.lock()).await
        {
            Ok(guard) => guard,
            Err(_) => {
                warn!("workers lock busy during warm check; treating as cold load");
                return false;
            }
        };
        workers.values().any(|w| {
            w.loaded_models.iter().any(|m| {
                (!runtime_model.is_empty() && m.eq_ignore_ascii_case(runtime_model))
                    || (!model_id.is_empty() && m.eq_ignore_ascii_case(model_id))
            })
        })
    }

    /// True when a slot is checked out for real work.
    /// Cancel waiters alone do not count: a wedged invoke can leave orphans in
    /// `job_cancels` after workers are idle, which used to block Busy heal forever.
    pub async fn has_in_flight_work(&self) -> bool {
        if !self.checkouts.lock().await.is_empty() {
            return true;
        }
        self.job_cancels
            .lock()
            .await
            .values()
            .any(|c| c.registered.elapsed() < JOB_PREP_GRACE)
    }

    /// Drop every cancel registration (after notify). Call when healing orphan Busy.
    pub async fn clear_all_job_cancels(&self) {
        self.job_cancels.lock().await.clear();
    }

    async fn mark_checkout(
        &self,
        slot_id: &str,
        job_id: &str,
        pid: Option<u32>,
        loaded_models: Vec<String>,
    ) {
        self.mark_checkout_reserved(slot_id, job_id, pid, 0, loaded_models)
            .await;
    }

    async fn mark_checkout_reserved(
        &self,
        slot_id: &str,
        job_id: &str,
        pid: Option<u32>,
        reserved_sys_ram_gb: u32,
        loaded_models: Vec<String>,
    ) {
        self.checkouts.lock().await.insert(
            slot_id.to_string(),
            SlotCheckout {
                job_id: job_id.to_string(),
                since: Instant::now(),
                pid,
                reserved_sys_ram_gb,
                cpu_spill: false,
                loaded_models,
            },
        );
    }

    async fn mark_checkout_spill(&self, slot_id: &str) {
        if let Some(c) = self.checkouts.lock().await.get_mut(slot_id) {
            c.cpu_spill = true;
        }
    }

    async fn clear_checkout(&self, slot_id: &str) {
        let job_id = self
            .checkouts
            .lock()
            .await
            .remove(slot_id)
            .map(|row| row.job_id);
        if let Some(job_id) = job_id {
            self.clear_job_progress(&job_id);
        }
    }

    /// Record phase-local progress for an in-flight invoke (0..=1).
    pub fn note_job_progress(&self, job_id: &str, phase: &str, pct: f32) {
        let id = job_id.trim();
        let phase = phase.trim();
        if id.is_empty() || phase.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.job_progress.lock() {
            guard.insert(id.to_string(), (phase.to_string(), pct.clamp(0.0, 1.0)));
        }
    }

    pub fn clear_job_progress(&self, job_id: &str) {
        let id = job_id.trim();
        if id.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.job_progress.lock() {
            guard.remove(id);
        }
    }

    /// Claim saw an empty worker map entry. Checked-out slots are busy (not "missing");
    /// truly gone workers get a best-effort respawn. Always surface AgentBusy so the
    /// router can failover instead of stacking `slot worker cuda-N missing` damage.
    async fn err_missing_slot_worker(&self, slot_id: &str) -> anyhow::Error {
        if self.checkouts.lock().await.contains_key(slot_id) {
            return crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::AgentBusy,
                format!("slot {slot_id} is checked out"),
            );
        }
        if let Some(spec) = self.plan.slots.iter().find(|s| s.id == slot_id).cloned() {
            let workers = self.workers.lock().await;
            if !workers.contains_key(slot_id) {
                drop(workers);
                match self.spawn_plan_worker(&spec).await {
                    Ok(mut w) => {
                        w.busy = false;
                        let mut workers = self.workers.lock().await;
                        if !workers.contains_key(slot_id) {
                            workers.insert(slot_id.to_string(), w);
                            info!(slot = %slot_id, "respawned missing slot worker after claim miss");
                            self.changed.notify_waiters();
                        } else {
                            let _ = w.child.kill().await;
                            let _ = w.child.wait().await;
                        }
                    }
                    Err(err) => {
                        warn!(
                            slot = %slot_id,
                            error = %err,
                            "failed to respawn missing slot worker after claim miss"
                        );
                    }
                }
            }
        }
        crate::invoke_code::coded(
            crate::invoke_code::InvokeErrorCode::AgentBusy,
            format!("slot {slot_id} temporarily unavailable"),
        )
    }

    /// RAM a new job may reserve: nameplate minus the OS/app floor, minus
    /// foreign use (OS "used" without our reserving workers' RSS), minus every
    /// live reservation for its job's whole lifetime. Counting reservations in
    /// full (not RSS) keeps mmap'd spill weights, which OS "used" often omits,
    /// from being handed to a second job.
    async fn available_sys_ram_gb(&self) -> u32 {
        let used_mb = u64::from(crate::specs::detect_ram_used_gb().unwrap_or(0)) * 1024;
        let (reserved_gb, ours_mb) = {
            let checkouts = self.checkouts.lock().await;
            let reserved: u32 = checkouts.values().map(|c| c.reserved_sys_ram_gb).sum();
            let ours: u64 = checkouts
                .values()
                .filter(|c| c.reserved_sys_ram_gb > 0)
                .filter_map(|c| c.pid)
                .filter_map(process_rss_mb)
                .map(u64::from)
                .sum();
            (reserved, ours)
        };
        let foreign_gb = (used_mb.saturating_sub(ours_mb) / 1024) as u32;
        self.ram_gb
            .saturating_sub(os_ram_floor_gb(self.ram_gb))
            .saturating_sub(foreign_gb)
            .saturating_sub(reserved_gb)
    }

    /// A GPU job spilling layers/KV to RAM runs those parts on CPU cores, so it
    /// and a CPU-slot job must not run at once.
    async fn spill_cpu_conflict(&self, slot_id: &str, spills: bool) -> Option<String> {
        let checkouts = self.checkouts.lock().await;
        if self.slot_is_cpu(slot_id) {
            let spilling = checkouts
                .iter()
                .any(|(id, c)| !self.slot_is_cpu(id) && c.cpu_spill);
            return spilling.then(|| "cpu cores are in use by a GPU job spilling to RAM".to_string());
        }
        if !spills {
            return None;
        }
        let cpu_busy = checkouts.keys().any(|id| self.slot_is_cpu(id));
        cpu_busy.then(|| "cpu slot is running a job; spilling to RAM would contend".to_string())
    }

    /// Put a worker back after invoke/warm. If reconcile already respawned a healthy
    /// idle worker into this slot, kill the returning process instead of clobbering it.
    async fn return_worker(&self, slot_id: String, mut worker: SlotWorker) {
        worker.busy = false;
        self.clear_checkout(&slot_id).await;
        let mut workers = self.workers.lock().await;
        if let Some(existing) = workers.get(&slot_id) {
            if existing.healthy && !existing.busy {
                warn!(
                    slot = %slot_id,
                    "discarding returning worker; slot already reclaimed"
                );
                let _ = worker.child.kill().await;
                let _ = worker.child.wait().await;
                return;
            }
        }
        workers.insert(slot_id, worker);
        drop(workers);
        self.changed.notify_waiters();
    }

    /// Detect lied-about busy: orphan `busy` flags, stale checkouts, missing workers.
    /// Safe to call from the heartbeat path under load.
    ///
    /// Never holds `workers` and `checkouts` at the same time — opposite lock
    /// orders between this and `slot_statuses()` previously deadlocked and left
    /// `active_job_count` stuck at max concurrency.
    pub async fn reconcile_slots(&self) -> u32 {
        let mut recovered = 0u32;

        // Clear busy flags on workers that are still in the map but not checked out
        // (warm/invoke crash left busy=true while the process is idle).
        {
            let checkout_ids: HashSet<String> = {
                let checkouts = self.checkouts.lock().await;
                checkouts.keys().cloned().collect()
            };
            let mut workers = self.workers.lock().await;
            let mut dead = Vec::new();
            for (id, worker) in workers.iter_mut() {
                if worker.busy && !checkout_ids.contains(id) {
                    warn!(slot = %id, "clearing orphan busy flag (worker idle in map)");
                    worker.busy = false;
                    recovered += 1;
                }
                // An exited worker returned to the map (failed warm/invoke) stays
                // unhealthy forever otherwise; drop it so the missing-slot pass respawns.
                // Live unhealthy workers (incompatible build) are left alone.
                if !worker.healthy
                    && !checkout_ids.contains(id)
                    && matches!(worker.child.try_wait(), Ok(Some(_)))
                {
                    dead.push(id.clone());
                }
            }
            for id in dead {
                warn!(slot = %id, "removing exited unhealthy worker");
                workers.remove(&id);
            }
        }

        // Stale checkouts: cancel the job, kill the orphaned PID, respawn into the map.
        let stale: Vec<(String, SlotCheckout)> = {
            let checkouts = self.checkouts.lock().await;
            checkouts
                .iter()
                .filter(|(_, c)| c.since.elapsed() >= STUCK_CHECKOUT)
                .map(|(id, c)| {
                    (
                        id.clone(),
                        SlotCheckout {
                            job_id: c.job_id.clone(),
                            since: c.since,
                            pid: c.pid,
                            reserved_sys_ram_gb: c.reserved_sys_ram_gb,
                            cpu_spill: c.cpu_spill,
                            loaded_models: c.loaded_models.clone(),
                        },
                    )
                })
                .collect()
        };

        for (slot_id, checkout) in stale {
            warn!(
                slot = %slot_id,
                job_id = %checkout.job_id,
                age_s = checkout.since.elapsed().as_secs(),
                "reclaiming stuck checked-out slot"
            );
            let _ = self.cancel_invoke(&checkout.job_id).await;
            if let Some(pid) = checkout.pid {
                force_kill_pid(pid);
            }
            self.clear_checkout(&slot_id).await;
            self.clear_job_cancel(&checkout.job_id).await;

            let mut workers = self.workers.lock().await;
            if workers
                .get(&slot_id)
                .map(|w| w.healthy && !w.busy)
                .unwrap_or(false)
            {
                continue;
            }
            workers.remove(&slot_id);
            drop(workers);

            if let Some(spec) = self.plan.slots.iter().find(|s| s.id == slot_id) {
                match self.spawn_plan_worker(spec).await {
                    Ok(mut w) => {
                        w.busy = false;
                        self.workers.lock().await.insert(slot_id.clone(), w);
                        recovered += 1;
                        info!(slot = %slot_id, "respawned worker after stuck checkout");
                    }
                    Err(err) => {
                        warn!(slot = %slot_id, error = %err, "failed to respawn after stuck checkout")
                    }
                }
            }
        }

        // Plan slots that exist in neither map nor checkouts (lost after panic).
        // Snapshot each map alone — never hold both (ABBA with phase 1 above).
        let missing: Vec<ComputeSlot> = {
            let worker_ids: HashSet<String> = {
                let workers = self.workers.lock().await;
                workers.keys().cloned().collect()
            };
            let checkout_ids: HashSet<String> = {
                let checkouts = self.checkouts.lock().await;
                checkouts.keys().cloned().collect()
            };
            self.plan
                .slots
                .iter()
                .filter(|s| !worker_ids.contains(&s.id) && !checkout_ids.contains(&s.id))
                .cloned()
                .collect()
        };
        for spec in missing {
            warn!(slot = %spec.id, "slot worker missing; respawning");
            match self.spawn_plan_worker(&spec).await {
                Ok(mut w) => {
                    w.busy = false;
                    self.workers.lock().await.insert(spec.id.clone(), w);
                    recovered += 1;
                }
                Err(err) => warn!(slot = %spec.id, error = %err, "failed to respawn missing slot"),
            }
        }

        if recovered > 0 {
            self.changed.notify_waiters();
        }
        recovered
    }

    pub async fn slot_statuses(&self) -> Vec<SlotStatus> {
        let occupied = self.occupancy.lock().await.latched_ids();
        // Snapshot separately so we never ABBA with reconcile_slots phase 1
        // (checkouts → workers) while this path historically took workers → checkouts.
        let worker_views: HashMap<String, (bool, bool, Vec<String>, Option<u32>)> = {
            let workers = self.workers.lock().await;
            workers
                .iter()
                .map(|(id, w)| {
                    (
                        id.clone(),
                        (w.busy, w.healthy, w.loaded_models.clone(), w.child.id()),
                    )
                })
                .collect()
        };
        let (checkout_meta, spill_active): (HashMap<String, (Vec<String>, String, Option<u32>)>, bool) = {
            let checkouts = self.checkouts.lock().await;
            let spill_active = checkouts
                .iter()
                .any(|(id, c)| !self.slot_is_cpu(id) && c.cpu_spill);
            let meta = checkouts
                .iter()
                .map(|(id, c)| {
                    (
                        id.clone(),
                        (c.loaded_models.clone(), c.job_id.clone(), c.pid),
                    )
                })
                .collect();
            (meta, spill_active)
        };
        let job_progress = self
            .job_progress
            .lock()
            .ok()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        // Collect worker PIDs first so Linux DRM fdinfo can target them (cheap).
        let interest_pids: Vec<u32> = {
            let mut pids = Vec::new();
            for spec in &self.plan.slots {
                if self.unusable_slots.contains(&spec.id) {
                    continue;
                }
                if let Some((_, _, _, pid)) = worker_views.get(&spec.id) {
                    if let Some(p) = pid {
                        pids.push(*p);
                    }
                } else if let Some((_, _, pid)) = checkout_meta.get(&spec.id) {
                    if let Some(p) = pid {
                        pids.push(*p);
                    }
                }
            }
            pids
        };
        // Vendor CLIs (NVIDIA/AMD) + OS fallbacks (Windows PDH, Linux DRM).
        let vram_by_gpu_pid = crate::specs::live_process_vram_mb_by_gpu_pid(&interest_pids);
        let util_by_gpu_pid = crate::specs::live_process_util_pct_by_gpu_pid(&interest_pids);
        let live_cuda = crate::specs::live_cuda_free_vram_by_index();
        self.plan
            .slots
            .iter()
            .map(|spec| {
                // Missing from the map = temporarily checked out for an in-flight invoke.
                let (busy, healthy, loaded, job_id, pid) = if self.unusable_slots.contains(&spec.id)
                {
                    (false, false, Vec::new(), None, None)
                } else if let Some((busy, healthy, loaded, pid)) = worker_views.get(&spec.id) {
                    (*busy, *healthy, loaded.clone(), None, *pid)
                } else if let Some((loaded, job_id, pid)) = checkout_meta.get(&spec.id) {
                    (true, true, loaded.clone(), Some(job_id.clone()), *pid)
                } else {
                    (true, true, Vec::new(), None, None)
                };
                // GPU spill is running on the CPU cores; advertise them as taken.
                let busy = busy || (spill_active && spec.kind == "cpu");
                let (progress_phase, progress_pct) = job_id
                    .and_then(|id| job_progress.get(&id).cloned())
                    .map(|(phase, pct)| (Some(phase), Some(pct)))
                    .unwrap_or((None, None));
                let rss_mb = pid.and_then(process_rss_mb);
                let gpu_indices = slot_vendor_gpu_indices(spec);
                let mut vram_used_mb =
                    pid.and_then(|p| process_vram_used_mb(p, &gpu_indices, &vram_by_gpu_pid));
                // Unified / shared memory (Metal, iGPU): process RSS is the best "ours" sample.
                if vram_used_mb.is_none() && slot_uses_rss_as_accelerator_mem(spec) {
                    vram_used_mb = rss_mb.filter(|mb| *mb > 0);
                }
                // Omit util when unknown. Never invent `0` for idle GPUs — the dashboard
                // treats an explicit 0 as "Scalattice used none" and paints other load wrong.
                let util_pct = if matches!(spec.card.strategy, PoolStrategy::CpuOnly)
                    || spec.kind.eq_ignore_ascii_case("cpu")
                {
                    pid.and_then(process_cpu_util_pct)
                } else {
                    pid.and_then(|p| process_accel_util_pct(p, &gpu_indices, &util_by_gpu_pid))
                };
                let vram_free_gb = slot_live_free_gb(spec, &live_cuda);
                SlotStatus {
                    id: spec.id.clone(),
                    kind: spec.kind.clone(),
                    strategy: spec.card.strategy.as_str().to_string(),
                    display_name: spec.card.display_name.clone(),
                    vram_gb: spec.card.total_vram_gb,
                    busy,
                    healthy,
                    loaded_models: loaded,
                    device_ids: spec.card.devices.iter().map(|d| d.id.clone()).collect(),
                    tp_group: spec.tp_group.clone(),
                    occupied_external: occupied.contains(&spec.id),
                    progress_phase,
                    progress_pct,
                    pid,
                    rss_mb,
                    vram_used_mb,
                    util_pct,
                    vram_free_gb,
                }
            })
            .collect()
    }

    pub async fn idle_slot_ids(&self) -> Vec<String> {
        let workers = self.workers.lock().await;
        self.plan
            .slots
            .iter()
            .filter(|s| {
                workers
                    .get(&s.id)
                    .map(|w| w.healthy && !w.busy)
                    .unwrap_or(false)
            })
            .map(|s| s.id.clone())
            .collect()
    }

    fn slot_is_cpu(&self, id: &str) -> bool {
        self.plan
            .slots
            .iter()
            .any(|s| s.id == id && s.kind == "cpu")
    }

    pub async fn occupied_slot_ids(&self) -> HashSet<String> {
        self.occupancy.lock().await.latched_ids()
    }

    /// Machine-wide driver fault. A failed Vulkan or Metal slot stays unusable
    /// on its own; it does not mean the NVIDIA driver cannot run jobs.
    pub fn accelerator_incompatible(&self) -> bool {
        nvidia_slots_unusable(&self.plan.slots, &self.unusable_slots)
    }

    /// A graphics slot that started. One stderr warning does not make this false
    /// while that slot is still taking jobs.
    pub fn usable_accelerator_slot(&self) -> bool {
        self.plan
            .slots
            .iter()
            .any(|slot| slot.kind != "cpu" && !self.unusable_slots.contains(&slot.id))
    }

    /// Idle slots the router may fill. CPU is hidden while a healthy graphics
    /// worker exists, including when that worker is busy. A graphics slot that
    /// never started (driver too old) is not healthy, so the processor slot
    /// stays available.
    pub async fn routing_idle_slot_ids(&self) -> Vec<String> {
        let occupied = self.occupied_slot_ids().await;
        let idle = self.idle_slot_ids().await;
        let healthy_accel = {
            let workers = self.workers.lock().await;
            self.plan.slots.iter().any(|slot| {
                slot.kind != "cpu" && workers.get(&slot.id).is_some_and(|worker| worker.healthy)
            })
        };
        idle.into_iter()
            .filter(|id| {
                if occupied.contains(id) {
                    return false;
                }
                if healthy_accel && self.slot_is_cpu(id) {
                    return false;
                }
                true
            })
            .collect()
    }

    pub async fn routing_idle_slot_count(&self) -> u32 {
        self.routing_idle_slot_ids().await.len() as u32
    }

    /// Idle slots that already hold our warm weights (safe to reclaim on cold load).
    async fn reclaimable_warm_slot_ids(&self, idle: &[String]) -> HashSet<String> {
        let workers = self.workers.lock().await;
        idle.iter()
            .filter(|id| {
                workers
                    .get(*id)
                    .is_some_and(|w| w.healthy && !w.busy && !w.loaded_models.is_empty())
            })
            .cloned()
            .collect()
    }

    /// System RAM (GB) that eviction of each reclaimable warm resident will free.
    async fn reclaimable_warm_sys_ram_gb(
        &self,
        reclaimable: &HashSet<String>,
    ) -> HashMap<String, u32> {
        let workers = self.workers.lock().await;
        let mut out = HashMap::new();
        for id in reclaimable {
            let Some(worker) = workers.get(id) else {
                continue;
            };
            let mut credit = 0u32;
            for model in &worker.loaded_models {
                let mb = warm_model_weight_mb(model);
                if mb == 0 || mb >= u64::MAX / 4 {
                    continue;
                }
                credit = credit.saturating_add(((mb + 1023) / 1024) as u32);
            }
            if credit > 0 {
                out.insert(id.clone(), credit);
            }
        }
        out
    }

    /// Every placeable GPU is taken by leftover / foreign VRAM — not our job.
    pub async fn gpus_occupied(&self) -> bool {
        if self.occupied_slot_ids().await.is_empty() {
            return false;
        }
        self.routing_idle_slot_count().await == 0
    }

    pub async fn note_our_vram_activity(&self) {
        self.occupancy.lock().await.note_our_vram(Instant::now());
    }

    pub async fn refresh_gpu_occupancy(
        &self,
        catalog: &[CatalogModel],
        advertised: &[String],
        ram_gb: u32,
        cpu_ram_headroom_gb: u32,
        live_cuda: HashMap<u32, f64>,
    ) {
        let views: Vec<SlotOccupancyView> = {
            let workers = self.workers.lock().await;
            self.plan
                .slots
                .iter()
                .map(|slot| {
                    let worker = workers.get(&slot.id);
                    SlotOccupancyView {
                        slot_id: slot.id.clone(),
                        kind: slot.kind.clone(),
                        strategy: slot.card.strategy,
                        worker_busy: worker.map(|w| w.busy).unwrap_or(true),
                        loaded_models: worker.map(|w| w.loaded_models.clone()).unwrap_or_default(),
                        live_free_gb: slot_live_free_gb(slot, &live_cuda),
                        min_need_gb: smallest_advertised_need_gb(
                            &slot.card,
                            catalog,
                            advertised,
                            ram_gb,
                            cpu_ram_headroom_gb,
                        ),
                    }
                })
                .collect()
        };
        let mut occ = self.occupancy.lock().await;
        let before = occ.latched_ids();
        let after = occ.update(Instant::now(), &views);
        drop(occ);
        for id in after.difference(&before) {
            info!(slot = %id, "GPU occupied by other software; skipping until enough VRAM is free");
        }
        for id in before.difference(&after) {
            info!(slot = %id, "GPU occupancy cleared; slot is placeable again");
        }
    }

    pub async fn max_concurrent_jobs(&self) -> u32 {
        // One in-flight job per healthy accelerator slot. Dual GPUs can run two
        // jobs at once; system-RAM offload is budgeted per checkout so siblings
        // do not both claim the same free RAM. The CPU slot is not an extra
        // lane when accelerators exist (second full weight copy OOMs the box).
        let workers = self.workers.lock().await;
        let accel = self
            .plan
            .slots
            .iter()
            .filter(|s| s.kind != "cpu")
            .filter(|s| !self.unusable_slots.contains(&s.id))
            .filter(|s| workers.get(&s.id).map(|w| w.healthy).unwrap_or(true))
            .count();
        accel.max(1) as u32
    }

    pub async fn loaded_models_union(&self) -> Vec<String> {
        let mut set = std::collections::BTreeSet::new();
        {
            let workers = self.workers.lock().await;
            for w in workers.values() {
                for m in &w.loaded_models {
                    set.insert(m.clone());
                }
            }
        }
        {
            let checkouts = self.checkouts.lock().await;
            for c in checkouts.values() {
                for m in &c.loaded_models {
                    set.insert(m.clone());
                }
            }
        }
        set.into_iter().collect()
    }

    pub async fn evict_all(&self) {
        // Never hold `workers` across RPC: Evict can take up to 120s per slot, and
        // a 3-slot laptop wedged fleet probes for ~6 minutes before place (no
        // "placing job" log — any_slot_has_runtime starved on this mutex).
        let slot_ids: Vec<String> = {
            let workers = self.workers.lock().await;
            workers.keys().cloned().collect()
        };
        for slot_id in slot_ids {
            let mut worker = {
                let mut workers = self.workers.lock().await;
                match workers.remove(&slot_id) {
                    Some(w) => w,
                    None => continue,
                }
            };
            let req_id = next_req_id();
            if let Err(err) = worker_rpc(&mut worker, WorkerRequest::Evict { id: req_id }).await {
                warn!(slot = %slot_id, error = %err, "evict failed");
            }
            worker.loaded_models.clear();
            worker.busy = false;
            self.return_worker(slot_id, worker).await;
        }
        self.note_our_vram_activity().await;
    }

    /// Execute a server warm plan: preload `runtime_model` only on `slot_ids`.
    /// Evicts residents on every other idle slot. Empty runtime and/or empty
    /// `slot_ids` means stay cold (clear unauthorized idle residents only).
    pub async fn preload_slots(&self, runtime_model: &str, slot_ids: &[String]) -> Result<bool> {
        let runtime = runtime_model.trim().to_string();
        let wanted: HashSet<String> = slot_ids
            .iter()
            .map(|id| id.trim().to_string())
            .filter(|id| !id.is_empty())
            .collect();
        let occupied = self.occupied_slot_ids().await;

        // Clear residents the server did not authorize for this plan.
        // Sticky KV leases no longer protect slots from idle eviction.
        let evict_ids: Vec<String> = {
            let workers = self.workers.lock().await;
            self.plan
                .slots
                .iter()
                .filter(|s| !wanted.contains(&s.id))
                .filter(|s| !occupied.contains(&s.id))
                .filter(|s| {
                    workers
                        .get(&s.id)
                        .map(|w| !w.busy && w.healthy && !w.loaded_models.is_empty())
                        .unwrap_or(false)
                })
                .map(|s| s.id.clone())
                .collect()
        };
        for slot_id in evict_ids {
            let mut worker = {
                let mut workers = self.workers.lock().await;
                match workers.remove(&slot_id) {
                    Some(w) if !w.busy && w.healthy && !w.loaded_models.is_empty() => w,
                    Some(w) => {
                        workers.insert(slot_id, w);
                        continue;
                    }
                    None => continue,
                }
            };
            let pid = worker.child.id();
            self.mark_checkout(
                &slot_id,
                &format!("warm-evict:{slot_id}"),
                pid,
                worker.loaded_models.clone(),
            )
            .await;
            let req_id = next_req_id();
            match worker_rpc(&mut worker, WorkerRequest::Evict { id: req_id }).await {
                Ok(WorkerResponse::Ok { .. }) => {
                    worker.loaded_models.clear();
                    info!(
                        slot = %slot_id,
                        model = %runtime,
                        "evicted resident outside server warm plan"
                    );
                }
                Ok(WorkerResponse::Error { error, .. }) => {
                    warn!(slot = %slot_id, error = %error, "evict outside warm plan failed");
                }
                Ok(_) => {}
                Err(err) => {
                    warn!(slot = %slot_id, error = %err, "evict outside warm plan rpc failed")
                }
            }
            self.return_worker(slot_id, worker).await;
        }

        // Empty runtime = stay cold (evict-only). Empty wanted with a named
        // runtime also means no preload targets this pass.
        if runtime.is_empty() || wanted.is_empty() {
            return Ok(false);
        }

        let idle = self.idle_slot_ids().await;
        let fabric_busy = crate::llm::peer_session_active();
        let targets: Vec<String> = idle
            .into_iter()
            .filter(|id| wanted.contains(id) && !occupied.contains(id))
            .filter(|_| !fabric_busy)
            .collect();
        if targets.is_empty() {
            return Ok(false);
        }

        // Warm idle targets concurrently. Each task still takes mmap_gate when
        // RAM is tight, so low-memory boxes stay serialized at the mmap boundary.
        let warmed = futures_util::future::join_all(targets.into_iter().map(|slot_id| {
            let runtime = runtime.clone();
            let this = self;
            async move {
                let incoming_gb = warm_model_weight_mb(&runtime) as f64 / 1024.0;
                let _mmap = this.lock_mmap_if_needed(incoming_gb).await;

                {
                    let mut workers = this.workers.lock().await;
                    let Some(worker) = workers.get_mut(&slot_id) else {
                        return false;
                    };
                    if worker.busy || !worker.healthy {
                        return false;
                    }
                    // Already resident: keep it. Do not chase a different preference.
                    if !worker.loaded_models.is_empty() {
                        return true;
                    }
                    worker.busy = true;
                }

                let mut worker = {
                    let mut workers = this.workers.lock().await;
                    match workers.remove(&slot_id) {
                        Some(w) => w,
                        None => return false,
                    }
                };
                let pid = worker.child.id();
                this.mark_checkout(
                    &slot_id,
                    &format!("warm:{slot_id}"),
                    pid,
                    worker.loaded_models.clone(),
                )
                .await;
                let req_id = next_req_id();
                let outcome = worker_rpc(
                    &mut worker,
                    WorkerRequest::Warm {
                        id: req_id,
                        runtime_model: runtime.clone(),
                    },
                )
                .await;
                let mut warmed_slot = false;
                match &outcome {
                    Ok(WorkerResponse::Ok { .. }) => {
                        if !worker.loaded_models.iter().any(|m| m == &runtime) {
                            worker.loaded_models.push(runtime.clone());
                        }
                        warmed_slot = true;
                        crate::models::clear_preload_backoff(&runtime);
                        info!(slot = %slot_id, model = %runtime, "preloaded model on slot");
                    }
                    Ok(WorkerResponse::Error { error, .. }) => {
                        warn!(slot = %slot_id, model = %runtime, error = %error, "preload failed");
                        // Fail-fast backoff so 12s warm heartbeats cannot loop forever on
                        // insufficient_vram (fleet: DESKTOP-SJVL4OL).
                        let _ = crate::models::handle_weight_load_failure(
                            &runtime,
                            &anyhow::anyhow!("{error}"),
                        );
                    }
                    Ok(_) => {}
                    Err(err) => {
                        warn!(slot = %slot_id, error = %err, "preload rpc failed");
                        let _ = crate::models::handle_weight_load_failure(&runtime, err);
                    }
                }
                this.return_worker(slot_id, worker).await;
                warmed_slot
            }
        }))
        .await;
        Ok(warmed.into_iter().any(|w| w))
    }

    pub async fn invoke(
        &self,
        job_id: &str,
        model_id: &str,
        runtime_model: &str,
        messages: &[ChatMessage],
        max_tokens: u32,
        model: &CatalogModel,
        ram_gb: u32,
        cpu_ram_headroom_gb: u32,
        on_delta: Option<Box<dyn FnMut(String) + Send>>,
        preferred_slot_id: Option<&str>,
        n_ctx_override: u32,
        selection: &crate::protocol::ControlSelection,
        lattice_rpc_peers: &[String],
    ) -> Result<(String, u32, u32, InvokeTimings, String)> {
        let cancel = self.register_job_cancel(job_id).await;
        // Heal orphan busy/checkouts before placement. Race cancel against the
        // whole prep path (including reconcile) so a wedged lock cannot keep the
        // concurrency permit forever after invoke_cancel.
        let prep = async {
            let _ = self.reconcile_slots().await;
            let incoming_gb = warm_model_weight_mb(runtime_model) as f64 / 1024.0;
            let already_warm = self.any_slot_has_runtime(runtime_model, model_id).await;
            (incoming_gb, already_warm)
        };
        let (incoming_gb, already_warm) = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                self.clear_job_cancel(job_id).await;
                bail!("request_canceled");
            }
            _ = tokio::time::sleep(Duration::from_secs(8)) => {
                self.clear_job_cancel(job_id).await;
                let idle = self.routing_idle_slot_count().await;
                return Err(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::AgentBusy,
                    if idle > 0 {
                        format!(
                            "timed out preparing placement (workers lock wedged; {idle} idle slot(s) visible)"
                        )
                    } else {
                        "timed out preparing placement (compute slots busy)".to_string()
                    },
                ));
            }
            ready = prep => ready,
        };
        // Warm weights are already faulted in — do not block on a cold-mmap budget
        // (laptop ornith logged "waiting for mmap gate" on every warm invoke).
        let _mmap = if already_warm || self.ram_has_room_for_mmap(incoming_gb) {
            None
        } else {
            info!(
                job_id,
                need_gb = format!("{incoming_gb:.1}"),
                "waiting for mmap gate (system RAM tight)"
            );
            tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    self.clear_job_cancel(job_id).await;
                    bail!("request_canceled");
                }
                _ = tokio::time::sleep(Duration::from_secs(45)) => {
                    self.clear_job_cancel(job_id).await;
                    return Err(crate::invoke_code::coded(
                        crate::invoke_code::InvokeErrorCode::AgentBusy,
                        "timed out waiting for system RAM / mmap gate".to_string(),
                    ));
                }
                guard = self.mmap_gate.lock() => Some(guard),
            }
        };
        info!(job_id, model = %model_id, "placing job on compute slots");
        let sent_token = Arc::new(AtomicBool::new(false));
        let mut on_delta: Option<Box<dyn FnMut(String) + Send>> = match on_delta {
            None => None,
            Some(mut inner) => {
                let flag = Arc::clone(&sent_token);
                Some(Box::new(move |s: String| {
                    if !s.starts_with('\u{1e}') {
                        flag.store(true, Ordering::Relaxed);
                    }
                    inner(s);
                }))
            }
        };

        let mut skip: HashSet<String> = HashSet::new();
        let mut last_crash: Option<anyhow::Error> = None;
        // Prefer server-pinned slot only.
        let required_slot = preferred_slot_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(|id| id.to_string());
        if let Some(ref want) = required_slot {
            if !self.plan.slots.iter().any(|s| s.id == *want) {
                self.clear_job_cancel(job_id).await;
                return Err(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                    format!("preferred slot {want} is not on this machine"),
                ));
            }
        }
        // Server-pinned slot: one attempt, no GPU↔CPU remapping / crash failover.
        let accel_slots = if required_slot.is_some() {
            1
        } else {
            self.plan
                .slots
                .iter()
                .filter(|s| s.kind != "cpu")
                .count()
                .max(1)
                .min(4)
        };

        for attempt in 0..accel_slots {
            let blocked = self.blocked_slot_ids(model_id).await;
            let placement = {
                let occupied = self.occupied_slot_ids().await;

                // Router chose the slot — claim that pin, or its TP group when the
                // model needs the pooled VRAM. Refuse if any claimed sibling is busy.
                if let Some(ref want) = required_slot {
                    let need_vision = crate::protocol::messages_have_images(messages);
                    let Some(mut placement) = placement_for_required_slot(
                        &self.plan,
                        want,
                        &self.devices,
                        model,
                        need_vision,
                        n_ctx_override,
                    ) else {
                        self.clear_job_cancel(job_id).await;
                        return Err(crate::invoke_code::coded(
                            crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                            format!("preferred slot {want} is not on this machine"),
                        ));
                    };
                    debug!(
                        slot = %want,
                        n_ctx = n_ctx_override,
                        pod = placement.use_tp_worker,
                        need_gb = format!(
                            "{:.2}",
                            crate::models::gpu_full_host_need_gb_at(model, need_vision, n_ctx_override)
                        ),
                        "required slot placement"
                    );
                    // Pod needs every sibling. With one busy, the router meant the
                    // pin alone (layer spill to RAM); the capacity gate below
                    // still refuses if the pin cannot offload either.
                    if placement.use_tp_worker {
                        let mut sibling_busy = false;
                        for sid in placement.slot_ids.iter().filter(|s| *s != want) {
                            if self.claim_pin_slot_error(sid, &blocked, &occupied).await.is_some() {
                                sibling_busy = true;
                                break;
                            }
                        }
                        if sibling_busy {
                            if let Some(slot) = self.plan.slots.iter().find(|s| &s.id == want) {
                                info!(slot = %want, "pod sibling busy; using pin alone");
                                placement = Placement {
                                    slot_ids: vec![slot.id.clone()],
                                    card: slot.card.clone(),
                                    cuda_visible: slot.cuda_visible.clone(),
                                    use_tp_worker: false,
                                };
                            }
                        }
                    }
                    // Nameplate / live-free gate before claim. Router packing should
                    // avoid undersized pins (igpu for VL); without this we claim,
                    // emit progress, then die mid-load and stream cannot failover.
                    if let Some(err) = Self::preferred_pin_capacity_error(
                        &self.plan,
                        &placement,
                        model,
                        need_vision,
                        n_ctx_override,
                        &self.workers,
                    )
                    .await
                    {
                        self.clear_job_cancel(job_id).await;
                        return Err(err);
                    }
                    for sid in &placement.slot_ids {
                        if let Some(err) = self.claim_pin_slot_error(sid, &blocked, &occupied).await
                        {
                            self.clear_job_cancel(job_id).await;
                            return Err(err);
                        }
                    }
                    {
                        let mut workers = self.workers.lock().await;
                        for sid in &placement.slot_ids {
                            if let Some(worker) = workers.get_mut(sid) {
                                worker.busy = true;
                            }
                        }
                    }
                    info!(
                        slot = %want,
                        slots = ?placement.slot_ids,
                        "claimed server-required compute slot"
                    );
                    placement
                } else {
                    let inflight_gpu = match self.checkouts.try_lock() {
                        Ok(guard) => guard
                            .keys()
                            .filter(|id| {
                                self.plan.slots.iter().any(|slot| {
                                    slot.id == **id
                                        && slot.kind != "cpu"
                                        && !self.unusable_slots.contains(&slot.id)
                                })
                            })
                            .cloned()
                            .collect::<HashSet<_>>(),
                        // Another task holds the checkout map. Assume a GPU job is in flight
                        // rather than loading a second copy onto the processor.
                        Err(_) => self
                            .plan
                            .slots
                            .iter()
                            .filter(|slot| {
                                slot.kind != "cpu" && !self.unusable_slots.contains(&slot.id)
                            })
                            .map(|slot| slot.id.clone())
                            .collect::<HashSet<_>>(),
                    };
                    let workers = self.workers.lock().await;
                    let live_cuda = crate::specs::live_cuda_free_vram_by_index();
                    let gpu_usable = |s: &ComputeSlot| {
                        s.kind != "cpu"
                            && !self.unusable_slots.contains(&s.id)
                            && workers.get(&s.id).is_some_and(|w| w.healthy)
                    };
                    let idle_gpu_can_place = self.plan.slots.iter().any(|s| {
                        gpu_usable(s)
                            && !skip.contains(&s.id)
                            && !occupied.contains(&s.id)
                            && workers.get(&s.id).is_some_and(|w| {
                                !w.busy
                                    && accelerator_live_can_place(
                                        s,
                                        &live_cuda,
                                        model,
                                        !w.loaded_models.is_empty(),
                                    )
                            })
                            && crate::models::can_host_model(
                                model,
                                &s.card,
                                ram_gb,
                                cpu_ram_headroom_gb,
                            )
                    });
                    let idle_gpu_nameplate_hosts = self.plan.slots.iter().any(|s| {
                        gpu_usable(s)
                            && !skip.contains(&s.id)
                            && !occupied.contains(&s.id)
                            && workers.get(&s.id).is_some_and(|w| !w.busy)
                            && crate::models::can_host_model(
                                model,
                                &s.card,
                                ram_gb,
                                cpu_ram_headroom_gb,
                            )
                    });
                    // Only our own in-flight GPU job blocks the processor. VRAM held
                    // by other software is not a job we can wait out, and a card the
                    // driver cannot run is not a card that could host this model.
                    let busy_gpu_could_host = self.plan.slots.iter().any(|s| {
                        inflight_gpu.contains(&s.id)
                            && crate::models::can_host_model(
                                model,
                                &s.card,
                                ram_gb,
                                cpu_ram_headroom_gb,
                            )
                    }) || self.plan.slots.iter().any(|s| {
                        gpu_usable(s)
                            && workers.get(&s.id).is_some_and(|w| w.busy)
                            && crate::models::can_host_model(
                                model,
                                &s.card,
                                ram_gb,
                                cpu_ram_headroom_gb,
                            )
                    });
                    let has_accel = self.plan.slots.iter().any(|s| s.kind != "cpu");
                    let cpu_cores = crate::specs::cpu_logical_cores();
                    let cpu_ram_ok = !has_accel
                        || crate::models::cpu_slot_may_serve(
                            model,
                            ram_gb,
                            cpu_ram_headroom_gb,
                            cpu_cores,
                        );
                    let need_vision = crate::protocol::messages_have_images(messages);
                    let idle: Vec<String> = self
                        .plan
                        .slots
                        .iter()
                        .filter(|s| !skip.contains(&s.id))
                        .filter(|s| !blocked.contains(&s.id))
                        .filter(|s| !occupied.contains(&s.id))
                        .filter(|s| {
                            // Legacy auto path: CPU only when no accelerator can host.
                            s.kind != "cpu"
                                || (!idle_gpu_can_place
                                    && !idle_gpu_nameplate_hosts
                                    && !busy_gpu_could_host
                                    && cpu_ram_ok)
                        })
                        .filter(|s| {
                            workers
                                .get(&s.id)
                                .map(|w| w.healthy && !w.busy)
                                .unwrap_or(false)
                        })
                        .map(|s| s.id.clone())
                        .collect();
                    let resident: Vec<String> = idle
                        .iter()
                        .filter(|id| {
                            workers.get(*id).is_some_and(|worker| {
                                worker.loaded_models.iter().any(|loaded| {
                                    loaded.eq_ignore_ascii_case(runtime_model)
                                        || loaded.eq_ignore_ascii_case(model_id)
                                })
                            })
                        })
                        .cloned()
                        .collect();
                    drop(workers);
                    let reclaimable = self.reclaimable_warm_slot_ids(&idle).await;
                    let sys_avail = self.available_sys_ram_gb().await;
                    let reclaim_ram = self.reclaimable_warm_sys_ram_gb(&reclaimable).await;
                    let mut workers = self.workers.lock().await;
                    let placement = match pick_resident_placement(
                        &self.plan,
                        &idle,
                        &resident,
                        model,
                        ram_gb,
                        cpu_ram_headroom_gb,
                        need_vision,
                        n_ctx_override,
                    )
                    .or_else(|| {
                        pick_placement_with_cpu(
                            &self.plan,
                            &idle,
                            model,
                            ram_gb,
                            cpu_ram_headroom_gb,
                            &self.devices,
                            need_vision,
                            crate::specs::cpu_logical_cores(),
                            sys_avail,
                            &reclaimable,
                            &reclaim_ram,
                            false,
                            n_ctx_override,
                        )
                    }) {
                        Some(p) => p,
                        None => {
                            self.clear_job_cancel(job_id).await;
                            if let Some(err) = last_crash {
                                return Err(err);
                            }
                            let detail = placement_miss_detail(
                                &self.plan,
                                &idle,
                                model,
                                need_vision,
                                &reclaimable,
                                sys_avail,
                                &reclaim_ram,
                                ram_gb,
                                cpu_ram_headroom_gb,
                                n_ctx_override,
                            );
                            return Err(detail.into());
                        }
                    };

                    for sid in &placement.slot_ids {
                        if workers.get_mut(sid).is_none() {
                            for claimed in &placement.slot_ids {
                                if claimed == sid {
                                    break;
                                }
                                if let Some(w) = workers.get_mut(claimed) {
                                    w.busy = false;
                                }
                            }
                            drop(workers);
                            self.clear_job_cancel(job_id).await;
                            return Err(self.err_missing_slot_worker(sid).await);
                        }
                        let worker = workers
                            .get_mut(sid)
                            .expect("worker present after miss check");
                        if worker.busy || !worker.healthy {
                            for claimed in &placement.slot_ids {
                                if claimed == sid {
                                    break;
                                }
                                if let Some(w) = workers.get_mut(claimed) {
                                    w.busy = false;
                                }
                            }
                            self.clear_job_cancel(job_id).await;
                            return Err(crate::invoke_code::coded(
                                crate::invoke_code::InvokeErrorCode::AgentBusy,
                                format!("slot {sid} not available"),
                            ));
                        }
                        worker.busy = true;
                    }
                    placement
                }
            };
            self.changed.notify_waiters();

            let result = if placement.use_tp_worker {
                self.invoke_tp(
                    &placement,
                    job_id,
                    model_id,
                    runtime_model,
                    messages,
                    max_tokens,
                    model,
                    on_delta.as_mut(),
                    &cancel,
                    n_ctx_override,
                    selection,
                    lattice_rpc_peers,
                )
                .await
            } else {
                self.invoke_single(
                    &placement,
                    job_id,
                    model_id,
                    runtime_model,
                    messages,
                    max_tokens,
                    model,
                    on_delta.as_mut(),
                    &cancel,
                    n_ctx_override,
                    selection,
                    lattice_rpc_peers,
                )
                .await
            };

            match result {
                Ok(ok) => {
                    self.clear_job_cancel(job_id).await;
                    return Ok(ok);
                }
                Err(err)
                    if required_slot.is_none()
                        && worker_crash_retryable(&err)
                        && !sent_token.load(Ordering::Relaxed)
                        && attempt + 1 < accel_slots =>
                {
                    for sid in &placement.slot_ids {
                        skip.insert(sid.clone());
                    }
                    warn!(
                        attempt = attempt + 1,
                        slots = ?placement.slot_ids,
                        error = %err,
                        "slot worker crashed; retrying invoke on another slot"
                    );
                    last_crash = Some(err);
                }
                Err(err) => {
                    self.clear_job_cancel(job_id).await;
                    let slot = placement.slot_ids.first().cloned().unwrap_or_default();
                    if !slot.is_empty() {
                        let code = crate::invoke_code::wire_code(&err);
                        self.note_slot_failure(model_id, &slot, code, &format!("{err:#}"))
                            .await;
                        return Err(err.context(format!("slot_id={slot}")));
                    }
                    return Err(err);
                }
            }
        }

        self.clear_job_cancel(job_id).await;
        Err(last_crash.unwrap_or_else(|| anyhow!("agent_busy: no remaining compute slot")))
    }

    /// Same slot rules as chat: a server pin is the only slot, a busy or
    /// server-blocked slot is refused, and an unpinned job may use another
    /// idle allowed slot. Does not move a pinned job.
    async fn reserve_catalog_slot(
        &self,
        job_id: &str,
        model: &CatalogModel,
        ram_gb: u32,
        cpu_ram_headroom_gb: u32,
        preferred_slot_id: Option<&str>,
        kind: &str,
    ) -> Result<Placement> {
        let blocked = self.blocked_slot_ids(&model.model_id).await;
        let required_slot = preferred_slot_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(|id| id.to_string());
        let placement = {
            let occupied = self.occupied_slot_ids().await;
            if let Some(ref want) = required_slot {
                let Some(placement) =
                    placement_for_required_slot(&self.plan, want, &self.devices, model, false, 0)
                else {
                    self.clear_job_cancel(job_id).await;
                    return Err(crate::invoke_code::coded(
                        crate::invoke_code::InvokeErrorCode::NoIdleSlot,
                        format!("preferred slot {want} is not on this machine"),
                    ));
                };
                if let Some(err) = Self::preferred_pin_capacity_error(
                    &self.plan,
                    &placement,
                    model,
                    false,
                    0,
                    &self.workers,
                )
                .await
                {
                    self.clear_job_cancel(job_id).await;
                    return Err(err);
                }
                for sid in &placement.slot_ids {
                    if let Some(err) = self.claim_pin_slot_error(sid, &blocked, &occupied).await {
                        self.clear_job_cancel(job_id).await;
                        return Err(err);
                    }
                }
                {
                    let mut workers = self.workers.lock().await;
                    for sid in &placement.slot_ids {
                        if let Some(worker) = workers.get_mut(sid) {
                            worker.busy = true;
                        }
                    }
                }
                info!(slot = %want, kind, "claimed server-required slot");
                placement
            } else {
                let workers = self.workers.lock().await;
                let idle: Vec<String> = self
                    .plan
                    .slots
                    .iter()
                    .filter(|s| !blocked.contains(&s.id))
                    .filter(|s| !occupied.contains(&s.id))
                    .filter(|s| {
                        workers
                            .get(&s.id)
                            .map(|w| w.healthy && !w.busy)
                            .unwrap_or(false)
                    })
                    .map(|s| s.id.clone())
                    .collect();
                drop(workers);
                let sys_avail = self.available_sys_ram_gb().await;
                let reclaimable = self.reclaimable_warm_slot_ids(&idle).await;
                let reclaim_ram = self.reclaimable_warm_sys_ram_gb(&reclaimable).await;
                let mut workers = self.workers.lock().await;
                let placement = match pick_placement_with_cpu(
                    &self.plan,
                    &idle,
                    model,
                    ram_gb,
                    cpu_ram_headroom_gb,
                    &self.devices,
                    false,
                    crate::specs::cpu_logical_cores(),
                    sys_avail,
                    &reclaimable,
                    &reclaim_ram,
                    false,
                    0,
                ) {
                    Some(p) => p,
                    None => {
                        self.clear_job_cancel(job_id).await;
                        let detail = placement_miss_detail(
                            &self.plan,
                            &idle,
                            model,
                            false,
                            &reclaimable,
                            sys_avail,
                            &reclaim_ram,
                            ram_gb,
                            cpu_ram_headroom_gb,
                            0,
                        );
                        return Err(detail.into());
                    }
                };
                for sid in &placement.slot_ids {
                    if workers.get_mut(sid).is_none() {
                        drop(workers);
                        self.clear_job_cancel(job_id).await;
                        return Err(self.err_missing_slot_worker(sid).await);
                    }
                    let worker = workers
                        .get_mut(sid)
                        .expect("worker present after miss check");
                    if worker.busy || !worker.healthy {
                        self.clear_job_cancel(job_id).await;
                        return Err(crate::invoke_code::coded(
                            crate::invoke_code::InvokeErrorCode::AgentBusy,
                            format!("slot {sid} not available"),
                        ));
                    }
                    worker.busy = true;
                }
                placement
            }
        };
        self.changed.notify_waiters();
        Ok(placement)
    }

    /// Stop llama.cpp on these slots so an image or speech engine can use the
    /// GPUs. [`resume_slots`] starts the chat workers again.
    async fn suspend_slots(
        &self,
        placement: &Placement,
        job_id: &str,
        model_ids: &[&str],
    ) -> Result<Vec<(String, SlotWorker)>> {
        let mut checked_out = Vec::new();
        let mut missing: Option<String> = None;
        {
            let mut workers = self.workers.lock().await;
            for sid in &placement.slot_ids {
                match workers.remove(sid) {
                    Some(worker) => checked_out.push((sid.clone(), worker)),
                    None => {
                        for (id, worker) in checked_out.drain(..) {
                            workers.insert(id, worker);
                        }
                        missing = Some(sid.clone());
                        break;
                    }
                }
            }
        }
        if let Some(sid) = missing {
            return Err(self.err_missing_slot_worker(&sid).await);
        }
        for (sid, worker) in &mut checked_out {
            let mut loaded: Vec<String> = Vec::new();
            for id in model_ids {
                let id = id.trim();
                if !id.is_empty() && !loaded.iter().any(|m| m.eq_ignore_ascii_case(id)) {
                    loaded.push(id.to_string());
                }
            }
            if loaded.is_empty() {
                loaded = worker.loaded_models.clone();
            }
            let pid = worker.child.id();
            self.mark_checkout(sid, job_id, pid, loaded).await;
            let _ = worker.child.kill().await;
            let _ = worker.child.wait().await;
        }
        self.changed.notify_waiters();
        // Metal residency can linger after SIGKILL.
        let drain = if cfg!(target_os = "macos") {
            Duration::from_millis(1500)
        } else {
            Duration::from_millis(400)
        };
        tokio::time::sleep(drain).await;
        Ok(checked_out)
    }

    async fn resume_slots(&self, checked_out: Vec<(String, SlotWorker)>) {
        for (sid, worker) in checked_out {
            match self.spawn_plan_worker(&worker.spec).await {
                Ok(new_w) => self.return_worker(sid, new_w).await,
                Err(err) => {
                    warn!(slot = %sid, error = %err, "failed to respawn llama worker");
                    let mut worker = worker;
                    worker.healthy = false;
                    self.return_worker(sid, worker).await;
                }
            }
        }
    }

    async fn release_slot_busy(&self, slot_ids: &[String]) {
        let mut workers = self.workers.lock().await;
        for sid in slot_ids {
            if let Some(worker) = workers.get_mut(sid) {
                worker.busy = false;
            }
        }
        drop(workers);
        self.changed.notify_waiters();
    }

    pub async fn invoke_tts(
        &self,
        job_id: &str,
        model: &CatalogModel,
        job: crate::tts::TtsJob,
        ram_gb: u32,
        cpu_ram_headroom_gb: u32,
        preferred_slot_id: Option<&str>,
        on_chunk: Option<&mut (dyn FnMut(&[u8]) + Send)>,
    ) -> Result<(crate::tts::TtsOutput, String)> {
        let _cancel = self.register_job_cancel(job_id).await;
        let placement = match self
            .reserve_catalog_slot(
                job_id,
                model,
                ram_gb,
                cpu_ram_headroom_gb,
                preferred_slot_id,
                "tts",
            )
            .await
        {
            Ok(placement) => placement,
            Err(err) => {
                self.clear_job_cancel(job_id).await;
                return Err(err);
            }
        };
        let slot_id = if placement.use_tp_worker {
            format!("tp:{}", placement.slot_ids.join("+"))
        } else {
            placement
                .slot_ids
                .first()
                .cloned()
                .unwrap_or_default()
        };
        info!(slot = %slot_id, job_id, "running tts on claimed slot");
        let outcome = if crate::tts::runner::occupies_gpu(model) {
            let names = [model.model_id.as_str(), model.runtime_model.as_str()];
            let suspended = match self.suspend_slots(&placement, job_id, &names).await {
                Ok(slots) => slots,
                Err(err) => {
                    self.release_slot_busy(&placement.slot_ids).await;
                    self.clear_job_cancel(job_id).await;
                    return Err(err);
                }
            };
            let outcome = crate::tts::runner::synthesize(
                job,
                &placement.card,
                &placement.cuda_visible,
                on_chunk,
            )
            .await;
            self.resume_slots(suspended).await;
            outcome
        } else {
            let outcome = crate::tts::runner::synthesize(
                job,
                &placement.card,
                &placement.cuda_visible,
                on_chunk,
            )
            .await;
            self.release_slot_busy(&placement.slot_ids).await;
            outcome
        };
        self.clear_job_cancel(job_id).await;
        self.changed.notify_waiters();
        let out = match outcome {
            Ok(out) => out,
            Err(err) => {
                let code = crate::invoke_code::wire_code(&err);
                let slot = placement.slot_ids.first().map(|s| s.as_str()).unwrap_or("");
                self.note_slot_failure(&model.model_id, slot, code, &format!("{err:#}"))
                    .await;
                return Err(err.context(format!("slot_id={slot_id}")));
            }
        };
        Ok((out, slot_id))
    }

    pub async fn invoke_image(
        &self,
        job_id: &str,
        model: &CatalogModel,
        job: crate::image::ImageJob,
        ram_gb: u32,
        cpu_ram_headroom_gb: u32,
        mut on_delta: Option<Box<dyn FnMut(String) + Send>>,
        preferred_slot_id: Option<&str>,
    ) -> Result<(Vec<GeneratedImage>, InvokeTimings, String)> {
        // Before claiming a GPU / killing llama.cpp: image jobs cannot run on a full disk.
        crate::image::refuse_if_disk_full()?;
        let cancel = self.register_job_cancel(job_id).await;
        let started = Instant::now();
        let placement = match self
            .reserve_catalog_slot(
                job_id,
                model,
                ram_gb,
                cpu_ram_headroom_gb,
                preferred_slot_id,
                "image",
            )
            .await
        {
            Ok(placement) => placement,
            Err(err) => {
                self.clear_job_cancel(job_id).await;
                return Err(err);
            }
        };

        let slot_id = if placement.use_tp_worker {
            format!("tp:{}", placement.slot_ids.join("+"))
        } else {
            placement
                .slot_ids
                .first()
                .cloned()
                .unwrap_or_default()
        };
        let image_device = crate::image::image_backend_for_card(&placement.card);
        info!(slot = %slot_id, device = %image_device, split = placement.use_tp_worker, job_id, "claimed slot for image job");

        let names = [model.model_id.as_str(), model.runtime_model.as_str()];
        let suspended = match self.suspend_slots(&placement, job_id, &names).await {
            Ok(slots) => slots,
            Err(err) => {
                self.release_slot_busy(&placement.slot_ids).await;
                self.clear_job_cancel(job_id).await;
                return Err(err);
            }
        };

        let mut on_progress = |phase: &str, pct: Option<f32>| {
            if let Some(cb) = on_delta.as_mut() {
                cb(format!("\u{1e}{}\u{1e}{}", phase, pct.unwrap_or(-1.0)));
            }
        };
        on_progress("loading", Some(0.0));

        let outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                Err(anyhow!("request_canceled"))
            }
            result = async {
                let weights = crate::image::sdcpp::resolve_weights(model)?;
                crate::image::sdcpp::generate(
                    &job,
                    &weights,
                    &placement.card,
                    &placement.cuda_visible,
                    placement.use_tp_worker,
                    &cancel,
                )
                .await
            } => result,
        };

        self.resume_slots(suspended).await;
        self.clear_job_cancel(job_id).await;

        let images = match outcome {
            Ok(images) => images,
            Err(err) => {
                let code = crate::invoke_code::wire_code(&err);
                let detail = format!("{err:#}");
                for sid in &placement.slot_ids {
                    self.note_slot_failure(&model.model_id, sid, code, &detail)
                        .await;
                }
                return Err(err.context(format!("slot_id={slot_id}")));
            }
        };
        let timings = InvokeTimings {
            model_load_ms: None,
            prefill_ms: None,
            decode_ms: None,
            total_ms: Some(started.elapsed().as_millis() as u64),
        };
        Ok((images, timings, slot_id))
    }

    async fn invoke_single(
        &self,
        placement: &Placement,
        job_id: &str,
        model_id: &str,
        runtime_model: &str,
        messages: &[ChatMessage],
        max_tokens: u32,
        model: &CatalogModel,
        on_delta: Option<&mut Box<dyn FnMut(String) + Send>>,
        cancel: &JobCancel,
        n_ctx_override: u32,
        selection: &crate::protocol::ControlSelection,
        lattice_rpc_peers: &[String],
    ) -> Result<(String, u32, u32, InvokeTimings, String)> {
        let slot_id = placement
            .slot_ids
            .first()
            .cloned()
            .ok_or_else(|| anyhow!("empty placement"))?;
        info!(
            slot = %slot_id,
            job_id,
            model = %model_id,
            "claimed compute slot"
        );
        // Take worker out of the map so other slots can run in parallel
        // (busy flag was already set under the claim lock in invoke()).
        // Record the checkout first: reconcile_slots respawns a slot that is in
        // neither map, which spawned a second worker on the same GPU mid-claim.
        self.mark_checkout(&slot_id, job_id, None, Vec::new()).await;
        let mut worker = {
            let mut workers = self.workers.lock().await;
            match workers.remove(&slot_id) {
                Some(w) => w,
                None => {
                    drop(workers);
                    self.clear_checkout(&slot_id).await;
                    return Err(self.err_missing_slot_worker(&slot_id).await);
                }
            }
        };
        let pid = worker.child.id();
        self.mark_checkout(&slot_id, job_id, pid, worker.loaded_models.clone())
            .await;
        let need_vision = crate::protocol::messages_have_images(messages);
        // Job/lease nCtx drives KV→RAM offload on mid-cards (phase 2 widen).
        let (n_ctx, offload_kqv) = crate::models::llama_context_plan_for_n_ctx(
            model,
            &placement.card,
            need_vision,
            n_ctx_override,
        );
        let already_loaded = worker
            .loaded_models
            .iter()
            .any(|m| m.eq_ignore_ascii_case(runtime_model) || m.eq_ignore_ascii_case(model_id));
        // Warm residents already count against OS "used". Requiring the full
        // weight-spill budget again double-counts and falsely refuses (laptop
        // ornith warm → need 11 GB free while weights already resident).
        // Offload KV: use the warm-capped reserve (not catalog full-window + 1).
        let ram_need = if already_loaded {
            if offload_kqv {
                0
            } else {
                crate::models::warm_kv_offload_ram_need_gb(model, need_vision)
            }
        } else if lattice_rpc_peers.is_empty() {
            crate::models::placement_sys_ram_need_gb(
                model,
                &placement.card,
                need_vision,
                crate::models::DEFAULT_CPU_RAM_HEADROOM_GB,
            )
        } else {
            // Local weight/KV share across local + RPC peer GPUs (not a fixed GB clamp).
            crate::models::placement_sys_ram_need_gb_for_rpc_peers(
                model,
                &placement.card,
                need_vision,
                crate::models::DEFAULT_CPU_RAM_HEADROOM_GB,
                lattice_rpc_peers.len(),
                0,
            )
        };
        let spills = !matches!(
            placement.card.strategy,
            crate::compute_pool::PoolStrategy::CpuOnly | crate::compute_pool::PoolStrategy::Metal
        ) && crate::models::placement_sys_ram_need_gb(model, &placement.card, need_vision, 0) > 0;
        let ram_guard = self.ram_ledger.lock().await;
        if let Some(reason) = self.spill_cpu_conflict(&slot_id, spills).await {
            drop(ram_guard);
            self.return_worker(slot_id.clone(), worker).await;
            return Err(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::AgentBusy,
                reason,
            ));
        }
        let mut avail = self.available_sys_ram_gb().await;
        // Cold load on this slot will evict our warm resident first (make_gpu_room).
        // OS "used" still counts that mmap — credit it or we refuse after claim
        // (fleet Laptop: place OK with reclaim credit, then need 11 / have 6).
        if !already_loaded {
            for loaded in &worker.loaded_models {
                let mb = warm_model_weight_mb(loaded);
                if mb == 0 || mb >= u64::MAX / 4 {
                    continue;
                }
                avail = avail.saturating_add(((mb + 1023) / 1024) as u32);
            }
        }
        if ram_need > avail {
            drop(ram_guard);
            self.return_worker(slot_id.clone(), worker).await;
            return Err(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::InsufficientVram,
                format!(
                    "not enough free system RAM for this slot (need {ram_need} GB, {avail} GB free after sibling reservations)"
                ),
            ));
        }
        // Show the in-flight runtime under Loaded while the worker is checked out.
        if !runtime_model.trim().is_empty()
            && !worker
                .loaded_models
                .iter()
                .any(|m| m.eq_ignore_ascii_case(runtime_model))
        {
            worker.loaded_models.push(runtime_model.to_string());
        }
        self.mark_checkout_reserved(
            &slot_id,
            job_id,
            pid,
            ram_need,
            worker.loaded_models.clone(),
        )
        .await;
        if spills {
            self.mark_checkout_spill(&slot_id).await;
        }
        drop(ram_guard);

        let req_id = next_req_id();
        let stream = on_delta.is_some();
        if !offload_kqv
            && !matches!(
                placement.card.strategy,
                crate::compute_pool::PoolStrategy::CpuOnly
            )
            && ram_need == 0
        {
            let used = crate::specs::detect_ram_used_gb().unwrap_or(0);
            let free = self
                .available_sys_ram_gb()
                .await
                .max(self.ram_gb.saturating_sub(used));
            let need = crate::models::kv_offload_ram_gb(model, need_vision);
            if free < need {
                self.return_worker(slot_id.clone(), worker).await;
                return Err(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::InsufficientVram,
                    format!(
                        "not enough free system RAM to hold the context (need {need} GB, {free} GB free)"
                    ),
                ));
            }
        }
        let outcome = worker_rpc_invoke_cancellable(
            &mut worker,
            WorkerRequest::Invoke {
                id: req_id,
                job_id: job_id.to_string(),
                model_id: model_id.to_string(),
                runtime_model: runtime_model.to_string(),
                messages: messages.to_vec(),
                max_tokens,
                stream,
                n_ctx,
                offload_kqv: Some(offload_kqv),
                chat_template: model.chat_template.clone(),
                short_completion_cutoff: model.short_completion_cutoff.clone(),
                controls: model.controls.clone(),
                selection: selection.clone(),
                lattice_rpc_peers: lattice_rpc_peers.to_vec(),
            },
            on_delta,
            cancel,
            self.cancel_grace(),
            !lattice_rpc_peers.is_empty(),
        )
        .await;

        if let Ok((_, _, _, _, loaded)) = &outcome {
            worker.loaded_models = loaded.clone();
        }
        // Fabric RPC peers register into ggml for the life of the worker process.
        // After the tunnel closes those sockets are dead; the next shard job that
        // reuses the same worker hits "send failed (size_to_send=8)" / malformed
        // RPC and falls back to a local-only load. Always recycle after shard.
        let shard_rpc = !lattice_rpc_peers.is_empty();
        if outcome.is_err()
            || shard_rpc
            || worker.child.try_wait().ok().flatten().is_some()
        {
            if let Err(err) = &outcome {
                warn!(
                    slot = %slot_id,
                    error = %format!("{err:#}"),
                    "slot worker invoke ended with error; respawning"
                );
                self.note_metal_decode_failure(&slot_id, &format!("{err:#}"))
                    .await;
            } else if shard_rpc {
                info!(
                    slot = %slot_id,
                    "respawning slot worker after lattice shard invoke"
                );
            } else {
                warn!(slot = %slot_id, "slot worker exited; respawning");
            }
            worker.healthy = false;
            // Kill+wait+reap before replace. kill_on_drop alone races the new
            // spawn (especially Windows/CUDA) and leaves a second role image.
            let _ = worker.child.kill().await;
            let _ = worker.child.wait().await;
            crate::supervisor::worker_job::reap_slot_image_processes(&slot_id);
            // Windows CUDA often keeps the previous worker's VRAM reserved for a
            // beat after process exit. Spawning immediately made the next job see
            // ~0.5 GB free and capacity-miss (need 4.5 GB) → fleet 503.
            if shard_rpc {
                tokio::time::sleep(Duration::from_millis(2500)).await;
            }
            if let Ok(new_w) = self.spawn_plan_worker(&worker.spec).await {
                worker = new_w;
            }
        }

        self.return_worker(slot_id.clone(), worker).await;
        outcome.map(|(c, p, t, timings, _)| (c, p, t, timings, slot_id))
    }

    async fn invoke_tp(
        &self,
        placement: &Placement,
        job_id: &str,
        model_id: &str,
        runtime_model: &str,
        messages: &[ChatMessage],
        max_tokens: u32,
        model: &CatalogModel,
        on_delta: Option<&mut Box<dyn FnMut(String) + Send>>,
        cancel: &JobCancel,
        n_ctx_override: u32,
        selection: &crate::protocol::ControlSelection,
        lattice_rpc_peers: &[String],
    ) -> Result<(String, u32, u32, InvokeTimings, String)> {
        // Slots already claimed busy by invoke(). Pause siblings, run TP, restore.
        let sibling_pids: Vec<(String, Option<u32>)> = {
            let mut workers = self.workers.lock().await;
            let mut out = Vec::new();
            for sid in &placement.slot_ids {
                let Some(w) = workers.get_mut(sid) else {
                    bail!("missing sibling slot {sid}");
                };
                let pid = w.child.id();
                // Stop the process so CVD can be reused by TP worker.
                let _ = w.child.kill().await;
                w.healthy = false;
                out.push((sid.clone(), pid));
            }
            out
        };
        for (sid, pid) in &sibling_pids {
            let need_vision = crate::protocol::messages_have_images(messages);
            let ram_need = if sid == &sibling_pids[0].0 {
                crate::models::placement_sys_ram_need_gb(
                    model,
                    &placement.card,
                    need_vision,
                    crate::models::DEFAULT_CPU_RAM_HEADROOM_GB,
                )
            } else {
                0
            };
            self.mark_checkout_reserved(
                sid,
                job_id,
                *pid,
                ram_need,
                if runtime_model.trim().is_empty() {
                    Vec::new()
                } else {
                    vec![runtime_model.to_string()]
                },
            )
            .await;
        }

        let tp_key = placement.slot_ids.join("+");
        let tp_spec = ComputeSlot {
            id: format!("tp:{tp_key}"),
            kind: "tensor_parallel".into(),
            priority: 5,
            card: placement.card.clone(),
            cuda_visible: placement.cuda_visible.clone(),
            tp_group: None,
        };

        let mut tp_worker = match spawn_worker(&tp_spec, false, &self.worker_job).await {
            Ok(w) => w,
            Err(err) => {
                // Restore siblings so slots aren't stuck busy after a failed claim.
                let mut workers = self.workers.lock().await;
                for sid in &placement.slot_ids {
                    if let Some(spec) = self.plan.slots.iter().find(|s| s.id == *sid) {
                        let metal = self.metal_gpu_unreliable_for(&spec.id).await;
                        match spawn_worker(spec, metal, &self.worker_job).await {
                            Ok(mut w) => {
                                w.busy = false;
                                workers.insert(sid.clone(), w);
                            }
                            Err(restore_err) => {
                                warn!(
                                    slot = %sid,
                                    error = %restore_err,
                                    "failed to restore slot worker after TP spawn failure"
                                );
                                if let Some(w) = workers.get_mut(sid) {
                                    w.busy = false;
                                }
                            }
                        }
                    }
                }
                drop(workers);
                for sid in &placement.slot_ids {
                    self.clear_checkout(sid).await;
                }
                self.changed.notify_waiters();
                return Err(err).context("spawn tensor-parallel worker");
            }
        };
        tp_worker.busy = true;

        let req_id = next_req_id();
        let stream = on_delta.is_some();
        let need_vision = crate::protocol::messages_have_images(messages);
        let (n_ctx, offload_kqv) = crate::models::llama_context_plan_for_n_ctx(
            model,
            &placement.card,
            need_vision,
            n_ctx_override,
        );
        let outcome = worker_rpc_invoke_cancellable(
            &mut tp_worker,
            WorkerRequest::Invoke {
                id: req_id,
                job_id: job_id.to_string(),
                model_id: model_id.to_string(),
                runtime_model: runtime_model.to_string(),
                messages: messages.to_vec(),
                max_tokens,
                stream,
                n_ctx,
                offload_kqv: Some(offload_kqv),
                chat_template: model.chat_template.clone(),
                short_completion_cutoff: model.short_completion_cutoff.clone(),
                controls: model.controls.clone(),
                selection: selection.clone(),
                lattice_rpc_peers: lattice_rpc_peers.to_vec(),
            },
            on_delta,
            cancel,
            self.cancel_grace(),
            !lattice_rpc_peers.is_empty(),
        )
        .await;

        let _ = tp_worker.child.kill().await;

        // Restore per-GPU workers.
        let mut workers = self.workers.lock().await;
        for sid in &placement.slot_ids {
            if let Some(spec) = self.plan.slots.iter().find(|s| s.id == *sid) {
                let metal = self.metal_gpu_unreliable_for(&spec.id).await;
                match spawn_worker(spec, metal, &self.worker_job).await {
                    Ok(mut w) => {
                        w.busy = false;
                        workers.insert(sid.clone(), w);
                    }
                    Err(err) => warn!(slot = %sid, error = %err, "failed to restore slot worker"),
                }
            }
        }
        drop(workers);
        for sid in &placement.slot_ids {
            self.clear_checkout(sid).await;
        }
        self.changed.notify_waiters();

        let tp_label = format!("tp:{}", placement.slot_ids.join("+"));
        outcome.map(|(c, p, t, timings, _)| (c, p, t, timings, tp_label))
    }
}

async fn spawn_worker(
    slot: &ComputeSlot,
    metal_gpu_decode_unreliable: bool,
    worker_job: &crate::supervisor::worker_job::WorkerJob,
) -> Result<SlotWorker> {
    // Always clear same-named leftovers before create — covers respawn and
    // supervisor-rebuild races on every OS.
    crate::supervisor::worker_job::reap_slot_image_processes(&slot.id);

    let boot = WorkerBootConfig {
        slot_id: slot.id.clone(),
        card: slot.card.clone(),
        cuda_visible: slot.cuda_visible.clone(),
        metal_gpu_decode_unreliable: metal_gpu_decode_unreliable
            && matches!(slot.card.strategy, PoolStrategy::Metal),
    };
    let boot_json = serde_json::to_string(&boot)?;
    // Re-exec this install's binary (or a per-slot hardlink/symlink) so PATH can't
    // pick an older agent, and process lists show scalattice-slot-{id} not a clone.
    let agent_bin = std::env::current_exe().unwrap_or_else(|_| {
        crate::paths::resolve_agent_binary()
            .unwrap_or_else(|_| std::path::PathBuf::from("scalattice-agent"))
    });
    let bin = crate::supervisor::worker_job::worker_image_for_slot(&agent_bin, &slot.id);

    // Unique localhost GGML-RPC port per slot (fabric terminates here).
    let rpc_port = allocate_slot_rpc_port();
    crate::llm::register_slot_rpc_port(&slot.id, rpc_port);

    let mut cmd = Command::new(&bin);
    cmd.arg("worker")
        .env("SCALATTICE_WORKER_CONFIG", &boot_json)
        .env("SCALATTICE_SLOT_ID", &slot.id)
        .env("SCALATTICE_RPC_PORT", rpc_port.to_string())
        // Worker logging owns its EnvFilter (full llama detail → agent.log).
        // Do not inherit a supervisor `RUST_LOG=warn` that would drop INFO thoughts.
        .env_remove("RUST_LOG")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        // Never inherit stderr into a GUI parent: Windows tray apps often don't
        // drain it, so llama/tracing fills the pipe and the worker stalls for minutes.
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    // Linux: PR_SET_PDEATHSIG so a hard-exited supervisor cannot orphan kids
    // (cuda/vulkan/metal/cpu). macOS: tracked PIDs + watchdog (no pdeathsig).
    // tokio::process::Command::pre_exec is inherent on Unix — no CommandExt import.
    #[cfg(unix)]
    unsafe {
        cmd.pre_exec(|| crate::supervisor::worker_job::install_child_guards());
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawn worker for slot {} ({})", slot.id, bin.display()))?;

    if let Some(pid) = child.id() {
        if let Err(err) = worker_job.assign_pid(pid) {
            warn!(
                slot = %slot.id,
                pid,
                error = %err,
                "failed to register slot worker with orphan-prevention job; orphan risk on hard exit"
            );
        }
    }

    let slot_log_id = slot.id.clone();
    if let Some(stderr) = child.stderr.take() {
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) => break,
                    Ok(_) => {
                        let t = line.trim();
                        if !t.is_empty() {
                            // Slot workers own llama.cpp. debug! was dropped by the INFO
                            // filter, so Verbose live logs never saw load dumps.
                            // Strip the worker's own tracing prefix so we don't nest
                            // timestamps/targets when the supervisor re-logs.
                            let (_lvl, body) = crate::cloud_log::normalize_tracing_message(t);
                            if !body.is_empty() {
                                info!(slot = %slot_log_id, "{body}");
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    }

    let stdin = child.stdin.take().context("worker stdin")?;
    let stdout = child.stdout.take().context("worker stdout")?;
    let mut worker = SlotWorker {
        spec: slot.clone(),
        child,
        stdin,
        reader: BufReader::new(stdout),
        busy: false,
        healthy: true,
        loaded_models: Vec::new(),
    };

    // Handshake
    let req_id = next_req_id();
    match worker_rpc(&mut worker, WorkerRequest::Ping { id: req_id }).await {
        Ok(WorkerResponse::Pong {
            incompatible,
            rpc_port,
            ..
        }) => {
            if incompatible {
                worker.healthy = false;
            }
            if rpc_port > 0 {
                crate::llm::register_slot_rpc_port(&slot.id, rpc_port);
            }
            Ok(worker)
        }
        Ok(other) => {
            let _ = worker.child.kill().await;
            let _ = worker.child.wait().await;
            crate::supervisor::worker_job::reap_slot_image_processes(&slot.id);
            bail!("unexpected ping response: {other:?}");
        }
        Err(err) => {
            let _ = worker.child.kill().await;
            let _ = worker.child.wait().await;
            crate::supervisor::worker_job::reap_slot_image_processes(&slot.id);
            Err(err)
        }
    }
}

fn try_parse_worker_response(line: &str) -> Option<WorkerResponse> {
    let trimmed = line.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return None;
    }
    serde_json::from_str(trimmed).ok()
}

async fn worker_rpc(worker: &mut SlotWorker, req: WorkerRequest) -> Result<WorkerResponse> {
    let expect_id = request_id(&req);
    let rpc_timeout = match &req {
        WorkerRequest::Warm { .. } => Duration::from_secs(10 * 60),
        WorkerRequest::Evict { .. } => Duration::from_secs(120),
        _ => Duration::from_secs(60),
    };
    let mut line = serde_json::to_string(&req)?;
    line.push('\n');
    if let Err(err) = write_worker_request(worker, line.as_bytes()).await {
        return Err(err);
    }

    let read = async {
        let mut buf = String::new();
        let mut skipped = 0u32;
        loop {
            buf.clear();
            let n = match worker.reader.read_line(&mut buf).await {
                Ok(n) => n,
                Err(err) => {
                    worker.healthy = false;
                    return Err(worker_read_error(err));
                }
            };
            if n == 0 {
                worker.healthy = false;
                return Err(crate::invoke_code::coded(
                    crate::invoke_code::InvokeErrorCode::WorkerLost,
                    format!("worker closed stdout (after {skipped} non-json line(s))"),
                ));
            }
            let Some(resp) = try_parse_worker_response(&buf) else {
                skipped += 1;
                if skipped <= 8 {
                    warn!(
                        slot = %worker.spec.id,
                        line = %buf.trim(),
                        "ignoring non-json worker stdout"
                    );
                }
                continue;
            };
            match &resp {
                WorkerResponse::Delta { .. } | WorkerResponse::Progress { .. } => continue,
                WorkerResponse::Pong { id, .. }
                | WorkerResponse::Ok { id }
                | WorkerResponse::Result { id, .. }
                | WorkerResponse::Health { id, .. }
                | WorkerResponse::Error { id, .. } => {
                    if id == &expect_id || expect_id == "unknown" {
                        return Ok(resp);
                    }
                }
            }
        }
    };

    match tokio::time::timeout(rpc_timeout, read).await {
        Ok(result) => result,
        Err(_) => {
            worker.healthy = false;
            let _ = worker.child.kill().await;
            Err(crate::invoke_code::coded(
                crate::invoke_code::InvokeErrorCode::WorkerLost,
                format!(
                    "worker rpc timed out after {}s (id={expect_id})",
                    rpc_timeout.as_secs()
                ),
            ))
        }
    }
}

async fn worker_rpc_invoke_cancellable(
    worker: &mut SlotWorker,
    req: WorkerRequest,
    mut on_delta: Option<&mut Box<dyn FnMut(String) + Send>>,
    cancel: &JobCancel,
    cancel_grace: Duration,
    shard_load: bool,
) -> Result<(String, u32, u32, InvokeTimings, Vec<String>)> {
    let expect_id = request_id(&req);
    let mut line = serde_json::to_string(&req)?;
    line.push('\n');
    if let Err(err) = write_worker_request(worker, line.as_bytes()).await {
        return Err(err);
    }

    let mut buf = String::new();
    let mut last_phase = String::from("start");
    let mut silence = worker_silence_for_phase_kind(&last_phase, shard_load);
    let mut phase_started = Instant::now();
    let mut last_progress = Instant::now();
    let mut last_cloud_keepalive = Instant::now();
    let invoke_started = Instant::now();
    let deadline = WORKER_INVOKE_DEADLINE;
    loop {
        if invoke_started.elapsed() >= deadline {
            warn!(
                slot = %worker.spec.id,
                phase = %last_phase,
                wall_s = invoke_started.elapsed().as_secs(),
                "killing worker; invoke exceeded absolute deadline"
            );
            let _ = worker.child.kill().await;
            let _ = worker.child.wait().await;
            worker.healthy = false;
            // Pre-decode: hop as busy so the router fails over without damage.
            // Decode: real timeout — the job started producing tokens.
            return Err(deadline_kill_error(&last_phase, deadline.as_secs()));
        }
        if phase_started.elapsed() >= worker_wall_for_phase_kind(&last_phase, shard_load) {
            warn!(
                slot = %worker.spec.id,
                phase = %last_phase,
                wall_s = phase_started.elapsed().as_secs(),
                "killing worker; invoke exceeded wall-clock limit"
            );
            let _ = worker.child.kill().await;
            let _ = worker.child.wait().await;
            worker.healthy = false;
            return Err(wall_kill_error(&last_phase));
        }
        buf.clear();
        let silence_left = silence
            .checked_sub(last_progress.elapsed())
            .unwrap_or(Duration::ZERO);
        let wall_left = worker_wall_for_phase_kind(&last_phase, shard_load)
            .checked_sub(phase_started.elapsed())
            .unwrap_or(Duration::from_millis(1));
        let deadline_left = deadline
            .checked_sub(invoke_started.elapsed())
            .unwrap_or(Duration::from_millis(1));
        let keepalive_left = WORKER_CLOUD_KEEPALIVE
            .checked_sub(last_cloud_keepalive.elapsed())
            .unwrap_or(Duration::ZERO);
        let wait = silence_left
            .min(wall_left)
            .min(deadline_left)
            .min(keepalive_left.max(Duration::from_millis(50)))
            .max(Duration::from_millis(50));
        tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                // Prefer cooperative cancel so the warm model stays resident.
                // Hard-kill only if the worker ignores Cancel (stuck in native code).
                info!(slot = %worker.spec.id, "requesting cooperative cancel");
                let mut cancel_line = serde_json::to_string(&WorkerRequest::Cancel {
                    id: expect_id.clone(),
                })?;
                cancel_line.push('\n');
                let _ = write_worker_request(worker, cancel_line.as_bytes()).await;
                let soft_deadline = Instant::now() + cancel_grace;
                loop {
                    if Instant::now() >= soft_deadline {
                        warn!(
                            slot = %worker.spec.id,
                            grace_ms = cancel_grace.as_millis(),
                            "cooperative cancel timed out; killing worker"
                        );
                        let _ = worker.child.kill().await;
                        let _ = worker.child.wait().await;
                        worker.healthy = false;
                        bail!("request_canceled");
                    }
                    buf.clear();
                    let wait = soft_deadline
                        .saturating_duration_since(Instant::now())
                        .max(Duration::from_millis(50));
                    match tokio::time::timeout(wait, worker.reader.read_line(&mut buf)).await {
                        Ok(Ok(0)) => {
                            worker.healthy = false;
                            bail!("request_canceled");
                        }
                        Ok(Ok(_)) => {
                            let Some(resp) = try_parse_worker_response(&buf) else {
                                continue;
                            };
                            match resp {
                                WorkerResponse::Error { id, error }
                                    if id == expect_id
                                        && error.to_ascii_lowercase().contains("request_canceled") =>
                                {
                                    bail!("request_canceled");
                                }
                                WorkerResponse::Error { id, .. } if id == expect_id => {
                                    bail!("request_canceled");
                                }
                                WorkerResponse::Result { id, .. } if id == expect_id => {
                                    // Race: finished just as we cancelled.
                                    bail!("request_canceled");
                                }
                                WorkerResponse::Delta { id, .. }
                                | WorkerResponse::Progress { id, .. }
                                    if id == expect_id =>
                                {
                                    // Still winding down.
                                }
                                _ => {}
                            }
                        }
                        Ok(Err(_)) => {
                            worker.healthy = false;
                            bail!("request_canceled");
                        }
                        Err(_) => continue,
                    }
                }
            }
            n = worker.reader.read_line(&mut buf) => {
                let n = match n {
                    Ok(n) => n,
                    Err(err) => {
                        worker.healthy = false;
                        return Err(worker_read_error(err));
                    }
                };
                if n == 0 {
                    worker.healthy = false;
                    return Err(crate::invoke_code::coded(
                        crate::invoke_code::InvokeErrorCode::WorkerLost,
                        "worker closed stdout during invoke",
                    ));
                }
                let Some(resp) = try_parse_worker_response(&buf) else {
                    warn!(
                        slot = %worker.spec.id,
                        line = %buf.trim(),
                        "ignoring non-json worker stdout during invoke"
                    );
                    continue;
                };
                match resp {
                    WorkerResponse::Progress { id, phase, pct } if id == expect_id => {
                        if last_phase != phase {
                            last_phase = phase.clone();
                            phase_started = Instant::now();
                        }
                        silence = worker_silence_for_phase_kind(&phase, shard_load);
                        last_progress = Instant::now();
                        last_cloud_keepalive = Instant::now();
                        if let Some(cb) = on_delta.as_mut() {
                            cb(format!(
                                "\u{1e}{}\u{1e}{}",
                                phase,
                                pct.unwrap_or(-1.0)
                            ));
                        }
                    }
                    WorkerResponse::Delta { id, text } if id == expect_id => {
                        if last_phase != "decode" {
                            last_phase = "decode".to_string();
                            phase_started = Instant::now();
                        }
                        silence = WORKER_DECODE_SILENCE;
                        last_progress = Instant::now();
                        last_cloud_keepalive = Instant::now();
                        if let Some(cb) = on_delta.as_mut() {
                            cb(text);
                        }
                    }
                    WorkerResponse::Result {
                        id,
                        content,
                        prompt_tokens,
                        completion_tokens,
                        timings,
                        loaded_models,
                    } if id == expect_id => {
                        return Ok((
                            content,
                            prompt_tokens,
                            completion_tokens,
                            timings,
                            loaded_models,
                        ));
                    }
                    WorkerResponse::Error { id, error } if id == expect_id => {
                        return Err(crate::invoke_code::error_from_wire(&error));
                    }
                    other => {
                        warn!(?other, "ignoring unexpected worker message during invoke");
                    }
                }
            }
            _ = tokio::time::sleep(wait) => {
                // Fabric SET_TENSOR prints no llama.cpp progress. Treat an open
                // tunnel / pending outbox as live progress so silence cannot
                // kill a moving shard upload.
                if shard_load && crate::llm::fabric_transfer_busy() {
                    last_progress = Instant::now();
                }
                // Keep the router stall timer alive during long mmap/load without
                // resetting the worker silence clock (still kill at 180s of no real progress).
                if phase_sends_cloud_keepalive(&last_phase)
                    && last_cloud_keepalive.elapsed() >= WORKER_CLOUD_KEEPALIVE
                    && last_progress.elapsed() < silence
                {
                    last_cloud_keepalive = Instant::now();
                    if let Some(cb) = on_delta.as_mut() {
                        cb(format!("\u{1e}{}\u{1e}-1", last_phase));
                    }
                }
                if last_progress.elapsed() < silence {
                    continue;
                }
                warn!(
                    slot = %worker.spec.id,
                    phase = %last_phase,
                    silence_s = silence.as_secs(),
                    "killing worker; progress comms went silent"
                );
                let _ = worker.child.kill().await;
                let _ = worker.child.wait().await;
                worker.healthy = false;
                // Match wall/deadline: silence before first token is a hop, not a
                // one-strike invoke_timeout (fleet: poorweave phase=evict).
                return Err(silence_kill_error(&last_phase));
            }
        }
    }
}

fn request_id(req: &WorkerRequest) -> String {
    match req {
        WorkerRequest::Ping { id }
        | WorkerRequest::Warm { id, .. }
        | WorkerRequest::Invoke { id, .. }
        | WorkerRequest::Evict { id }
        | WorkerRequest::Cancel { id }
        | WorkerRequest::Health { id }
        | WorkerRequest::Shutdown { id } => id.clone(),
    }
}

/// Worker process died (CUDA abort / stdout close). Retry on another slot
/// unless the client already received tokens or the error is a real reject.
fn worker_crash_retryable(err: &anyhow::Error) -> bool {
    if err.chain().any(|cause| {
        cause
            .downcast_ref::<crate::invoke_code::CodedError>()
            .is_some()
    }) {
        return crate::invoke_code::crash_retryable(err);
    }
    // A worker that still sends a bare sentence (no code). Our own failures are coded above.
    let d = format!("{err:#}").to_lowercase();
    let benign = matches!(
        crate::invoke_code::code_of(err),
        crate::invoke_code::InvokeErrorCode::RequestCanceled
            | crate::invoke_code::InvokeErrorCode::PromptTooLong
            | crate::invoke_code::InvokeErrorCode::InvalidImage
            | crate::invoke_code::InvokeErrorCode::AgentBusy
            | crate::invoke_code::InvokeErrorCode::NoIdleSlot
            | crate::invoke_code::InvokeErrorCode::InsufficientVram
    );
    if benign && !d.contains("null result") && !d.contains("closed stdout") {
        return false;
    }
    d.contains("closed stdout")
        || d.contains("broken pipe")
        || d.contains("pipe is being closed")
        || d.contains("pipe has been ended")
        || d.contains("os error 232")
        || d.contains("null result")
        || d.contains("create llama context")
        || d.contains("out of memory")
        || d.contains("cudamalloc")
        || d.contains("cuda error")
}

/// Worker already gone: surface a coded loss, not the raw OS pipe error.
fn worker_pipe_closed(err: &std::io::Error) -> bool {
    if err.kind() == std::io::ErrorKind::BrokenPipe {
        return true;
    }
    match err.raw_os_error() {
        // Unix EPIPE. Windows 32 is a sharing violation, not a pipe.
        Some(32) if !cfg!(windows) => true,
        // ERROR_BROKEN_PIPE and ERROR_NO_DATA ("The pipe is being closed").
        Some(109) | Some(232) => true,
        _ => false,
    }
}

fn worker_read_error(err: std::io::Error) -> anyhow::Error {
    if worker_pipe_closed(&err) {
        worker_lost("worker process exited (broken pipe while reading the reply)")
    } else {
        anyhow::Error::new(err).context("read worker response")
    }
}

fn worker_lost(detail: impl Into<String>) -> anyhow::Error {
    crate::invoke_code::coded(crate::invoke_code::InvokeErrorCode::WorkerLost, detail)
}

async fn write_worker_request(worker: &mut SlotWorker, bytes: &[u8]) -> Result<()> {
    if worker.child.try_wait().ok().flatten().is_some() {
        worker.healthy = false;
        return Err(worker_lost(
            "worker process already exited before the job was sent",
        ));
    }
    if let Err(err) = worker.stdin.write_all(bytes).await {
        worker.healthy = false;
        if worker_pipe_closed(&err) {
            return Err(worker_lost(
                "worker process exited (broken pipe while sending the job)",
            ));
        }
        return Err(err).context("write worker request");
    }
    if let Err(err) = worker.stdin.flush().await {
        worker.healthy = false;
        if worker_pipe_closed(&err) {
            return Err(worker_lost(
                "worker process exited (broken pipe while sending the job)",
            ));
        }
        return Err(err).context("flush worker request");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        deadline_kill_error, nvidia_slots_unusable, phase_before_first_token,
        phase_sends_cloud_keepalive, silence_kill_error, wall_kill_error, worker_crash_retryable,
        worker_silence_for_phase, worker_silence_for_phase_kind, worker_wall_for_phase_kind,
        STUCK_CHECKOUT, WORKER_CLOUD_KEEPALIVE, WORKER_DECODE_SILENCE, WORKER_DECODE_WALL,
        WORKER_FIRST_TOKEN_HOP, WORKER_INVOKE_DEADLINE, WORKER_LOAD_SILENCE, WORKER_LOAD_WALL,
        WORKER_PREFILL_SILENCE, WORKER_SHARD_LOAD_SILENCE, WORKER_SHARD_LOAD_WALL,
    };
    use crate::compute_pool::build_compute_slots;
    use crate::invoke_code::{code_of, wire_code, InvokeErrorCode};
    use crate::specs::ComputeDevice;
    use std::collections::HashSet;
    use std::time::Duration;

    const KNOWN_PHASES: &[&str] = &["start", "load", "evict", "prefill", "context", "decode"];

    #[test]
    fn amd_slot_failure_is_not_a_nvidia_driver_fault() {
        let devices = [
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "RTX 3050 Ti".into(),
                vram_gb: Some(4),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
            ComputeDevice {
                id: "cpu:0".into(),
                kind: "cpu".into(),
                name: "CPU".into(),
                vram_gb: None,
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
        ];
        let plan = build_compute_slots(&devices).unwrap();
        let mut unusable = HashSet::new();
        unusable.insert("cpu-0".to_string());
        assert!(!nvidia_slots_unusable(&plan.slots, &unusable));
        unusable.insert("cuda-0".to_string());
        assert!(nvidia_slots_unusable(&plan.slots, &unusable));
    }

    #[test]
    fn stdout_close_retries_on_another_slot() {
        let err = anyhow::anyhow!("worker closed stdout during invoke");
        assert!(worker_crash_retryable(&err));
    }

    #[test]
    fn broken_pipe_is_a_dead_worker_not_a_model_failure() {
        let unix = std::io::Error::from_raw_os_error(32);
        let win = std::io::Error::from_raw_os_error(232);
        if !cfg!(windows) {
            assert!(super::worker_pipe_closed(&unix));
        }
        assert!(super::worker_pipe_closed(&win));
        assert!(worker_crash_retryable(&anyhow::anyhow!(
            "Broken pipe (os error 32)"
        )));
        assert!(worker_crash_retryable(&anyhow::anyhow!(
            "The pipe is being closed. (os error 232)"
        )));
        let coded = super::worker_lost("worker process exited (broken pipe while sending the job)");
        assert_eq!(
            code_of(&coded),
            InvokeErrorCode::WorkerLost
        );
        assert!(worker_crash_retryable(&coded));
    }

    #[test]
    fn cancel_and_busy_do_not_retry() {
        assert!(!worker_crash_retryable(&anyhow::anyhow!(
            "request_canceled"
        )));
        assert!(!worker_crash_retryable(&anyhow::anyhow!(
            "agent_busy: no idle compute slot"
        )));
    }

    #[test]
    fn silence_and_wall_budgets_for_every_known_phase() {
        // Silence: long quiet window for weight open/unload + prefill; short for decode.
        for phase in ["start", "load", "evict", "prefill", "context"] {
            assert_eq!(
                worker_silence_for_phase(phase),
                WORKER_PREFILL_SILENCE,
                "silence[{phase}]"
            );
        }
        assert_eq!(worker_silence_for_phase("decode"), WORKER_DECODE_SILENCE);
        // Unknown phase stays on the short load-silence default (not decode).
        assert_eq!(worker_silence_for_phase("unknown"), WORKER_LOAD_SILENCE);
        assert_eq!(worker_silence_for_phase(""), WORKER_LOAD_SILENCE);

        // Wall: load/start/evict share the cold-weight wall; prefill hops sooner.
        for phase in ["start", "load", "evict"] {
            assert_eq!(
                worker_wall_for_phase_kind(phase, false),
                WORKER_LOAD_WALL,
                "wall[{phase}]"
            );
        }
        assert_eq!(worker_wall_for_phase_kind("prefill", false), WORKER_FIRST_TOKEN_HOP);
        assert_eq!(worker_wall_for_phase_kind("context", false), WORKER_FIRST_TOKEN_HOP);
        assert_eq!(worker_wall_for_phase_kind("decode", false), WORKER_DECODE_WALL);
        assert_eq!(worker_wall_for_phase_kind("unknown", false), WORKER_FIRST_TOKEN_HOP);

        assert!(WORKER_PREFILL_SILENCE > WORKER_DECODE_SILENCE);
        assert!(WORKER_PREFILL_SILENCE > WORKER_LOAD_SILENCE);
        assert!(WORKER_LOAD_WALL < WORKER_FIRST_TOKEN_HOP);
        assert!(WORKER_SHARD_LOAD_WALL > WORKER_LOAD_WALL);
        assert!(WORKER_SHARD_LOAD_WALL <= WORKER_INVOKE_DEADLINE);
        assert!(WORKER_SHARD_LOAD_SILENCE >= WORKER_PREFILL_SILENCE);
        assert!(WORKER_FIRST_TOKEN_HOP < WORKER_INVOKE_DEADLINE);
        assert_eq!(
            worker_wall_for_phase_kind("load", true),
            WORKER_SHARD_LOAD_WALL
        );
        assert_eq!(worker_wall_for_phase_kind("load", false), WORKER_LOAD_WALL);
        assert_eq!(
            worker_silence_for_phase_kind("load", true),
            WORKER_SHARD_LOAD_SILENCE
        );
        assert_eq!(
            worker_silence_for_phase_kind("load", false),
            WORKER_PREFILL_SILENCE
        );
        assert!(WORKER_CLOUD_KEEPALIVE < WORKER_PREFILL_SILENCE);
        // Stuck checkout must outlive the absolute invoke deadline so Full Debug
        // reclaim does not race a still-legal long decode.
        assert!(STUCK_CHECKOUT > WORKER_INVOKE_DEADLINE);
    }

    #[test]
    fn phase_helpers_are_case_insensitive() {
        for phase in ["Evict", "EVICT", "eViCt", "Load", "DECODE", "Prefill"] {
            let lower = phase.to_ascii_lowercase();
            assert_eq!(
                worker_silence_for_phase(phase),
                worker_silence_for_phase(&lower),
                "silence case {phase}"
            );
            assert_eq!(
                worker_wall_for_phase_kind(phase, false),
                worker_wall_for_phase_kind(&lower, false),
                "wall case {phase}"
            );
            assert_eq!(
                phase_before_first_token(phase),
                phase_before_first_token(&lower),
                "before_token case {phase}"
            );
            assert_eq!(
                phase_sends_cloud_keepalive(phase),
                phase_sends_cloud_keepalive(&lower),
                "keepalive case {phase}"
            );
            assert_eq!(
                wire_code(&silence_kill_error(phase)),
                wire_code(&silence_kill_error(&lower)),
                "silence_kill case {phase}"
            );
        }
    }

    #[test]
    fn cloud_keepalive_covers_long_quiet_phases_not_decode() {
        for phase in ["start", "load", "evict", "prefill", "context"] {
            assert!(
                phase_sends_cloud_keepalive(phase),
                "keepalive expected for {phase}"
            );
        }
        assert!(!phase_sends_cloud_keepalive("decode"));
        assert!(!phase_sends_cloud_keepalive("unknown"));
        // Keepalive interval must be short enough to beat a typical 30s router stall.
        assert!(WORKER_CLOUD_KEEPALIVE <= Duration::from_secs(15));
    }

    #[test]
    fn silence_wall_and_deadline_hops_before_token_and_times_out_in_decode() {
        for phase in [
            "start", "load", "evict", "prefill", "context", "unknown", "",
        ] {
            assert!(
                phase_before_first_token(phase),
                "{phase} is before first token"
            );
            for (label, err) in [
                ("silence", silence_kill_error(phase)),
                ("wall", wall_kill_error(phase)),
                (
                    "deadline",
                    deadline_kill_error(phase, WORKER_INVOKE_DEADLINE.as_secs()),
                ),
            ] {
                assert_eq!(
                    code_of(&err),
                    InvokeErrorCode::AgentBusy,
                    "{label} kill [{phase}] must hop, not damage"
                );
                assert_eq!(wire_code(&err), "agent_busy");
                // Router may retry another machine; must not look like a crash retry.
                assert!(!worker_crash_retryable(&err));
                // Server one-strike damage keys off invoke_timeout — never agent_busy.
                assert_ne!(wire_code(&err), "invoke_timeout");
                assert_ne!(wire_code(&err), "provider_timeout");
            }
        }

        assert!(!phase_before_first_token("decode"));
        let silence_err = silence_kill_error("decode");
        let wall_err = wall_kill_error("decode");
        let deadline_err = deadline_kill_error("decode", WORKER_INVOKE_DEADLINE.as_secs());
        for (label, err, needle) in [
            ("silence", &silence_err, "worker made no progress"),
            ("wall", &wall_err, "exceeded wall-clock limit"),
            (
                "deadline",
                &deadline_err,
                "exceeded absolute invoke deadline",
            ),
        ] {
            assert_eq!(
                code_of(err),
                InvokeErrorCode::InvokeTimeout,
                "{label} decode"
            );
            assert_eq!(wire_code(err), "invoke_timeout");
            assert!(!worker_crash_retryable(err));
            assert!(
                format!("{err:#}").contains(needle),
                "{label} detail missing {needle}: {err:#}"
            );
        }
    }

    #[test]
    fn evict_matches_load_not_decode_on_every_changed_axis() {
        // The fleet bug: evict used the short silence + invoke_timeout path.
        assert_eq!(
            worker_silence_for_phase("evict"),
            worker_silence_for_phase("load")
        );
        assert_eq!(
            worker_wall_for_phase_kind("evict", false),
            worker_wall_for_phase_kind("load", false)
        );
        assert_ne!(
            worker_silence_for_phase("evict"),
            worker_silence_for_phase("decode")
        );
        assert_ne!(
            worker_wall_for_phase_kind("evict", false),
            worker_wall_for_phase_kind("decode", false)
        );
        assert_eq!(
            phase_sends_cloud_keepalive("evict"),
            phase_sends_cloud_keepalive("load")
        );
        assert_ne!(
            phase_sends_cloud_keepalive("evict"),
            phase_sends_cloud_keepalive("decode")
        );
        assert_eq!(
            wire_code(&silence_kill_error("evict")),
            wire_code(&silence_kill_error("load"))
        );
        assert_ne!(
            wire_code(&silence_kill_error("evict")),
            wire_code(&silence_kill_error("decode"))
        );
        assert_eq!(
            wire_code(&wall_kill_error("evict")),
            wire_code(&wall_kill_error("load"))
        );
        assert_ne!(
            wire_code(&wall_kill_error("evict")),
            wire_code(&wall_kill_error("decode"))
        );
        assert_eq!(
            wire_code(&deadline_kill_error("evict", 60)),
            wire_code(&deadline_kill_error("load", 60))
        );
        assert_ne!(
            wire_code(&deadline_kill_error("evict", 60)),
            wire_code(&deadline_kill_error("decode", 60))
        );
    }

    #[test]
    fn changed_helpers_cover_all_known_phases_without_panic() {
        for phase in KNOWN_PHASES {
            let _ = worker_silence_for_phase(phase);
            let _ = worker_wall_for_phase_kind(phase, false);
            let _ = phase_before_first_token(phase);
            let _ = phase_sends_cloud_keepalive(phase);
            for err in [
                silence_kill_error(phase),
                wall_kill_error(phase),
                deadline_kill_error(phase, WORKER_INVOKE_DEADLINE.as_secs()),
            ] {
                assert!(
                    matches!(
                        code_of(&err),
                        InvokeErrorCode::AgentBusy | InvokeErrorCode::InvokeTimeout
                    ),
                    "unexpected code for {phase}: {}",
                    wire_code(&err)
                );
            }
        }
    }
}
