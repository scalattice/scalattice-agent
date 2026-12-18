use serde::{Deserialize, Serialize};
#[cfg(not(target_os = "macos"))]
use std::collections::HashSet;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_os = "macos"))]
use std::sync::OnceLock;

mod host;
mod process_accel;
#[cfg(any(test, not(target_os = "macos")))]
use host::bytes_to_gb;
#[allow(unused_imports)]
pub use host::disk_avail_bytes;
pub use host::{
    detect_cpu_model, detect_cpu_util_pct, detect_hostname, detect_install_id, detect_ram_gb,
    detect_ram_used_gb, disk_is_full, refresh_disk_full_flag,
};

/// Logical CPU thread count for CPU-slot capability gating.
pub fn cpu_logical_cores() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(0)
}
use host::{disk_usage_gb, host_os_fields};

/// On Windows, console tools (`nvidia-smi`, `powershell`, `where`) briefly flash a
/// cmd window unless CREATE_NO_WINDOW is set. Specs are refreshed on every
/// heartbeat, so that flash looks like an endless open/close loop.
fn hide_console(cmd: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd
}

#[cfg(windows)]
fn powershell_hidden(args: &[&str]) -> Command {
    let mut cmd = Command::new("powershell");
    hide_console(&mut cmd);
    cmd.arg("-NoProfile");
    cmd.arg("-WindowStyle");
    cmd.arg("Hidden");
    for arg in args {
        cmd.arg(arg);
    }
    cmd
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComputeDevice {
    pub id: String,
    pub kind: String,
    pub name: String,
    #[serde(rename = "vramGb", skip_serializing_if = "Option::is_none")]
    pub vram_gb: Option<u32>,
    #[serde(rename = "vramUsedGb", skip_serializing_if = "Option::is_none")]
    pub vram_used_gb: Option<u32>,
    #[serde(rename = "utilPct", skip_serializing_if = "Option::is_none")]
    pub util_pct: Option<u8>,
    #[serde(default)]
    pub enabled: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct MachineSpecs {
    #[serde(rename = "agentVersion", skip_serializing_if = "Option::is_none")]
    pub agent_version: Option<String>,
    #[serde(rename = "gpuName", skip_serializing_if = "Option::is_none")]
    pub gpu_name: Option<String>,
    #[serde(rename = "vramGb", skip_serializing_if = "Option::is_none")]
    pub vram_gb: Option<u32>,
    #[serde(rename = "vramUsedGb", skip_serializing_if = "Option::is_none")]
    pub vram_used_gb: Option<u32>,
    #[serde(rename = "gpuUtilPct", skip_serializing_if = "Option::is_none")]
    pub gpu_util_pct: Option<u8>,
    #[serde(rename = "gpuCount", skip_serializing_if = "Option::is_none")]
    pub gpu_count: Option<u8>,
    #[serde(rename = "driverVersion", skip_serializing_if = "Option::is_none")]
    pub driver_version: Option<String>,
    #[serde(rename = "cudaVersion", skip_serializing_if = "Option::is_none")]
    pub cuda_version: Option<String>,
    #[serde(rename = "hostname", skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    /// OS install id (Windows MachineGuid, Linux machine-id, macOS platform UUID).
    /// Reported so the server can recognize the same PC after a new account.
    /// A modified agent can send a different value.
    #[serde(rename = "installId", skip_serializing_if = "Option::is_none")]
    pub install_id: Option<String>,
    #[serde(rename = "cpuModel", skip_serializing_if = "Option::is_none")]
    pub cpu_model: Option<String>,
    /// Logical CPU threads (std::thread::available_parallelism). Used to gate
    /// CPU-only model enable/download so weak boxes do not crawl huge GGUFs.
    #[serde(rename = "cpuLogicalCores", skip_serializing_if = "Option::is_none")]
    pub cpu_logical_cores: Option<u32>,
    #[serde(rename = "ramGb", skip_serializing_if = "Option::is_none")]
    pub ram_gb: Option<u32>,
    #[serde(rename = "ramUsedGb", skip_serializing_if = "Option::is_none")]
    pub ram_used_gb: Option<u32>,
    #[serde(rename = "diskTotalGb", skip_serializing_if = "Option::is_none")]
    pub disk_total_gb: Option<u32>,
    #[serde(rename = "diskUsedGb", skip_serializing_if = "Option::is_none")]
    pub disk_used_gb: Option<u32>,
    #[serde(rename = "diskFreeGb", skip_serializing_if = "Option::is_none")]
    pub disk_free_gb: Option<u32>,
    #[serde(rename = "os", skip_serializing_if = "Option::is_none")]
    pub os: Option<String>,
    #[serde(rename = "osVersion", skip_serializing_if = "Option::is_none")]
    pub os_version: Option<String>,
    #[serde(rename = "osPretty", skip_serializing_if = "Option::is_none")]
    pub os_pretty: Option<String>,
    #[serde(rename = "computeDevices", skip_serializing_if = "Vec::is_empty")]
    pub compute_devices: Vec<ComputeDevice>,
}

fn agent_version_string() -> String {
    crate::update::current_version().to_string()
}

pub fn detect_all_compute_devices() -> Vec<ComputeDevice> {
    #[cfg(target_os = "macos")]
    {
        let mut devices = Vec::new();
        devices.extend(detect_apple_metal_device());
        // Unified memory: CPU is not a second compute device beside Metal.
        if !devices.iter().any(|d| d.kind == "metal") {
            devices.extend(detect_cpu_device());
        }
        for device in &mut devices {
            if device.kind == "metal" {
                device.enabled = true;
            }
        }
        enable_cpu_if_no_accelerator(&mut devices);
        prefer_cpu_only_for_update_smoke(&mut devices);
        return devices;
    }

    #[cfg(not(target_os = "macos"))]
    {
        let mut devices = Vec::new();
        devices.extend(detect_nvidia_devices());
        devices.extend(detect_amd_devices());
        devices.extend(detect_pci_vulkan_discrete_devices(&devices));
        devices.extend(detect_integrated_pci_devices(&devices));
        devices.extend(detect_cpu_device());

        for device in &mut devices {
            if device.kind == "discrete" {
                device.enabled = true;
            }
        }
        enable_cpu_if_no_accelerator(&mut devices);
        prefer_cpu_only_for_update_smoke(&mut devices);

        return devices;
    }

    #[allow(unreachable_code)]
    Vec::new()
}

/// CPU is off by default when a GPU exists. With no accelerator (typical GitHub
/// runner, CPU-only provider), leave it off and the supervisor exits immediately.
/// systemd Restart=always then crash-loops and the agent never reaches Cloud.
fn is_accelerator_kind(kind: &str) -> bool {
    kind == "discrete" || kind == "integrated" || kind == "metal"
}

fn enable_cpu_if_no_accelerator(devices: &mut Vec<ComputeDevice>) {
    if devices.iter().any(|d| d.enabled) {
        return;
    }
    if let Some(cpu) = devices.iter_mut().find(|d| d.kind == "cpu") {
        cpu.enabled = true;
        return;
    }
    let mut cpu = fallback_cpu_device();
    cpu.enabled = true;
    devices.push(cpu);
}

/// Update smoke only needs a live Cloud session. Pin to CPU so CI does not
/// initialize Metal/CUDA (slow, and on Windows it would fight the host agent).
///
/// macOS production omits `cpu:0` beside Metal. Smoke still has to inject CPU
/// *before* disabling accelerators, or supervisor start fails with nothing
/// enabled and the agent never registers with the mock Cloud WS.
fn prefer_cpu_only_for_update_smoke(devices: &mut Vec<ComputeDevice>) {
    if !crate::config::update_smoke_test() {
        return;
    }
    pin_devices_to_cpu_only(devices);
}

fn pin_devices_to_cpu_only(devices: &mut Vec<ComputeDevice>) {
    if !devices.iter().any(|d| d.kind == "cpu") {
        devices.push(fallback_cpu_device());
    }
    for device in devices.iter_mut() {
        device.enabled = device.kind == "cpu";
    }
}

pub fn apply_compute_policy(devices: &mut [ComputeDevice], policy: &[(String, bool)]) {
    if policy.is_empty() {
        return;
    }
    let policy_map: std::collections::HashMap<_, _> = policy.iter().cloned().collect();
    for device in devices {
        if let Some(enabled) = policy_map.get(&device.id) {
            device.enabled = *enabled;
        }
    }
}

pub fn detect_machine_specs() -> MachineSpecs {
    let hostname = detect_hostname();
    let cpu_model = detect_cpu_model();
    let ram_gb = detect_ram_gb();
    let devices = detect_all_compute_devices();
    if devices.is_empty() {
        let disk = disk_usage_gb().unwrap_or((None, None, None));
        let (os, os_version, os_pretty) = host_os_fields();
        return MachineSpecs {
            agent_version: Some(agent_version_string()),
            hostname,
            cpu_model,
            cpu_logical_cores: Some(cpu_logical_cores()).filter(|&n| n > 0),
            ram_gb,
            ram_used_gb: detect_ram_used_gb(),
            disk_total_gb: disk.0,
            disk_used_gb: disk.1,
            disk_free_gb: disk.2,
            os,
            os_version,
            os_pretty,
            install_id: detect_install_id(),
            ..MachineSpecs::default()
        };
    }

    build_specs_from_devices(&devices, hostname, cpu_model, ram_gb, None, None)
}

pub fn build_specs_from_devices(
    devices: &[ComputeDevice],
    hostname: Option<String>,
    cpu_model: Option<String>,
    ram_gb: Option<u32>,
    driver_version: Option<String>,
    cuda_version: Option<String>,
) -> MachineSpecs {
    let enabled: Vec<&ComputeDevice> = devices.iter().filter(|d| d.enabled).collect();
    let accelerators: Vec<&ComputeDevice> = enabled
        .iter()
        .copied()
        .filter(|d| is_accelerator_kind(&d.kind))
        .collect();
    let discrete_count = accelerators.iter().filter(|d| d.kind == "discrete").count();

    // GPU line is accelerators only: do not concatenate the CPU brand into it.
    let gpu_name = if accelerators.len() == 1 {
        Some(accelerators[0].name.clone())
    } else if accelerators.len() > 1 {
        Some(
            accelerators
                .iter()
                .map(|d| d.name.as_str())
                .collect::<Vec<_>>()
                .join(" + "),
        )
    } else {
        None
    };

    let vram_gb = sum_option(accelerators.iter().filter_map(|d| d.vram_gb));
    let vram_used_gb = sum_option(enabled.iter().filter_map(|d| d.vram_used_gb));
    let gpu_util_pct = enabled.iter().filter_map(|d| d.util_pct).max();

    let gpu_count = if discrete_count > 0 {
        Some(discrete_count.min(255) as u8)
    } else if !accelerators.is_empty() {
        Some(accelerators.len().min(255) as u8)
    } else {
        None
    };

    let disk = disk_usage_gb().unwrap_or((None, None, None));
    let (os, os_version, os_pretty) = host_os_fields();

    MachineSpecs {
        agent_version: Some(agent_version_string()),
        gpu_name,
        vram_gb,
        vram_used_gb,
        gpu_util_pct,
        gpu_count,
        driver_version,
        cuda_version,
        hostname,
        cpu_model,
        cpu_logical_cores: Some(cpu_logical_cores()).filter(|&n| n > 0),
        ram_gb,
        ram_used_gb: detect_ram_used_gb(),
        disk_total_gb: disk.0,
        disk_used_gb: disk.1,
        disk_free_gb: disk.2,
        os,
        os_version,
        os_pretty,
        install_id: detect_install_id(),
        compute_devices: devices.to_vec(),
    }
}

pub fn status_line(specs: &MachineSpecs) -> String {
    let enabled: Vec<_> = specs.compute_devices.iter().filter(|d| d.enabled).collect();

    if !enabled.is_empty() {
        let names: Vec<_> = enabled.iter().map(|d| d.name.as_str()).collect();
        let label = if names.len() > 1 {
            format!("{} devices enabled", names.len())
        } else {
            names[0].to_string()
        };
        let vram = specs
            .vram_gb
            .map(|vram| format!(" · {vram} GB VRAM"))
            .unwrap_or_default();
        let util = specs
            .gpu_util_pct
            .map(|pct| format!(" · {pct}% load"))
            .unwrap_or_default();
        return format!("Compute enabled · {label}{vram}{util}");
    }

    match (&specs.gpu_name, specs.vram_gb) {
        (Some(name), Some(vram)) => {
            let util = specs
                .gpu_util_pct
                .map(|pct| format!(" · {pct}% load"))
                .unwrap_or_default();
            format!("GPU detected · {name} · {vram} GB VRAM{util}")
        }
        (Some(name), None) => format!("GPU detected · {name}"),
        (None, _) => {
            let total = specs.compute_devices.len();
            let enabled = specs.compute_devices.iter().filter(|d| d.enabled).count();
            if total > 0 && enabled > 0 {
                format!("{enabled} of {total} compute device(s) enabled")
            } else if total > 0 {
                format!("{total} compute device(s) detected (none enabled in dashboard)")
            } else {
                "No GPU detected (install vendor tools or check drivers)".to_string()
            }
        }
    }
}

fn sum_option(values: impl Iterator<Item = u32>) -> Option<u32> {
    let total: u32 = values.sum();
    if total > 0 {
        Some(total)
    } else {
        None
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_nvidia_devices() -> Vec<ComputeDevice> {
    let mut devices = Vec::new();
    for bin in nvidia_smi_bins() {
        devices = detect_nvidia_devices_from(&bin);
        if !devices.is_empty() {
            break;
        }
    }
    if devices.is_empty() {
        devices = detect_nvidia_devices_from_procfs();
    }
    // Fill any missing nameplates: per-index memory query, then nvidia-smi -q.
    fill_nvidia_vram_gaps(&mut devices);
    reconcile_nvidia_used_with_live_free(&mut devices);
    devices
}

/// Prefer the higher free estimate from `live_cuda_free_*` (max of total−used and
/// memory.free) when writing `vramUsedGb`, so WDDM under-reports of free do not
/// stick in heartbeat / router packing.
#[cfg(not(target_os = "macos"))]
fn reconcile_nvidia_used_with_live_free(devices: &mut [ComputeDevice]) {
    let free_map = live_cuda_free_vram_by_index();
    if free_map.is_empty() {
        return;
    }
    for device in devices.iter_mut() {
        let Some(idx) = device
            .id
            .strip_prefix("nvidia:")
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        let Some(free_gb) = free_map.get(&idx).copied() else {
            continue;
        };
        let Some(total) = device.vram_gb else {
            continue;
        };
        if total == 0 || !free_gb.is_finite() || free_gb < 0.0 {
            continue;
        }
        let derived_used = ((f64::from(total) - free_gb).max(0.0).round() as u32).min(total);
        match device.vram_used_gb {
            Some(reported) if derived_used < reported => {
                device.vram_used_gb = Some(derived_used);
            }
            None => {
                device.vram_used_gb = Some(derived_used);
            }
            _ => {}
        }
    }
}

/// When a GPU was found by name but without memory.total, keep probing until we
/// know the size — never invent capacity or place on a soft 1 GB lie.
#[cfg(not(target_os = "macos"))]
fn fill_nvidia_vram_gaps(devices: &mut [ComputeDevice]) {
    if devices.iter().all(|d| d.vram_gb.is_some()) {
        return;
    }
    for bin in nvidia_smi_bins() {
        for device in devices.iter_mut() {
            if device.vram_gb.is_some() {
                continue;
            }
            let Some(idx) = device
                .id
                .strip_prefix("nvidia:")
                .and_then(|s| s.parse::<u32>().ok())
            else {
                continue;
            };
            if let Some((total, used)) = query_nvidia_index_memory_mb(&bin, idx) {
                device.vram_gb = mb_to_gb(total);
                if device.vram_used_gb.is_none() {
                    device.vram_used_gb = mb_to_gb(used);
                }
            }
        }
        if devices.iter().all(|d| d.vram_gb.is_some()) {
            return;
        }
        if let Some(by_index) = query_nvidia_smi_q_memory_by_index(&bin) {
            for device in devices.iter_mut() {
                if device.vram_gb.is_some() {
                    continue;
                }
                let Some(idx) = device
                    .id
                    .strip_prefix("nvidia:")
                    .and_then(|s| s.parse::<u32>().ok())
                else {
                    continue;
                };
                if let Some((total, used)) = by_index.get(&idx).copied() {
                    device.vram_gb = mb_to_gb(total);
                    if device.vram_used_gb.is_none() {
                        device.vram_used_gb = mb_to_gb(used);
                    }
                }
            }
        }
        if devices.iter().all(|d| d.vram_gb.is_some()) {
            return;
        }
        let table = detect_nvidia_devices_from_smi_table(&bin);
        merge_nvidia_vram_from_table(devices, &table);
        if devices.iter().any(|d| d.vram_gb.is_some()) {
            return;
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn query_nvidia_index_memory_mb(bin: &str, index: u32) -> Option<(f32, f32)> {
    let output = configure_nvidia_smi_command(bin)
        .args([
            "-i",
            &index.to_string(),
            "--query-gpu=memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&output.stdout);
    let line = line.lines().next()?.trim();
    let parts = parse_csv_fields(line);
    let total = parse_nvidia_number(parts.first()?)?;
    let used = parts
        .get(1)
        .and_then(|p| parse_nvidia_number(p))
        .unwrap_or(0.0);
    Some((total, used))
}

/// Parse `nvidia-smi -q -d Memory` (or full `-q`) FB Memory Usage blocks.
#[cfg(not(target_os = "macos"))]
fn query_nvidia_smi_q_memory_by_index(bin: &str) -> Option<std::collections::HashMap<u32, (f32, f32)>> {
    let output = configure_nvidia_smi_command(bin)
        .args(["-q", "-d", "Memory"])
        .output()
        .ok()?;
    if !output.status.success() {
        // Some builds reject -d Memory; try full query.
        let output = configure_nvidia_smi_command(bin).arg("-q").output().ok()?;
        if !output.status.success() {
            return None;
        }
        return Some(parse_nvidia_smi_q_memory(&String::from_utf8_lossy(&output.stdout)));
    }
    Some(parse_nvidia_smi_q_memory(&String::from_utf8_lossy(&output.stdout)))
}

#[cfg(not(target_os = "macos"))]
fn parse_nvidia_smi_q_memory(stdout: &str) -> std::collections::HashMap<u32, (f32, f32)> {
    let mut map = std::collections::HashMap::new();
    let mut gpu_index: Option<u32> = None;
    let mut next_index = 0u32;
    let mut total_mb: Option<f32> = None;
    let mut used_mb: Option<f32> = None;
    let mut free_mb: Option<f32> = None;
    let mut in_fb = false;

    let flush = |map: &mut std::collections::HashMap<u32, (f32, f32)>,
                 gpu_index: &mut Option<u32>,
                 next_index: &mut u32,
                 total_mb: &mut Option<f32>,
                 used_mb: &mut Option<f32>,
                 free_mb: &mut Option<f32>| {
        if let Some(total) = *total_mb {
            let used = used_mb
                .or_else(|| free_mb.map(|free| (total - free).max(0.0)))
                .unwrap_or(0.0);
            let idx = gpu_index.unwrap_or(*next_index);
            map.insert(idx, (total, used));
            *next_index = (*next_index).saturating_add(1);
        }
        *gpu_index = None;
        *total_mb = None;
        *used_mb = None;
        *free_mb = None;
    };

    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("GPU ") {
            flush(
                &mut map,
                &mut gpu_index,
                &mut next_index,
                &mut total_mb,
                &mut used_mb,
                &mut free_mb,
            );
            in_fb = false;
            // GPU 00000000:01:00.0 — index is sequential appearance order.
            gpu_index = Some(next_index);
            continue;
        }
        if trimmed.starts_with("FB Memory Usage") {
            in_fb = true;
            continue;
        }
        if trimmed.starts_with("BAR1 Memory Usage")
            || trimmed.starts_with("Conf Compute Protected")
            || trimmed.starts_with("GPU Memory Usage")
        {
            in_fb = false;
            continue;
        }
        if !in_fb {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("Total") {
            let rest = rest.trim().trim_start_matches(':').trim();
            total_mb = parse_mib_token(rest);
        } else if let Some(rest) = trimmed.strip_prefix("Used") {
            let rest = rest.trim().trim_start_matches(':').trim();
            used_mb = parse_mib_token(rest);
        } else if let Some(rest) = trimmed.strip_prefix("Free") {
            let rest = rest.trim().trim_start_matches(':').trim();
            free_mb = parse_mib_token(rest);
        }
    }
    flush(
        &mut map,
        &mut gpu_index,
        &mut next_index,
        &mut total_mb,
        &mut used_mb,
        &mut free_mb,
    );
    map
}

/// Absolute `nvidia-smi` paths first (Windows PATH is often incomplete for tray agents).
fn nvidia_smi_bins() -> Vec<String> {
    #[cfg(windows)]
    {
        let mut bins = Vec::new();
        let system32 = std::env::var_os("SystemRoot")
            .map(|root| {
                std::path::PathBuf::from(root)
                    .join("System32")
                    .join("nvidia-smi.exe")
            })
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows\System32\nvidia-smi.exe"));
        bins.push(system32.to_string_lossy().into_owned());

        if let Some(pf) = std::env::var_os("ProgramFiles") {
            bins.push(
                std::path::PathBuf::from(pf)
                    .join("NVIDIA Corporation")
                    .join("NVSMI")
                    .join("nvidia-smi.exe")
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        if let Some(pf86) = std::env::var_os("ProgramFiles(x86)") {
            bins.push(
                std::path::PathBuf::from(pf86)
                    .join("NVIDIA Corporation")
                    .join("NVSMI")
                    .join("nvidia-smi.exe")
                    .to_string_lossy()
                    .into_owned(),
            );
        }
        bins.push("nvidia-smi".into());
        bins.push("nvidia-smi.exe".into());
        bins
    }
    #[cfg(unix)]
    {
        vec![
            "/usr/lib/wsl/lib/nvidia-smi".into(),
            "/usr/lib/nvidia/bin/nvidia-smi".into(),
            "/usr/bin/nvidia-smi".into(),
            "/usr/sbin/nvidia-smi".into(),
            "/usr/local/bin/nvidia-smi".into(),
            "/usr/local/cuda/bin/nvidia-smi".into(),
            "nvidia-smi".into(),
        ]
    }
    #[cfg(not(any(unix, windows)))]
    {
        vec!["nvidia-smi".into()]
    }
}

fn wsl_nvidia_lib_dir() -> Option<&'static str> {
    if std::path::Path::new("/usr/lib/wsl/lib").is_dir() {
        Some("/usr/lib/wsl/lib")
    } else {
        None
    }
}

/// Physical CUDA indices from `CUDA_VISIBLE_DEVICES` (worker pin).
/// Empty if unset, blank, or `-1` (hide all devices).
fn cuda_visible_physical_indices() -> Vec<u32> {
    let Ok(raw) = std::env::var("CUDA_VISIBLE_DEVICES") else {
        return Vec::new();
    };
    if raw.trim().is_empty() || raw.trim() == "-1" {
        return Vec::new();
    }
    raw.split(',')
        .filter_map(|part| part.trim().parse().ok())
        .collect()
}

/// Live free VRAM (GiB) for this process's pinned NVIDIA GPU(s).
///
/// Only queries when `CUDA_VISIBLE_DEVICES` pins real device indices.
/// Returns the **minimum** free across visible devices.
pub fn live_cuda_free_vram_gb() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        let _ = cuda_visible_physical_indices();
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        let wanted = cuda_visible_physical_indices();
        if wanted.is_empty() {
            return None;
        }
        let map = live_cuda_free_vram_by_index();
        wanted
            .iter()
            .filter_map(|idx| map.get(idx).copied())
            .reduce(f64::min)
    }
}

/// Live free VRAM (GiB) summed over this process's visible CUDA devices
/// (a layer-split pod spreads weights across all of them).
#[cfg_attr(test, allow(dead_code))]
pub fn live_cuda_free_vram_sum_gb() -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        let wanted = cuda_visible_physical_indices();
        if wanted.is_empty() {
            return None;
        }
        let map = live_cuda_free_vram_by_index();
        let free: Vec<f64> = wanted.iter().filter_map(|idx| map.get(idx).copied()).collect();
        if free.is_empty() {
            None
        } else {
            Some(free.iter().sum())
        }
    }
}

/// Live free VRAM (GiB) for every NVIDIA GPU nvidia-smi can see.
/// Used by the supervisor at placement time (no `CUDA_VISIBLE_DEVICES`).
///
/// Cached briefly so warm invoke / placement paths do not spawn nvidia-smi on
/// every call (often 50–300 ms each on Windows).
pub fn live_cuda_free_vram_by_index() -> std::collections::HashMap<u32, f64> {
    #[cfg(target_os = "macos")]
    {
        std::collections::HashMap::new()
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};
        const TTL: Duration = Duration::from_millis(1500);
        static CACHE: OnceLock<Mutex<Option<(Instant, std::collections::HashMap<u32, f64>)>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = cache.lock() {
            if let Some((at, map)) = guard.as_ref() {
                if at.elapsed() < TTL {
                    return map.clone();
                }
            }
        }
        let mut fresh = std::collections::HashMap::new();
        for bin in nvidia_smi_bins() {
            let map = live_cuda_free_all_from(&bin);
            if !map.is_empty() {
                fresh = map;
                break;
            }
        }
        if let Ok(mut guard) = cache.lock() {
            *guard = Some((Instant::now(), fresh.clone()));
        }
        fresh
    }
}

#[cfg(not(target_os = "macos"))]
fn live_cuda_free_all_from(bin: &str) -> std::collections::HashMap<u32, f64> {
    // Prefer total+used+free. On Windows WDDM, `memory.free` is often far below
    // `total - used` (fleet: DESKTOP-SJVL4OL RTX 5050 reported 2.3 GB free with
    // only ~2 GB used on an 8 GB card). Prefer the larger of the two.
    //
    // Some drivers (fleet: RTX PRO 4000 Blackwell) fail or return nothing when
    // `memory.free` is in the query while total/used still work — fall back.
    let with_free = query_nvidia_smi_free_map(bin, true);
    if !with_free.is_empty() {
        return with_free;
    }
    query_nvidia_smi_free_map(bin, false)
}

#[cfg(not(target_os = "macos"))]
fn query_nvidia_smi_free_map(
    bin: &str,
    include_free_field: bool,
) -> std::collections::HashMap<u32, f64> {
    let query = if include_free_field {
        "--query-gpu=index,memory.total,memory.used,memory.free"
    } else {
        "--query-gpu=index,memory.total,memory.used"
    };
    let Some(output) = configure_nvidia_smi_command(bin)
        .args([query, "--format=csv,noheader,nounits"])
        .output()
        .ok()
    else {
        return std::collections::HashMap::new();
    };
    if !output.status.success() {
        return std::collections::HashMap::new();
    }
    parse_nvidia_free_csv(&String::from_utf8_lossy(&output.stdout))
}

/// Parse `nvidia-smi --query-gpu=index,memory.total,memory.used[,memory.free]` CSV.
/// Free GiB is max(total-used, memory.free) when both are present.
#[cfg(not(target_os = "macos"))]
fn parse_nvidia_free_csv(stdout: &str) -> std::collections::HashMap<u32, f64> {
    let mut map = std::collections::HashMap::new();
    for line in stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let parts = parse_csv_fields(line);
        if parts.len() < 2 {
            continue;
        }
        let Ok(index) = parts[0].trim().parse::<u32>() else {
            continue;
        };
        let free_mb = if parts.len() >= 4 {
            parse_nvidia_number(&parts[3])
        } else {
            None
        };
        let total_mb = if parts.len() >= 3 {
            parse_nvidia_number(&parts[1])
        } else {
            None
        };
        let used_mb = if parts.len() >= 3 {
            parse_nvidia_number(&parts[2])
        } else {
            None
        };
        let derived_mb = match (total_mb, used_mb) {
            (Some(total), Some(used)) if total >= used => Some(total - used),
            _ => None,
        };
        let mb = match (derived_mb, free_mb) {
            (Some(derived), Some(free)) => derived.max(free),
            (Some(derived), None) => derived,
            (None, Some(free)) => free,
            (None, None) => continue,
        };
        map.insert(index, f64::from(mb) / 1024.0);
    }
    map
}

/// Live per-process GPU memory (MiB) keyed by `(gpu_index, pid)`.
/// Best-effort via `nvidia-smi --query-compute-apps` (often empty under Windows WDDM).
pub fn live_nvidia_process_vram_mb_by_gpu_pid() -> std::collections::HashMap<(u32, u32), u32> {
    #[cfg(target_os = "macos")]
    {
        std::collections::HashMap::new()
    }
    #[cfg(not(target_os = "macos"))]
    {
        for bin in nvidia_smi_bins() {
            let map = live_nvidia_compute_apps_from(&bin);
            if !map.is_empty() {
                return map;
            }
        }
        std::collections::HashMap::new()
    }
}

/// Vendor-merged per-process accelerator memory: `(vendor_gpu_index, pid) → MiB`.
/// NVIDIA indices are CUDA ordinals; AMD indices are `amd:N` ordinals.
/// `interest_pids` seeds Linux DRM scans (Windows PDH already returns all pids).
pub fn live_process_vram_mb_by_gpu_pid(
    interest_pids: &[u32],
) -> std::collections::HashMap<(u32, u32), u32> {
    process_accel_cache(interest_pids).0
}

/// Vendor-merged per-process accelerator util: `(vendor_gpu_index, pid) → SM/CU %`.
pub fn live_process_util_pct_by_gpu_pid(
    interest_pids: &[u32],
) -> std::collections::HashMap<(u32, u32), u8> {
    process_accel_cache(interest_pids).1
}

/// Cache nvidia-smi / rocm-smi / OS fallbacks for a few seconds so
/// `slot_statuses` does not pay a 1s pmon + PDH sample on every heartbeat.
fn process_accel_cache(
    interest_pids: &[u32],
) -> (
    std::collections::HashMap<(u32, u32), u32>,
    std::collections::HashMap<(u32, u32), u8>,
) {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};
    struct Cache {
        at: Instant,
        pids_key: Vec<u32>,
        vram: std::collections::HashMap<(u32, u32), u32>,
        util: std::collections::HashMap<(u32, u32), u8>,
    }
    static CACHE: Mutex<Option<Cache>> = Mutex::new(None);
    const TTL: Duration = Duration::from_secs(4);
    let mut pids_key: Vec<u32> = interest_pids.iter().copied().filter(|p| *p > 0).collect();
    pids_key.sort_unstable();
    pids_key.dedup();
    if let Ok(guard) = CACHE.lock() {
        if let Some(hit) = guard.as_ref() {
            if hit.at.elapsed() < TTL && hit.pids_key == pids_key {
                return (hit.vram.clone(), hit.util.clone());
            }
        }
    }
    let mut vram = live_nvidia_process_vram_mb_by_gpu_pid();
    for (key, mb) in live_amd_process_vram_mb_by_gpu_pid() {
        vram.entry(key)
            .and_modify(|v: &mut u32| *v = (*v).saturating_add(mb))
            .or_insert(mb);
    }
    // Windows WDDM / Linux Intel+AMD without vendor CLI / partial maps.
    process_accel::merge_fill_u32(
        &mut vram,
        process_accel::live_os_process_vram_mb_by_gpu_pid(&pids_key),
    );
    let mut util = live_nvidia_process_util_pct_by_gpu_pid();
    for (key, pct) in live_amd_process_util_pct_by_gpu_pid() {
        util.entry(key)
            .and_modify(|v: &mut u8| *v = (*v).max(pct))
            .or_insert(pct);
    }
    process_accel::merge_fill_util(
        &mut util,
        process_accel::live_os_process_util_pct_by_gpu_pid(&pids_key),
    );
    if let Ok(mut guard) = CACHE.lock() {
        *guard = Some(Cache {
            at: Instant::now(),
            pids_key,
            vram: vram.clone(),
            util: util.clone(),
        });
    }
    (vram, util)
}

/// AMD KFD process VRAM via `rocm-smi --showpids` (+ `--showpidgpus` when present).
pub fn live_amd_process_vram_mb_by_gpu_pid() -> std::collections::HashMap<(u32, u32), u32> {
    #[cfg(target_os = "macos")]
    {
        std::collections::HashMap::new()
    }
    #[cfg(not(target_os = "macos"))]
    {
        live_amd_process_samples().0
    }
}

/// AMD KFD CU occupancy % when `rocm-smi --showpids` reports it.
pub fn live_amd_process_util_pct_by_gpu_pid() -> std::collections::HashMap<(u32, u32), u8> {
    #[cfg(target_os = "macos")]
    {
        std::collections::HashMap::new()
    }
    #[cfg(not(target_os = "macos"))]
    {
        live_amd_process_samples().1
    }
}

#[cfg(not(target_os = "macos"))]
fn live_amd_process_samples(
) -> (
    std::collections::HashMap<(u32, u32), u32>,
    std::collections::HashMap<(u32, u32), u8>,
) {
    let Ok(output) = hide_console(&mut Command::new("rocm-smi"))
        .args(["--showpids"])
        .output()
    else {
        return Default::default();
    };
    if !output.status.success() {
        return Default::default();
    }
    let pid_gpus = live_amd_pid_gpus();
    parse_rocm_showpids(
        &String::from_utf8_lossy(&output.stdout),
        &pid_gpus,
    )
}

/// Map PID → DRM/GPU indices from `rocm-smi --showpidgpus`.
#[cfg(not(target_os = "macos"))]
fn live_amd_pid_gpus() -> std::collections::HashMap<u32, Vec<u32>> {
    let Ok(output) = hide_console(&mut Command::new("rocm-smi"))
        .args(["--showpidgpus"])
        .output()
    else {
        return std::collections::HashMap::new();
    };
    if !output.status.success() {
        return std::collections::HashMap::new();
    }
    parse_rocm_showpidgpus(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_rocm_showpidgpus(stdout: &str) -> std::collections::HashMap<u32, Vec<u32>> {
    let mut map = std::collections::HashMap::new();
    let mut current_pid: Option<u32> = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("PID ") {
            // "PID 1168514 is using 1 DRM device(s):"
            let pid = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u32>().ok());
            current_pid = pid;
            if let Some(pid) = pid {
                map.entry(pid).or_insert_with(Vec::new);
            }
            continue;
        }
        if let Some(pid) = current_pid {
            // Following lines are DRM indices ("0", "1") until the next PID.
            if let Ok(idx) = trimmed.parse::<u32>() {
                map.entry(pid).or_default().push(idx);
            } else if trimmed.starts_with('=') || trimmed.is_empty() {
                current_pid = None;
            }
        }
    }
    map
}

/// Parse `rocm-smi --showpids` table rows into VRAM MiB + CU occupancy %.
#[cfg(any(test, not(target_os = "macos")))]
fn parse_rocm_showpids(
    stdout: &str,
    pid_gpus: &std::collections::HashMap<u32, Vec<u32>>,
) -> (
    std::collections::HashMap<(u32, u32), u32>,
    std::collections::HashMap<(u32, u32), u8>,
) {
    let mut vram = std::collections::HashMap::new();
    let mut util = std::collections::HashMap::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('=') || trimmed.starts_with("KFD") {
            continue;
        }
        if trimmed.to_ascii_lowercase().starts_with("pid ")
            && trimmed.to_ascii_lowercase().contains("process")
        {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        // PID PROCESS GPU(s) VRAM_USED SDMA_USED CU_OCCUPANCY
        if parts.len() < 4 {
            continue;
        }
        let Ok(pid) = parts[0].parse::<u32>() else {
            continue;
        };
        if pid == 0 {
            continue;
        }
        // VRAM USED is usually bytes; tolerate MiB if the value is already small.
        let Ok(vram_raw) = parts[3].parse::<u64>() else {
            continue;
        };
        let mb = if vram_raw >= 1024 * 1024 {
            ((vram_raw + 512 * 1024) / (1024 * 1024)) as u32
        } else {
            vram_raw as u32
        };
        let cu = parts
            .get(5)
            .and_then(|s| parse_util_pct(s))
            .or_else(|| parts.get(4).and_then(|s| parse_util_pct(s)));
        let gpus = pid_gpus.get(&pid).cloned().unwrap_or_else(|| {
            // Fall back to GPU(s) column when showpidgpus is empty.
            parts
                .get(2)
                .map(|s| {
                    s.split(',')
                        .filter_map(|tok| tok.trim().parse::<u32>().ok())
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        });
        let targets = if gpus.is_empty() { vec![0_u32] } else { gpus };
        let share = if targets.is_empty() {
            0
        } else {
            mb / (targets.len() as u32).max(1)
        };
        for (i, gpu) in targets.iter().copied().enumerate() {
            // Remainder bytes go to the first GPU so we do not lose MiB to rounding.
            let piece = if i == 0 {
                share + mb.saturating_sub(share.saturating_mul(targets.len() as u32))
            } else {
                share
            };
            if piece > 0 {
                let key = (gpu, pid);
                *vram.entry(key).or_insert(0_u32) =
                    vram.get(&key).copied().unwrap_or(0_u32).saturating_add(piece);
            }
            if let Some(pct) = cu {
                util.insert((gpu, pid), pct);
            }
        }
    }
    (vram, util)
}

/// NVIDIA per-process SM util via `nvidia-smi pmon -c 1` (Linux; often empty on WDDM).
pub fn live_nvidia_process_util_pct_by_gpu_pid() -> std::collections::HashMap<(u32, u32), u8> {
    #[cfg(target_os = "macos")]
    {
        std::collections::HashMap::new()
    }
    #[cfg(not(target_os = "macos"))]
    {
        for bin in nvidia_smi_bins() {
            let map = live_nvidia_pmon_util_from(&bin);
            if !map.is_empty() {
                return map;
            }
        }
        std::collections::HashMap::new()
    }
}

#[cfg(not(target_os = "macos"))]
fn live_nvidia_pmon_util_from(bin: &str) -> std::collections::HashMap<(u32, u32), u8> {
    // -c 1: one sample. Prefer -d 1 (required by many drivers). Cached by process_accel_cache.
    let Some(output) = configure_nvidia_smi_command(bin)
        .args(["pmon", "-c", "1", "-d", "1"])
        .output()
        .ok()
    else {
        return std::collections::HashMap::new();
    };
    if !output.status.success() {
        return std::collections::HashMap::new();
    }
    parse_nvidia_pmon_util(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_nvidia_pmon_util(stdout: &str) -> std::collections::HashMap<(u32, u32), u8> {
    let mut map = std::collections::HashMap::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        // gpu pid type sm mem enc dec [jpg ofa fb ...] command
        if parts.len() < 5 {
            continue;
        }
        let Ok(gpu) = parts[0].parse::<u32>() else {
            continue;
        };
        let Ok(pid) = parts[1].parse::<u32>() else {
            continue;
        };
        if pid == 0 {
            continue;
        }
        let Some(sm) = parse_util_pct(parts[3]) else {
            continue;
        };
        map.entry((gpu, pid))
            .and_modify(|v: &mut u8| *v = (*v).max(sm))
            .or_insert(sm);
    }
    map
}

#[cfg(not(target_os = "macos"))]
fn live_nvidia_compute_apps_from(bin: &str) -> std::collections::HashMap<(u32, u32), u32> {
    let uuid_to_index = nvidia_uuid_to_index(bin);
    let Some(output) = configure_nvidia_smi_command(bin)
        .args([
            "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
    else {
        return std::collections::HashMap::new();
    };
    if !output.status.success() {
        // Older / WDDM drivers may reject gpu_uuid — fall back to pid-only rows
        // (attributed to GPU 0 when we cannot map).
        return live_nvidia_compute_apps_pid_only(bin);
    }
    let parsed = parse_nvidia_compute_apps_csv(
        &String::from_utf8_lossy(&output.stdout),
        &uuid_to_index,
    );
    if parsed.is_empty() {
        return live_nvidia_compute_apps_pid_only(bin);
    }
    parsed
}

#[cfg(not(target_os = "macos"))]
fn live_nvidia_compute_apps_pid_only(bin: &str) -> std::collections::HashMap<(u32, u32), u32> {
    let Some(output) = configure_nvidia_smi_command(bin)
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()
    else {
        return std::collections::HashMap::new();
    };
    if !output.status.success() {
        return std::collections::HashMap::new();
    }
    let mut map = std::collections::HashMap::new();
    for line in String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let parts = parse_csv_fields(line);
        if parts.len() < 2 {
            continue;
        }
        let Ok(pid) = parts[0].trim().parse::<u32>() else {
            continue;
        };
        let Some(mb) = parse_nvidia_number(&parts[1]).map(|v| v.round().max(0.0) as u32) else {
            continue;
        };
        if pid == 0 || mb == 0 {
            continue;
        }
        // No GPU index available — fold onto GPU 0 so single-card boxes still report.
        let key = (0_u32, pid);
        *map.entry(key).or_insert(0_u32) =
            map.get(&key).copied().unwrap_or(0_u32).saturating_add(mb);
    }
    map
}

#[cfg(not(target_os = "macos"))]
fn nvidia_uuid_to_index(bin: &str) -> std::collections::HashMap<String, u32> {
    let Some(output) = configure_nvidia_smi_command(bin)
        .args(["--query-gpu=index,uuid", "--format=csv,noheader"])
        .output()
        .ok()
    else {
        return std::collections::HashMap::new();
    };
    if !output.status.success() {
        return std::collections::HashMap::new();
    }
    let mut map = std::collections::HashMap::new();
    for line in String::from_utf8_lossy(&output.stdout)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let parts = parse_csv_fields(line);
        if parts.len() < 2 {
            continue;
        }
        let Ok(index) = parts[0].trim().parse::<u32>() else {
            continue;
        };
        let uuid = parts[1].trim().to_string();
        if !uuid.is_empty() {
            map.insert(uuid, index);
        }
    }
    map
}

#[cfg(not(target_os = "macos"))]
fn parse_nvidia_compute_apps_csv(
    stdout: &str,
    uuid_to_index: &std::collections::HashMap<String, u32>,
) -> std::collections::HashMap<(u32, u32), u32> {
    let mut map = std::collections::HashMap::new();
    for line in stdout.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts = parse_csv_fields(line);
        if parts.len() < 3 {
            continue;
        }
        let uuid = parts[0].trim();
        let Ok(pid) = parts[1].trim().parse::<u32>() else {
            continue;
        };
        let Some(mb) = parse_nvidia_number(&parts[2]).map(|v| v.round().max(0.0) as u32) else {
            continue;
        };
        if pid == 0 || mb == 0 {
            continue;
        }
        let gpu_index = uuid_to_index.get(uuid).copied().unwrap_or(0);
        let key = (gpu_index, pid);
        *map.entry(key).or_insert(0_u32) =
            map.get(&key).copied().unwrap_or(0_u32).saturating_add(mb);
    }
    map
}

/// NVIDIA compute capability as major*10+minor (Ampere 8.0 → 80, Turing 7.5 → 75).
/// Uses the process's pinned `CUDA_VISIBLE_DEVICES` GPU(s); `None` if unset or unknown.
pub fn live_cuda_compute_cap() -> Option<u32> {
    #[cfg(target_os = "macos")]
    {
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        static CACHED: OnceLock<Option<u32>> = OnceLock::new();
        *CACHED.get_or_init(|| {
            let wanted = cuda_visible_physical_indices();
            if wanted.is_empty() {
                return None;
            }
            for bin in nvidia_smi_bins() {
                if let Some(cap) = live_cuda_compute_cap_from(&bin, &wanted) {
                    return Some(cap);
                }
            }
            None
        })
    }
}

#[cfg(not(target_os = "macos"))]
fn live_cuda_compute_cap_from(bin: &str, wanted: &[u32]) -> Option<u32> {
    let output = configure_nvidia_smi_command(bin)
        .args(["--query-gpu=index,compute_cap", "--format=csv,noheader"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut min_cap: Option<u32> = None;
    for line in stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let parts = parse_csv_fields(line);
        if parts.len() < 2 {
            continue;
        }
        let Ok(index) = parts[0].trim().parse::<u32>() else {
            continue;
        };
        if !wanted.contains(&index) {
            continue;
        }
        let Some(cap) = parse_compute_cap(parts[1].trim()) else {
            continue;
        };
        min_cap = Some(match min_cap {
            None => cap,
            Some(prev) => prev.min(cap),
        });
    }
    min_cap
}

#[cfg(any(test, not(target_os = "macos")))]
pub(crate) fn parse_compute_cap(raw: &str) -> Option<u32> {
    let s = raw.trim();
    let mut parts = s.split('.');
    let major: u32 = parts.next()?.parse().ok()?;
    let minor: u32 = parts.next().unwrap_or("0").chars().next()?.to_digit(10)?;
    Some(major.saturating_mul(10).saturating_add(minor))
}

/// Turing / Pascal / Maxwell consumer and datacenter names. Ampere+ is false.
pub fn nvidia_name_is_pre_ampere(name: &str) -> bool {
    let n = name.to_ascii_lowercase().replace('-', " ");
    if n.contains("gtx") {
        return true;
    }
    if n.contains("rtx 20") || n.contains("rtx20") {
        return true;
    }
    if n.contains("titan rtx") || n.contains("titan x") || n.contains("titan v") {
        return true;
    }
    if n.contains("tesla t4")
        || n.contains("tesla p")
        || n.contains("tesla k")
        || n.contains("tesla m")
    {
        return true;
    }
    // RTX Axxxx / RTX Ada are Ampere+; un-prefixed "Quadro RTX 4000" is Turing.
    if n.contains("rtx a") || n.contains("rtx ada") {
        return false;
    }
    if n.contains("quadro rtx") {
        return true;
    }
    n.contains("quadro t")
        || n.contains("quadro p")
        || n.contains("quadro k")
        || n.contains("quadro m")
}

/// Live free VRAM (GiB) for an AMD GPU via `rocm-smi`. `gpu_index` is the
/// `amd:N` id; `None` uses the smallest free across cards.
pub fn live_rocm_free_vram_gb(gpu_index: Option<usize>) -> Option<f64> {
    #[cfg(target_os = "macos")]
    {
        let _ = gpu_index;
        None
    }
    #[cfg(not(target_os = "macos"))]
    {
        let output = hide_console(&mut Command::new("rocm-smi"))
            .args(["--showmeminfo", "vram"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let free = parse_amd_vram_free_gib(&String::from_utf8_lossy(&output.stdout));
        if let Some(index) = gpu_index {
            return free.get(&index).copied();
        }
        free.values().copied().reduce(f64::min)
    }
}

/// Live free Metal budget (GiB) from unified memory. None off macOS.
///
/// Do **not** use `vm_stat` free pages here. Metal weights live in the same
/// RAM those pages measure, so a 64 GB M1 Max with a model loaded reports ~5 GB
/// "free" while llama.cpp still sees ~52 GB. That made us evict every resident
/// on every model switch.
pub fn live_metal_free_vram_gb() -> Option<f64> {
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
    #[cfg(target_os = "macos")]
    {
        let ram = detect_ram_gb()?;
        Some(f64::from(apple_usable_gpu_gb(ram)))
    }
}

fn configure_nvidia_smi_command(bin: &str) -> Command {
    let mut cmd = Command::new(bin);
    hide_console(&mut cmd);
    if let Some(wsl_lib) = wsl_nvidia_lib_dir() {
        let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let path = if existing.is_empty() {
            wsl_lib.to_string()
        } else if existing.split(':').any(|part| part == wsl_lib) {
            existing
        } else {
            format!("{wsl_lib}:{existing}")
        };
        cmd.env("LD_LIBRARY_PATH", path);
    }
    cmd
}

#[cfg(not(target_os = "macos"))]
fn detect_nvidia_devices_from_procfs() -> Vec<ComputeDevice> {
    #[cfg(not(unix))]
    {
        return Vec::new();
    }
    #[cfg(unix)]
    {
        let root = std::path::Path::new("/proc/driver/nvidia/gpus");
        let Ok(entries) = std::fs::read_dir(root) else {
            return Vec::new();
        };

        let mut devices = Vec::new();
        for (index, entry) in entries.flatten().enumerate() {
            let info_path = entry.path().join("information");
            let Ok(raw) = std::fs::read_to_string(info_path) else {
                continue;
            };
            let mut name = None;
            for line in raw.lines() {
                if let Some(rest) = line.strip_prefix("Model:") {
                    let trimmed = rest.trim();
                    if !trimmed.is_empty() {
                        name = Some(trimmed.to_string());
                    }
                }
            }
            let Some(name) = name else { continue };
            devices.push(ComputeDevice {
                id: format!("nvidia:{index}"),
                kind: "discrete".to_string(),
                name,
                vram_gb: None,
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            });
        }

        devices
    }
}

#[cfg(not(target_os = "macos"))]
fn detect_nvidia_devices_from(bin: &str) -> Vec<ComputeDevice> {
    // Progressive queries: optional fields (util / used) must not nuke VRAM detect
    // when a driver answers [N/A] or rejects the wide query (fleet: RTX PRO Blackwell
    // fell through to procfs → soft 1 GB slots while the card was empty).
    const QUERIES: &[&[&str]] = &[
        &[
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        &[
            "--query-gpu=index,name,memory.total,memory.used",
            "--format=csv,noheader,nounits",
        ],
        &[
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        &["--query-gpu=index,name", "--format=csv,noheader,nounits"],
    ];

    let mut best_without_vram = Vec::new();
    for args in QUERIES {
        let devices = query_nvidia_devices_csv(bin, args);
        if devices.is_empty() {
            continue;
        }
        if devices.iter().any(|d| d.vram_gb.is_some()) {
            return devices;
        }
        if best_without_vram.is_empty() {
            best_without_vram = devices;
        }
    }
    // Name-only CSV must not skip the human table — that is often where memory
    // still appears when --query-gpu=memory.total fails (Blackwell / WDDM).
    let table = detect_nvidia_devices_from_smi_table(bin);
    if !best_without_vram.is_empty() {
        merge_nvidia_vram_from_table(&mut best_without_vram, &table);
        return best_without_vram;
    }
    table
}

/// Copy measured VRAM from table rows onto CSV name-only devices by index.
#[cfg(not(target_os = "macos"))]
fn merge_nvidia_vram_from_table(devices: &mut [ComputeDevice], table: &[ComputeDevice]) {
    for device in devices.iter_mut() {
        if device.vram_gb.is_some() {
            continue;
        }
        let Some(idx) = device
            .id
            .strip_prefix("nvidia:")
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        let Some(src) = table.iter().find(|d| {
            d.id.strip_prefix("nvidia:")
                .and_then(|s| s.parse::<u32>().ok())
                == Some(idx)
        }) else {
            continue;
        };
        if let Some(vram) = src.vram_gb {
            device.vram_gb = Some(vram);
            if device.vram_used_gb.is_none() {
                device.vram_used_gb = src.vram_used_gb;
            }
            if device.name.is_empty() || device.name.eq_ignore_ascii_case("[N/A]") {
                device.name = src.name.clone();
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
fn query_nvidia_devices_csv(bin: &str, args: &[&str]) -> Vec<ComputeDevice> {
    let Some(output) = configure_nvidia_smi_command(bin).args(args).output().ok() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    parse_nvidia_detect_csv(&String::from_utf8_lossy(&output.stdout))
}

/// Parse `nvidia-smi --query-gpu=index,name[,memory.total[,memory.used[,utilization.gpu]]]`.
/// Keeps the row when optional cells are `[N/A]` or omitted.
#[cfg(not(target_os = "macos"))]
fn parse_nvidia_detect_csv(stdout: &str) -> Vec<ComputeDevice> {
    let mut devices = Vec::new();
    for line in stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
    {
        let parts = parse_csv_fields(line);
        if parts.len() < 2 {
            continue;
        }
        let index = parts[0].trim();
        if index.parse::<u32>().is_err() {
            continue;
        }
        let name = parts[1].trim();
        if name.is_empty() || name.eq_ignore_ascii_case("[N/A]") {
            continue;
        }
        devices.push(ComputeDevice {
            id: format!("nvidia:{index}"),
            kind: "discrete".to_string(),
            name: name.to_string(),
            vram_gb: parts
                .get(2)
                .and_then(|p| parse_nvidia_number(p))
                .and_then(mb_to_gb),
            vram_used_gb: parts
                .get(3)
                .and_then(|p| parse_nvidia_number(p))
                .and_then(mb_to_gb),
            util_pct: parts.get(4).and_then(|p| parse_util_pct(p)),
            enabled: true,
        });
    }
    devices
}

/// Last-resort: parse the human `nvidia-smi` table (`MiB / MiB` memory column).
#[cfg(not(target_os = "macos"))]
fn detect_nvidia_devices_from_smi_table(bin: &str) -> Vec<ComputeDevice> {
    let Some(output) = configure_nvidia_smi_command(bin).output().ok() else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    parse_nvidia_smi_table(&String::from_utf8_lossy(&output.stdout))
}

#[cfg(not(target_os = "macos"))]
fn parse_nvidia_smi_table(stdout: &str) -> Vec<ComputeDevice> {
    // Human table splits name and memory across two `|` rows:
    //   | 0  NVIDIA RTX … | Bus-Id | …
    //   | 30%  42C …      | 1024MiB / 24576MiB | …
    let mut devices = Vec::new();
    let mut pending_name: Option<String> = None;
    let mut index: u32 = 0;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('|') {
            continue;
        }
        if let Some(name) = parse_smi_table_gpu_name(trimmed) {
            pending_name = Some(name);
            continue;
        }
        let Some((used_mb, total_mb)) = parse_smi_table_memory_mib(trimmed) else {
            continue;
        };
        let name = pending_name
            .take()
            .unwrap_or_else(|| format!("NVIDIA GPU {index}"));
        devices.push(ComputeDevice {
            id: format!("nvidia:{index}"),
            kind: "discrete".to_string(),
            name,
            vram_gb: mb_to_gb(total_mb),
            vram_used_gb: mb_to_gb(used_mb),
            util_pct: None,
            enabled: true,
        });
        index = index.saturating_add(1);
    }
    devices
}

#[cfg(not(target_os = "macos"))]
fn parse_smi_table_memory_mib(line: &str) -> Option<(f32, f32)> {
    // Prefer "usedMiB / totalMiB".
    for chunk in line.split('|') {
        let c = chunk.trim();
        if !c.contains('/') || !c.to_ascii_lowercase().contains("mib") {
            continue;
        }
        let parts: Vec<&str> = c.split('/').map(str::trim).collect();
        if parts.len() != 2 {
            continue;
        }
        let used = parse_mib_token(parts[0])?;
        let total = parse_mib_token(parts[1])?;
        if total > 0.0 {
            return Some((used, total));
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn parse_mib_token(raw: &str) -> Option<f32> {
    let s = raw
        .trim()
        .trim_end_matches(|c: char| c.is_ascii_alphabetic() || c == ' ')
        .trim();
    parse_nvidia_number(s)
}

#[cfg(not(target_os = "macos"))]
fn parse_smi_table_gpu_name(line: &str) -> Option<String> {
    let parts: Vec<&str> = line.split('|').map(str::trim).collect();
    // Typical: | GPU  Name | ... |  OR  | 0  NVIDIA GeForce ... |
    for part in parts {
        let lower = part.to_ascii_lowercase();
        if lower.contains("nvidia") || lower.contains("tesla") || lower.contains("quadro") {
            // Strip leading index.
            let mut tokens = part.split_whitespace();
            let first = tokens.next()?;
            let name = if first.chars().all(|c| c.is_ascii_digit()) {
                tokens.collect::<Vec<_>>().join(" ")
            } else {
                part.to_string()
            };
            let name = name.trim();
            if !name.is_empty() {
                return Some(name.to_string());
            }
        }
    }
    None
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;

    for ch in line.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                fields.push(current.trim().to_string());
                current.clear();
            }
            _ => current.push(ch),
        }
    }

    fields.push(current.trim().to_string());
    fields
}

#[cfg(not(target_os = "macos"))]
fn parse_nvidia_number(raw: &str) -> Option<f32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("[N/A]") {
        return None;
    }
    trimmed.parse::<f32>().ok()
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_util_pct(raw: &str) -> Option<u8> {
    let trimmed = raw.trim().trim_end_matches('%').trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("[N/A]") {
        return None;
    }
    trimmed
        .parse::<f32>()
        .ok()
        .map(|v| v.round().clamp(0.0, 100.0) as u8)
}

#[cfg(not(target_os = "macos"))]
fn detect_amd_devices() -> Vec<ComputeDevice> {
    let Ok(output) = hide_console(&mut Command::new("rocm-smi"))
        .args(["--showproductname"])
        .output()
    else {
        return Vec::new();
    };

    if !output.status.success() {
        return Vec::new();
    }

    parse_amd_devices_from_rocm(
        &String::from_utf8_lossy(&output.stdout),
        &detect_amd_vram_by_index(),
        &detect_amd_util_by_index(),
    )
}

#[cfg(any(test, not(target_os = "macos")))]
#[derive(Default)]
struct AmdGpuDraft {
    series: Option<String>,
    model: Option<String>,
}

/// Group rocm-smi `--showproductname` by GPU[N]. Card series and card model are
/// two lines for the same device: treating each line as a GPU duplicated the
/// 7900 XTX as both "RX 7900 XTX" and "0x744c".
#[cfg(any(test, not(target_os = "macos")))]
fn parse_amd_devices_from_rocm(
    product_stdout: &str,
    vram_by_index: &std::collections::HashMap<usize, u32>,
    util_by_index: &std::collections::HashMap<usize, u8>,
) -> Vec<ComputeDevice> {
    use std::collections::BTreeMap;

    let mut by_index: BTreeMap<usize, AmdGpuDraft> = BTreeMap::new();
    for line in product_stdout.lines() {
        let Some(index) = parse_rocm_gpu_index(line) else {
            continue;
        };
        let lower = line.to_ascii_lowercase();
        let value = parse_rocm_field_value(line);
        let entry = by_index.entry(index).or_default();
        if lower.contains("card series") || lower.contains("device name") {
            if let Some(value) = value {
                entry.series = Some(value);
            }
        } else if lower.contains("card model") {
            if let Some(value) = value {
                entry.model = Some(value);
            }
        }
    }

    by_index
        .into_iter()
        .map(|(index, draft)| {
            let raw_name = amd_display_name(draft.series.as_deref(), draft.model.as_deref())
                .unwrap_or_else(|| format!("GPU {index}"));
            let name = if raw_name.to_ascii_lowercase().starts_with("amd") {
                raw_name
            } else {
                format!("AMD {raw_name}")
            };
            let integrated = is_integrated_pci_name(&name);
            ComputeDevice {
                id: format!("amd:{index}"),
                kind: if integrated {
                    "integrated".to_string()
                } else {
                    "discrete".to_string()
                },
                name,
                vram_gb: vram_by_index.get(&index).copied(),
                vram_used_gb: None,
                util_pct: util_by_index.get(&index).copied(),
                enabled: !integrated,
            }
        })
        .collect()
}

#[cfg(any(test, not(target_os = "macos")))]
fn amd_display_name(series: Option<&str>, model: Option<&str>) -> Option<String> {
    let series = series.map(str::trim).filter(|v| !v.is_empty());
    let model = model.map(str::trim).filter(|v| !v.is_empty());
    match (series, model) {
        (Some(series), _) if !looks_like_pci_id(series) => Some(series.to_string()),
        (_, Some(model)) if !looks_like_pci_id(model) => Some(model.to_string()),
        (Some(series), _) => Some(series.to_string()),
        (_, Some(model)) => Some(model.to_string()),
        _ => None,
    }
}

#[cfg(any(test, not(target_os = "macos")))]
fn looks_like_pci_id(raw: &str) -> bool {
    let hex = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or(raw.trim());
    (4..=6).contains(&hex.len()) && hex.chars().all(|c| c.is_ascii_hexdigit())
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_rocm_gpu_index(line: &str) -> Option<usize> {
    let start = line.find("GPU[")?;
    let rest = &line[start + 4..];
    let end = rest.find(']')?;
    rest[..end].trim().parse().ok()
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_rocm_field_value(line: &str) -> Option<String> {
    line.rsplit_once(':')
        .map(|(_, value)| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[cfg(not(target_os = "macos"))]
fn detect_amd_util_by_index() -> std::collections::HashMap<usize, u8> {
    let Ok(output) = hide_console(&mut Command::new("rocm-smi"))
        .args(["--showuse"])
        .output()
    else {
        return std::collections::HashMap::new();
    };

    if !output.status.success() {
        return std::collections::HashMap::new();
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut out = std::collections::HashMap::new();

    for line in stdout.lines() {
        let lower = line.to_ascii_lowercase();
        if !(lower.contains("gpu use") || lower.contains("gpu utilization")) {
            continue;
        }
        let index = parse_rocm_gpu_index(line);
        let pct = line.split(':').last().and_then(parse_util_pct);
        if let (Some(index), Some(pct)) = (index, pct) {
            out.insert(index, pct);
        }
    }

    out
}

#[cfg(not(target_os = "macos"))]
fn detect_integrated_pci_devices(existing: &[ComputeDevice]) -> Vec<ComputeDevice> {
    #[cfg(windows)]
    {
        return detect_integrated_windows_devices(existing);
    }
    #[cfg(unix)]
    {
        return detect_integrated_linux_pci_devices(existing);
    }
    #[cfg(not(any(unix, windows)))]
    {
        Vec::new()
    }
}

/// Discrete AMD / Intel Arc when vendor tools are absent (Linux lspci / Windows CIM).
#[cfg(not(target_os = "macos"))]
fn detect_pci_vulkan_discrete_devices(existing: &[ComputeDevice]) -> Vec<ComputeDevice> {
    #[cfg(unix)]
    {
        return detect_pci_vulkan_discrete_linux(existing);
    }
    #[cfg(windows)]
    {
        return detect_pci_vulkan_discrete_windows(existing);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = existing;
        Vec::new()
    }
}

#[cfg(windows)]
fn detect_pci_vulkan_discrete_windows(existing: &[ComputeDevice]) -> Vec<ComputeDevice> {
    let output = powershell_hidden(&[
        "-Command",
        "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
    ])
    .output();

    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    let known_names: HashSet<String> = existing
        .iter()
        .map(|d| d.name.to_ascii_lowercase())
        .collect();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut amd_i = 0usize;
    let mut intel_i = 0usize;
    stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .filter_map(|raw| {
            if known_names.contains(&raw.to_ascii_lowercase()) {
                return None;
            }
            if is_integrated_pci_name(raw) || !is_discrete_vulkan_pci_name(raw) {
                return None;
            }
            let lower = raw.to_ascii_lowercase();
            let (id, name) = if lower.contains("intel") || lower.contains("arc") {
                let id = format!("pci-intel:{intel_i}");
                intel_i += 1;
                (id, raw.to_string())
            } else {
                let id = format!("pci-amd:{amd_i}");
                amd_i += 1;
                (id, raw.to_string())
            };
            Some(ComputeDevice {
                id,
                kind: "discrete".to_string(),
                name,
                vram_gb: None,
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            })
        })
        .collect()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn detect_pci_vulkan_discrete_linux(existing: &[ComputeDevice]) -> Vec<ComputeDevice> {
    let output = match Command::new("lspci").output() {
        Ok(output) if output.status.success() => output,
        _ => return Vec::new(),
    };

    let known_names: HashSet<String> = existing
        .iter()
        .map(|d| d.name.to_ascii_lowercase())
        .collect();
    let has_rocm_amd = existing.iter().any(|d| d.id.starts_with("amd:"));

    let stdout = String::from_utf8_lossy(&output.stdout);
    let raw_names: Vec<String> = stdout
        .lines()
        .filter_map(|line| {
            let lower = line.to_ascii_lowercase();
            if !(lower.contains("vga compatible controller")
                || lower.contains("3d controller")
                || lower.contains("display controller"))
            {
                return None;
            }
            let name = line
                .split_once(':')
                .map(|(_, rest)| rest.trim())
                .filter(|value| !value.is_empty())?;
            if name.eq_ignore_ascii_case("device") {
                return None;
            }
            Some(name.to_string())
        })
        .collect();

    let names = dedupe_pci_gpu_names(raw_names);
    let mut amd_i = 0usize;
    let mut intel_i = 0usize;
    names
        .into_iter()
        .filter_map(|raw| {
            if is_integrated_pci_name(&raw) || !is_discrete_vulkan_pci_name(&raw) {
                return None;
            }
            let name = clean_pci_gpu_name(&raw);
            if known_names.contains(&name.to_ascii_lowercase()) {
                return None;
            }
            let lower = raw.to_ascii_lowercase();
            let (id, kind_name) = if lower.contains("intel") || lower.contains("arc") {
                let id = format!("pci-intel:{intel_i}");
                intel_i += 1;
                (id, name)
            } else {
                // rocm-smi already enumerated AMD GPUs: skip lspci duplicates.
                if has_rocm_amd {
                    return None;
                }
                let id = format!("pci-amd:{amd_i}");
                amd_i += 1;
                (id, name)
            };
            Some(ComputeDevice {
                id,
                kind: "discrete".to_string(),
                name: kind_name,
                vram_gb: None,
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            })
        })
        .collect()
}

#[cfg(any(test, not(target_os = "macos")))]
fn is_discrete_vulkan_pci_name(raw: &str) -> bool {
    let lower = raw.to_ascii_lowercase();
    if lower.contains("nvidia")
        || lower.contains("geforce")
        || lower.contains("quadro")
        || lower.contains("tesla")
    {
        return false;
    }
    lower.contains("amd")
        || lower.contains("radeon")
        || lower.contains("advanced micro devices")
        || lower.contains("arc")
}

#[cfg(all(unix, not(target_os = "macos")))]
fn detect_integrated_linux_pci_devices(existing: &[ComputeDevice]) -> Vec<ComputeDevice> {
    let output = match Command::new("lspci").output() {
        Ok(output) if output.status.success() => output,
        _ => return Vec::new(),
    };

    let known_names: HashSet<String> = existing
        .iter()
        .map(|d| d.name.to_ascii_lowercase())
        .collect();
    let has_rocm_amd = existing.iter().any(|d| d.id.starts_with("amd:"));

    let stdout = String::from_utf8_lossy(&output.stdout);
    let raw_names: Vec<String> = stdout
        .lines()
        .filter_map(|line| {
            let lower = line.to_ascii_lowercase();
            if !(lower.contains("vga compatible controller")
                || lower.contains("3d controller")
                || lower.contains("display controller"))
            {
                return None;
            }
            let name = line
                .split_once(':')
                .map(|(_, rest)| rest.trim())
                .filter(|value| !value.is_empty())?;
            if name.eq_ignore_ascii_case("device") {
                return None;
            }
            Some(name.to_string())
        })
        .collect();

    let names = dedupe_pci_gpu_names(raw_names);
    names
        .into_iter()
        .enumerate()
        .filter_map(|(index, raw)| {
            let name = clean_pci_gpu_name(&raw);
            if known_names.contains(&name.to_ascii_lowercase()) {
                return None;
            }
            if !is_integrated_pci_name(&raw) {
                return None;
            }
            let lower = raw.to_ascii_lowercase();
            if has_rocm_amd
                && (lower.contains("amd")
                    || lower.contains("radeon")
                    || lower.contains("advanced micro devices"))
            {
                return None;
            }
            Some(ComputeDevice {
                id: format!("pci:{index}"),
                kind: "integrated".to_string(),
                name,
                vram_gb: None,
                vram_used_gb: None,
                util_pct: None,
                enabled: false,
            })
        })
        .collect()
}

#[cfg(windows)]
fn detect_integrated_windows_devices(existing: &[ComputeDevice]) -> Vec<ComputeDevice> {
    // Name + AdapterRAM (bytes). Shared iGPU memory is often under-reported; still
    // better than leaving the dashboard at "Not detected" when CIM has a figure.
    let output = powershell_hidden(&[
        "-Command",
        "Get-CimInstance Win32_VideoController | Select-Object Name, AdapterRAM | ConvertTo-Csv -NoTypeInformation",
    ])
    .output();

    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }

    let known_names: HashSet<String> = existing
        .iter()
        .map(|d| d.name.to_ascii_lowercase())
        .collect();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut out = Vec::new();
    // Index every video controller row (including discrete) so pci:N stays stable
    // when NVIDIA/AMD discrete already appear earlier in the CIM list.
    let mut controller_index = 0usize;
    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() || line.eq_ignore_ascii_case("\"Name\",\"AdapterRAM\"") {
            continue;
        }
        let (raw_name, adapter_ram) = parse_windows_video_csv_row(line);
        let Some(raw) = raw_name.filter(|n| !n.is_empty()) else {
            continue;
        };
        let index = controller_index;
        controller_index += 1;
        if known_names.contains(&raw.to_ascii_lowercase()) {
            continue;
        }
        if !is_integrated_pci_name(&raw) {
            continue;
        }
        let vram_gb = adapter_ram
            .filter(|b| *b >= 256 * 1024 * 1024)
            .map(|bytes| {
                ((bytes as f64) / (1024.0 * 1024.0 * 1024.0))
                    .round()
                    .max(1.0) as u32
            });
        out.push(ComputeDevice {
            id: format!("pci:{index}"),
            kind: "integrated".to_string(),
            name: raw,
            vram_gb,
            vram_used_gb: None,
            // No reliable Windows iGPU util without vendor tools (rocm-smi/ADL).
            util_pct: None,
            enabled: false,
        });
    }
    out
}

/// Parse a ConvertTo-Csv row of `Name, AdapterRAM` (quoted fields).
#[cfg(windows)]
fn parse_windows_video_csv_row(line: &str) -> (Option<String>, Option<u64>) {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                fields.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    fields.push(cur);
    let name = fields.first().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let ram = fields
        .get(1)
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("null"))
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|n| *n > 0);
    (name, ram)
}

#[cfg(any(test, not(target_os = "macos")))]
fn gpu_name_key(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let lower = raw.to_ascii_lowercase();
    let mut rest = lower.as_str();
    while !rest.is_empty() {
        if let Some(stripped) = rest
            .strip_prefix("(tm)")
            .or_else(|| rest.strip_prefix("(r)"))
        {
            rest = stripped;
            continue;
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch != '™' && ch != '®' {
            out.push(ch);
        }
        rest = &rest[ch.len_utf8()..];
    }
    out
}

#[cfg(any(test, not(target_os = "macos")))]
fn is_integrated_pci_name(raw: &str) -> bool {
    let lower = gpu_name_key(raw);
    if lower.contains("nvidia")
        || lower.contains("geforce")
        || lower.contains("quadro")
        || lower.contains("arc")
    // discrete Intel Arc: not iGPU
    {
        return false;
    }
    // AMD discrete (RX / Pro / XT) is not integrated; APU lines use "Radeon Graphics".
    if (lower.contains("radeon") || lower.contains("amd"))
        && (lower.contains(" rx")
            || lower.contains("rx ")
            || lower.contains("pro ")
            || lower.contains(" xt")
            || lower.contains("xt ")
            || lower.contains("w ")
            || lower.contains("instinct"))
        && !lower.contains("radeon graphics")
        && !lower.contains("890m")
        && !lower.contains("780m")
        && !lower.contains("760m")
        && !lower.contains("740m")
        && !lower.contains("680m")
        && !lower.contains("660m")
    {
        return false;
    }
    lower.contains("intel")
        || lower.contains("uhd")
        || lower.contains("iris")
        || lower.contains("hd graphics")
        || lower.contains("radeon graphics")
        || lower.contains("890m")
        || lower.contains("780m")
        || lower.contains("760m")
        || lower.contains("740m")
        || lower.contains("680m")
        || lower.contains("660m")
        || lower.contains("vega")
        || lower.contains("mali")
}

fn detect_cpu_device() -> Vec<ComputeDevice> {
    vec![fallback_cpu_device()]
}

fn fallback_cpu_device() -> ComputeDevice {
    ComputeDevice {
        id: "cpu:0".to_string(),
        kind: "cpu".to_string(),
        name: detect_cpu_model().unwrap_or_else(|| "CPU".to_string()),
        vram_gb: None,
        vram_used_gb: None,
        util_pct: detect_cpu_util_pct(),
        enabled: false,
    }
}

#[cfg(target_os = "macos")]
fn detect_apple_metal_device() -> Vec<ComputeDevice> {
    let ram_gb = detect_ram_gb().unwrap_or(8);
    let usable = apple_usable_gpu_gb(ram_gb);
    let cpu = detect_cpu_model().unwrap_or_else(|| "Apple Silicon".to_string());
    let name = if cpu.to_ascii_lowercase().contains("apple") {
        format!("{cpu} GPU")
    } else {
        format!("Apple Silicon GPU ({cpu})")
    };
    // Prefer IOAccelerator "In use system memory" (Metal allocations) over
    // vm_stat free pages. Packing already uses the Metal nameplate, so a real
    // used figure is safe for UI without Bedrock fallthrough.
    let (util_pct, vram_used_gb) = detect_metal_util_and_used_gb(usable);
    vec![ComputeDevice {
        id: "metal:0".to_string(),
        kind: "metal".to_string(),
        name,
        vram_gb: Some(usable),
        vram_used_gb,
        util_pct,
        enabled: true,
    }]
}

/// Device Utilization % and Metal "In use system memory" from IOAccelerator.
///
/// Apple Silicon (esp. M3+) sometimes nests stats under PerformanceStatistics
/// or exposes AGXAccelerator instead of a flat IOAccelerator dump at depth 1.
/// Try a few class/depth combos and never invent 0 when the keys are absent.
#[cfg(target_os = "macos")]
fn detect_metal_util_and_used_gb(usable_gb: u32) -> (Option<u8>, Option<u32>) {
    const CLASS_ARGS: &[&[&str]] = &[
        &["-c", "IOAccelerator", "-r", "-d", "2"],
        &["-c", "AGXAccelerator", "-r", "-d", "2"],
        &["-c", "IOGPU", "-r", "-d", "2"],
        &["-c", "IOAccelerator", "-r"],
    ];
    let mut util: Option<u8> = None;
    let mut used: Option<u32> = None;
    for args in CLASS_ARGS {
        let Ok(output) = Command::new("ioreg").args(*args).output() else {
            continue;
        };
        if !output.status.success() || output.stdout.is_empty() {
            continue;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        if util.is_none() {
            util = parse_ioreg_int_field(&text, "Device Utilization %")
                .or_else(|| parse_ioreg_int_field(&text, "Renderer Utilization %"))
                .or_else(|| parse_ioreg_int_field(&text, "Tiler Utilization %"))
                .and_then(|n| {
                    if (0..=100).contains(&n) {
                        Some(n as u8)
                    } else {
                        None
                    }
                });
        }
        if used.is_none() {
            used = parse_ioreg_int_field(&text, "In use system memory")
                .or_else(|| parse_ioreg_int_field(&text, "Alloc system memory"))
                .or_else(|| parse_ioreg_int_field(&text, "In use system memory (driver)"))
                .map(|bytes| {
                    let gb = (bytes as f64 / (1024.0 * 1024.0 * 1024.0)).round() as u32;
                    gb.min(usable_gb.max(1))
                });
        }
        if util.is_some() && used.is_some() {
            break;
        }
    }
    (util, used)
}

#[cfg(target_os = "macos")]
fn parse_ioreg_int_field(text: &str, key: &str) -> Option<u64> {
    for line in text.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed
            .strip_prefix('"')
            .and_then(|s| s.strip_prefix(key))
            .and_then(|s| s.strip_prefix('"'))
        else {
            continue;
        };
        let Some(eq) = rest.find('=') else {
            continue;
        };
        let raw = rest[eq + 1..].trim();
        let digits: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<u64>() {
            return Some(n);
        }
    }
    None
}

/// OS/UI RAM that must stay off the Metal GPU budget, and off a second GGUF mmap.
/// 12.5% of installed RAM, at least 4 GB so the OS still has a floor on 8 GB machines.
pub(crate) fn system_ram_reserve_gb(ram_gb: u32) -> f64 {
    (f64::from(ram_gb) * 0.125).max(4.0)
}

/// Unified memory minus OS/UI headroom: advertised as Metal "VRAM" for catalog fit.
/// This is `ram - reserve(ram)`, not a 16/32/64 GB size class.
#[cfg(any(test, target_os = "macos"))]
pub(crate) fn apple_usable_gpu_gb(ram_gb: u32) -> u32 {
    ram_gb
        .saturating_sub(system_ram_reserve_gb(ram_gb).round() as u32)
        .max(1)
}

#[cfg(not(target_os = "macos"))]
fn detect_amd_vram_by_index() -> std::collections::HashMap<usize, u32> {
    let mut out = std::collections::HashMap::new();
    let Ok(output) = hide_console(&mut Command::new("rocm-smi"))
        .args(["--showmeminfo", "vram"])
        .output()
    else {
        return out;
    };
    if !output.status.success() {
        return out;
    }
    parse_amd_vram_by_index(&String::from_utf8_lossy(&output.stdout), &mut out);
    out
}

/// Current rocm-smi prints VRAM in bytes (`(B): 25753026560`). Older builds
/// used megabytes. Treating bytes as MB advertised ~25 million GB per card.
#[cfg(any(test, not(target_os = "macos")))]
fn parse_amd_vram_by_index(stdout: &str, out: &mut std::collections::HashMap<usize, u32>) {
    for line in stdout.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.contains("used") || !lower.contains("total") {
            continue;
        }
        let Some(index) = parse_rocm_gpu_index(line) else {
            continue;
        };
        if let Some(gb) = parse_rocm_mem_line_gb(line) {
            out.insert(index, gb);
        }
    }
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_rocm_mem_line_gb(line: &str) -> Option<u32> {
    let lower = line.to_ascii_lowercase();
    let mut value: Option<f64> = None;
    for token in line.split_whitespace() {
        let token = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
        if token.is_empty() {
            continue;
        }
        if let Ok(parsed) = token.parse::<f64>() {
            value = Some(parsed);
        }
    }
    let value = value.filter(|v| *v > 0.0)?;
    if lower.contains("(b)")
        || lower.contains("bytes")
        || (value >= 1_000_000.0 && !lower.contains("(mb)") && !lower.contains("(gb)"))
    {
        return Some(bytes_to_gb(value as u64));
    }
    if lower.contains("(gb)") {
        return Some(value.round().max(1.0) as u32);
    }
    mb_to_gb(value as f32)
}

/// GiB from a rocm-smi meminfo line (no 1 GB floor: used/free can be fractional).
#[cfg(any(test, not(target_os = "macos")))]
fn parse_rocm_mem_line_gib(line: &str) -> Option<f64> {
    let lower = line.to_ascii_lowercase();
    let mut value: Option<f64> = None;
    for token in line.split_whitespace() {
        let token = token.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
        if token.is_empty() {
            continue;
        }
        if let Ok(parsed) = token.parse::<f64>() {
            value = Some(parsed);
        }
    }
    let value = value.filter(|v| *v >= 0.0)?;
    if lower.contains("(b)")
        || lower.contains("bytes")
        || (value >= 1_000_000.0 && !lower.contains("(mb)") && !lower.contains("(gb)"))
    {
        return Some(value / 1024.0 / 1024.0 / 1024.0);
    }
    if lower.contains("(gb)") {
        return Some(value);
    }
    Some(value / 1024.0)
}

#[cfg(any(test, not(target_os = "macos")))]
fn parse_amd_vram_free_gib(stdout: &str) -> std::collections::HashMap<usize, f64> {
    let mut total = std::collections::HashMap::new();
    let mut used = std::collections::HashMap::new();
    for line in stdout.lines() {
        let lower = line.to_ascii_lowercase();
        let Some(index) = parse_rocm_gpu_index(line) else {
            continue;
        };
        let Some(gib) = parse_rocm_mem_line_gib(line) else {
            continue;
        };
        if lower.contains("used") {
            used.insert(index, gib);
        } else if lower.contains("total") {
            total.insert(index, gib);
        }
    }
    total
        .into_iter()
        .map(|(index, tot)| {
            let used_gb = used.get(&index).copied().unwrap_or(0.0);
            (index, (tot - used_gb).max(0.0))
        })
        .collect()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn dedupe_pci_gpu_names(raw_names: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in raw_names {
        let key = pci_gpu_dedupe_key(&raw);
        if seen.insert(key) {
            out.push(clean_pci_gpu_name(&raw));
        }
    }
    out
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pci_gpu_dedupe_key(raw: &str) -> String {
    if let Some(start) = raw.find('[') {
        if let Some(end) = raw[start + 1..].find(']') {
            return raw[start + 1..start + 1 + end].to_ascii_lowercase();
        }
    }
    raw.split_whitespace()
        .take(4)
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

#[cfg(all(unix, not(target_os = "macos")))]
fn clean_pci_gpu_name(raw: &str) -> String {
    if let Some(start) = raw.find('[') {
        if let Some(end) = raw[start + 1..].find(']') {
            let inner = &raw[start + 1..start + 1 + end];
            if raw.to_ascii_lowercase().contains("nvidia") {
                return format!("NVIDIA {inner}");
            }
            if raw.to_ascii_lowercase().contains("amd") {
                return format!("AMD {inner}");
            }
            return inner.to_string();
        }
    }

    let mut name = raw.to_string();
    for prefix in [
        "NVIDIA Corporation ",
        "Advanced Micro Devices, Inc. [AMD/ATI] ",
        "Advanced Micro Devices, Inc. ",
        "Intel Corporation ",
    ] {
        if let Some(rest) = name.strip_prefix(prefix) {
            name = rest.to_string();
            break;
        }
    }

    name.trim().to_string()
}

pub fn detect_cuda_version() -> Option<String> {
    for bin in nvidia_smi_bins() {
        let output = match configure_nvidia_smi_command(&bin)
            .args(["--query-gpu=cuda_version", "--format=csv,noheader"])
            .output()
        {
            Ok(output) => output,
            Err(_) => continue,
        };

        if !output.status.success() {
            continue;
        }

        let version = String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string();

        if !version.is_empty() {
            return Some(version);
        }
    }
    None
}

pub fn detect_driver_version() -> Option<String> {
    for bin in nvidia_smi_bins() {
        let output = match configure_nvidia_smi_command(&bin)
            .args(["--query-gpu=driver_version", "--format=csv,noheader"])
            .output()
        {
            Ok(output) => output,
            Err(_) => continue,
        };

        if !output.status.success() {
            continue;
        }

        let version = String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string();

        if !version.is_empty() {
            return Some(version);
        }
    }
    None
}

/// CUDA runtime linked into this binary. Bump these when the build's toolkit
/// changes. They are not a product rule of their own: a driver that cannot run
/// this runtime means the agent is not compatible with the graphics cards.
pub const BUNDLED_CUDA_MAJOR: u32 = 12;
pub const BUNDLED_CUDA_MINOR: u32 = 6;

static ACCEL_COMPAT_WATCH: AtomicBool = AtomicBool::new(false);
static ACCEL_INCOMPATIBLE: AtomicBool = AtomicBool::new(false);

pub fn accelerator_incompatible_message() -> &'static str {
    "This agent isn't compatible with the graphics driver. Update the driver so the graphics cards can run jobs."
}

/// GPU workers call this before backend init. The processor slot must not,
/// because llama.cpp probes CUDA there too.
pub fn arm_accelerator_compat_watch() {
    ACCEL_COMPAT_WATCH.store(true, Ordering::Relaxed);
}

pub fn mark_accelerator_incompatible() {
    ACCEL_INCOMPATIBLE.store(true, Ordering::Relaxed);
}

pub fn accelerator_runtime_incompatible() -> bool {
    ACCEL_INCOMPATIBLE.load(Ordering::Relaxed)
}

#[cfg(test)]
pub fn reset_accelerator_compat_for_test() {
    ACCEL_COMPAT_WATCH.store(false, Ordering::Relaxed);
    ACCEL_INCOMPATIBLE.store(false, Ordering::Relaxed);
}

/// True when a graphics worker's own log says its backend cannot run.
/// A missing PTX JIT library is not that: CUDA still runs the kernels that
/// were already compiled for the card.
pub fn note_accelerator_log_line(msg: &str) {
    if !ACCEL_COMPAT_WATCH.load(Ordering::Relaxed) {
        return;
    }
    let lower = msg.to_ascii_lowercase();
    if lower.contains("ptx jit compiler library not found") {
        return;
    }
    // Vulkan (and CPU) workers hide CUDA, so llama.cpp logs
    // "failed to initialize CUDA: no CUDA-capable device is detected".
    // That is expected and must not mark the Radeon/Intel Vulkan slot down.
    // Real NVIDIA driver faults say the driver version is insufficient.
    let no_cuda_device = lower.contains("no cuda-capable device is detected");
    let incompatible = lower.contains("driver version is insufficient")
        || (lower.contains("failed to initialize cuda") && !no_cuda_device);
    if incompatible {
        mark_accelerator_incompatible();
    }
}

pub fn parse_cuda_major_minor(raw: &str) -> Option<(u32, u32)> {
    let nums: Vec<u32> = raw
        .split(|c: char| !c.is_ascii_digit())
        .filter(|part| !part.is_empty())
        .filter_map(|part| part.parse().ok())
        .take(2)
        .collect();
    let major = *nums.first()?;
    let minor = nums.get(1).copied().unwrap_or(0);
    Some((major, minor))
}

/// True only when the driver reported a CUDA version older than the runtime
/// linked into this binary. Missing or unreadable versions are not a fault.
pub fn nvidia_driver_too_old(cuda_version: Option<&str>) -> bool {
    let Some(raw) = cuda_version
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return false;
    };
    let Some(found) = parse_cuda_major_minor(raw) else {
        return false;
    };
    found < (BUNDLED_CUDA_MAJOR, BUNDLED_CUDA_MINOR)
}

#[cfg(not(target_os = "macos"))]
fn mb_to_gb(mb: f32) -> Option<u32> {
    if mb <= 0.0 {
        return None;
    }
    Some(((mb / 1024.0).round() as u32).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graphics_backend_log_marks_the_agent_incompatible() {
        reset_accelerator_compat_for_test();
        assert!(!accelerator_runtime_incompatible());
        note_accelerator_log_line("failed to initialize CUDA: CUDA driver version is insufficient");
        assert!(!accelerator_runtime_incompatible());
        arm_accelerator_compat_watch();
        note_accelerator_log_line("llama.cpp backend ready");
        assert!(!accelerator_runtime_incompatible());
        note_accelerator_log_line(
            "failed to initialize CUDA: CUDA driver version is insufficient for CUDA runtime version",
        );
        assert!(accelerator_runtime_incompatible());
        reset_accelerator_compat_for_test();
    }

    #[test]
    fn ptx_jit_missing_does_not_mark_the_driver_incompatible() {
        reset_accelerator_compat_for_test();
        arm_accelerator_compat_watch();
        note_accelerator_log_line("CUDA error: PTX JIT compiler library not found");
        assert!(!accelerator_runtime_incompatible());
        reset_accelerator_compat_for_test();
    }

    #[test]
    fn vulkan_init_failure_is_not_a_machine_driver_fault() {
        reset_accelerator_compat_for_test();
        arm_accelerator_compat_watch();
        note_accelerator_log_line("ggml_vulkan: failed to initialize vulkan");
        assert!(!accelerator_runtime_incompatible());
        reset_accelerator_compat_for_test();
    }

    #[test]
    fn cuda_probe_miss_on_vulkan_worker_is_not_incompatible() {
        reset_accelerator_compat_for_test();
        arm_accelerator_compat_watch();
        note_accelerator_log_line(
            "llama-cpp-2: failed to initialize CUDA: no CUDA-capable device is detected",
        );
        assert!(!accelerator_runtime_incompatible());
        reset_accelerator_compat_for_test();
    }

    #[test]
    fn older_nvidia_cuda_is_too_old_for_this_agent() {
        assert!(nvidia_driver_too_old(Some("12.2")));
        assert!(nvidia_driver_too_old(Some("11.8")));
        assert!(!nvidia_driver_too_old(Some("12.6")));
        assert!(!nvidia_driver_too_old(Some("12.6.3")));
        assert!(!nvidia_driver_too_old(Some("13.0")));
        assert!(!nvidia_driver_too_old(None));
        assert!(!nvidia_driver_too_old(Some("")));
    }

    #[test]
    fn integrated_pci_names_are_detected() {
        assert!(is_integrated_pci_name(
            "Intel Corporation UHD Graphics 620 [8086:5917]"
        ));
        assert!(is_integrated_pci_name(
            "Advanced Micro Devices, Inc. [AMD/ATI] Picasso [Radeon Vega Series / Radeon Vega Mobile Series]"
        ));
        assert!(!is_integrated_pci_name(
            "NVIDIA Corporation GP107 [GeForce GTX 1650 SUPER]"
        ));
        assert!(!is_integrated_pci_name(
            "Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 [Radeon RX 6800]"
        ));
        assert!(!is_integrated_pci_name("Intel Corporation DG2 [Arc A770]"));
    }

    #[test]
    fn apple_usable_gpu_scales_with_unified_memory_not_size_classes() {
        // reserve = max(ram * 12.5%, 4 GB); usable = ram - round(reserve)
        assert_eq!(apple_usable_gpu_gb(8), 4);
        assert_eq!(apple_usable_gpu_gb(16), 12);
        assert_eq!(apple_usable_gpu_gb(18), 14);
        assert_eq!(apple_usable_gpu_gb(24), 20);
        assert_eq!(apple_usable_gpu_gb(32), 28);
        assert_eq!(apple_usable_gpu_gb(36), 31);
        assert_eq!(apple_usable_gpu_gb(48), 42);
        assert_eq!(apple_usable_gpu_gb(64), 56);
        assert_eq!(apple_usable_gpu_gb(96), 84);
        assert_eq!(apple_usable_gpu_gb(128), 112);
        assert_eq!(apple_usable_gpu_gb(192), 168);
        let reserve = system_ram_reserve_gb(64);
        assert!((reserve - 8.0).abs() < 0.01);
        assert_eq!(
            apple_usable_gpu_gb(64),
            64u32.saturating_sub(reserve.round() as u32)
        );
    }

    #[test]
    fn discrete_vulkan_pci_names() {
        assert!(is_discrete_vulkan_pci_name(
            "Advanced Micro Devices, Inc. [AMD/ATI] Navi 21 [Radeon RX 6800]"
        ));
        assert!(is_discrete_vulkan_pci_name(
            "Intel Corporation DG2 [Arc A770]"
        ));
        assert!(!is_discrete_vulkan_pci_name(
            "Intel Corporation UHD Graphics 620"
        ));
        assert!(!is_discrete_vulkan_pci_name(
            "NVIDIA Corporation GP107 [GeForce GTX 1650 SUPER]"
        ));
        assert!(is_discrete_vulkan_pci_name("AMD Radeon RX 6800 XT"));
        assert!(is_discrete_vulkan_pci_name(
            "Intel(R) Arc(TM) A770 Graphics"
        ));
    }

    #[test]
    fn csv_fields_handle_commas_in_gpu_names() {
        let fields = parse_csv_fields(r#"0, "NVIDIA RTX A6000, v2", 49140, 1024, 37"#);
        assert_eq!(fields.len(), 5);
        assert_eq!(fields[1], "NVIDIA RTX A6000, v2");
        assert_eq!(parse_util_pct("37"), Some(37));
        assert_eq!(parse_util_pct("[N/A]"), None);
    }

    #[test]
    fn compute_cap_and_pre_ampere_names() {
        assert_eq!(parse_compute_cap("7.5"), Some(75));
        assert_eq!(parse_compute_cap("8.6"), Some(86));
        assert_eq!(parse_compute_cap("12.0"), Some(120));
        assert!(nvidia_name_is_pre_ampere("NVIDIA GeForce GTX 1660 SUPER"));
        assert!(nvidia_name_is_pre_ampere("GeForce RTX 2080 Ti"));
        assert!(nvidia_name_is_pre_ampere("Tesla T4"));
        assert!(!nvidia_name_is_pre_ampere("NVIDIA GeForce RTX 3080"));
        assert!(!nvidia_name_is_pre_ampere("NVIDIA RTX A6000"));
        assert!(!nvidia_name_is_pre_ampere("NVIDIA GeForce RTX 4090"));
    }

    #[test]
    fn cpu_is_enabled_when_nothing_else_is_present() {
        let mut devices = Vec::new();
        enable_cpu_if_no_accelerator(&mut devices);
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].kind, "cpu");
        assert!(devices[0].enabled);
    }

    #[test]
    fn update_smoke_pins_cpu_even_when_macos_omits_it_beside_metal() {
        let mut devices = vec![ComputeDevice {
            id: "metal:0".to_string(),
            kind: "metal".to_string(),
            name: "Apple M3 GPU".to_string(),
            vram_gb: Some(16),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }];
        pin_devices_to_cpu_only(&mut devices);
        assert_eq!(devices.len(), 2);
        let metal = devices.iter().find(|d| d.kind == "metal").expect("metal");
        let cpu = devices.iter().find(|d| d.kind == "cpu").expect("cpu");
        assert!(!metal.enabled);
        assert!(cpu.enabled);
        assert!(devices.iter().any(|d| d.enabled));
    }

    #[test]
    fn amd_rocm_groups_series_and_model_per_gpu() {
        let product = r#"
======================= ROCm System Management Interface =======================
GPU[0]		: Card series: 	 Radeon RX 7900 XTX
GPU[0]		: Card model: 	 0x744c
GPU[1]		: Card series: 	 AMD Radeon Graphics
GPU[1]		: Card model: 	 0x150e
================================================================================
"#;
        let mut vram = std::collections::HashMap::new();
        vram.insert(0, 24);
        vram.insert(1, 2);
        let util = std::collections::HashMap::new();
        let devices = parse_amd_devices_from_rocm(product, &vram, &util);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].id, "amd:0");
        assert_eq!(devices[0].name, "AMD Radeon RX 7900 XTX");
        assert_eq!(devices[0].kind, "discrete");
        assert_eq!(devices[0].vram_gb, Some(24));
        assert!(devices[0].enabled);
        assert_eq!(devices[1].id, "amd:1");
        assert_eq!(devices[1].name, "AMD Radeon Graphics");
        assert_eq!(devices[1].kind, "integrated");
        assert_eq!(devices[1].vram_gb, Some(2));
        assert!(!devices[1].enabled);
    }

    #[test]
    fn amd_vram_bytes_are_not_treated_as_megabytes() {
        let stdout = r#"
GPU[0]		: VRAM Total Memory (B): 25753026560
GPU[0]		: VRAM Total Used Memory (B): 123456
GPU[1]		: VRAM Total Memory (B): 2147483648
"#;
        let mut out = std::collections::HashMap::new();
        parse_amd_vram_by_index(stdout, &mut out);
        assert_eq!(out.get(&0).copied(), Some(24));
        assert_eq!(out.get(&1).copied(), Some(2));
        let free = parse_amd_vram_free_gib(stdout);
        let g0 = free.get(&0).copied().unwrap();
        assert!((g0 - 24.0).abs() < 0.2, "free {g0}");
        let g1 = free.get(&1).copied().unwrap();
        assert!((g1 - 2.0).abs() < 0.2, "free {g1}");
    }

    #[test]
    fn amd_vram_legacy_megabytes_still_parse() {
        let stdout = "GPU[0]\t: Total Memory (MB): 24576\n";
        let mut out = std::collections::HashMap::new();
        parse_amd_vram_by_index(stdout, &mut out);
        assert_eq!(out.get(&0).copied(), Some(24));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_free_csv_prefers_larger_of_derived_and_reported_free() {
        // WDDM-style: memory.free under-reports vs total-used.
        let map = parse_nvidia_free_csv("0, 24576, 1024, 2048\n");
        let free = map.get(&0).copied().unwrap();
        assert!((free - 23.0).abs() < 0.01, "free {free}");
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_free_csv_works_without_memory_free_column() {
        // Fallback query used when memory.free breaks the driver (Blackwell).
        let map = parse_nvidia_free_csv("0, 24576, 1024\n");
        let free = map.get(&0).copied().unwrap();
        assert!((free - 23.0).abs() < 0.01, "free {free}");
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_free_csv_tolerates_na_memory_free() {
        let map = parse_nvidia_free_csv("0, 24576, 1024, [N/A]\n");
        let free = map.get(&0).copied().unwrap();
        assert!((free - 23.0).abs() < 0.01, "free {free}");
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_compute_apps_csv_maps_uuid_to_gpu_pid() {
        let mut uuid_to_index = std::collections::HashMap::new();
        uuid_to_index.insert("GPU-aaaa".into(), 0);
        uuid_to_index.insert("GPU-bbbb".into(), 1);
        let map = parse_nvidia_compute_apps_csv(
            "GPU-aaaa, 37948, 5120\nGPU-bbbb, 37948, 1024\nGPU-aaaa, 99, 256\n",
            &uuid_to_index,
        );
        assert_eq!(map.get(&(0, 37948)).copied(), Some(5120));
        assert_eq!(map.get(&(1, 37948)).copied(), Some(1024));
        assert_eq!(map.get(&(0, 99)).copied(), Some(256));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_pmon_parses_sm_util() {
        let map = parse_nvidia_pmon_util(
            "# gpu pid type sm mem enc dec command\n  0  1046  C  96  80  -  -  llama\n  0  -  -  -  -  -  -  -\n",
        );
        assert_eq!(map.get(&(0, 1046)).copied(), Some(96));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn rocm_showpids_parses_vram_bytes() {
        let mut pid_gpus = std::collections::HashMap::new();
        pid_gpus.insert(65737, vec![0]);
        let (vram, util) = parse_rocm_showpids(
            "KFD process information:\nPID PROCESS NAME GPU(s) VRAM USED SDMA USED CU OCCUPANCY\n65737 ollama_llama_se 0 8790306816 0 40\n",
            &pid_gpus,
        );
        assert_eq!(vram.get(&(0, 65737)).copied(), Some(8382)); // 8790306816 / 1MiB
        assert_eq!(util.get(&(0, 65737)).copied(), Some(40));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_detect_csv_keeps_row_when_util_omitted_or_na() {
        let wide = parse_nvidia_detect_csv("0, NVIDIA RTX PRO 4000 Blackwell, 24576, 1024, [N/A]\n");
        assert_eq!(wide.len(), 1);
        assert_eq!(wide[0].vram_gb, Some(24));
        assert_eq!(wide[0].vram_used_gb, Some(1));
        assert!(wide[0].util_pct.is_none());

        let narrow = parse_nvidia_detect_csv("0, NVIDIA GeForce RTX 4090, 24576\n");
        assert_eq!(narrow.len(), 1);
        assert_eq!(narrow[0].vram_gb, Some(24));
        assert!(narrow[0].vram_used_gb.is_none());
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_smi_table_parses_memory_column() {
        let stdout = r#"
|-----------------------------------------+------------------------+----------------------+
|   0  NVIDIA RTX PRO 4000 Black...  On   | 00000000:01:00.0 Off |                  N/A |
| 30%   42C    P2             45W /  140W |    1024MiB /  24576MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
"#;
        let devices = parse_nvidia_smi_table(stdout);
        assert_eq!(devices.len(), 1, "{devices:?}");
        assert_eq!(devices[0].vram_gb, Some(24));
        assert_eq!(devices[0].vram_used_gb, Some(1));
        assert!(devices[0].name.to_ascii_lowercase().contains("nvidia"));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_smi_q_memory_parses_fb_blocks() {
        let stdout = r#"
==============NVSMI LOG==============

Timestamp                                 : Mon Oct 12 13:00:00 2026
Driver Version                            : 580.00
CUDA Version                              : 13.0

Attached GPUs                             : 1
GPU 00000000:01:00.0
    FB Memory Usage
        Total                             : 24564 MiB
        Reserved                          : 331 MiB
        Used                              : 12 MiB
        Free                              : 24220 MiB
    BAR1 Memory Usage
        Total                             : 256 MiB
        Used                              : 2 MiB
        Free                              : 254 MiB
"#;
        let map = parse_nvidia_smi_q_memory(stdout);
        let (total, used) = map.get(&0).copied().expect("gpu 0");
        assert!((total - 24564.0).abs() < 0.1, "total {total}");
        assert!((used - 12.0).abs() < 0.1, "used {used}");
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn nvidia_smi_q_memory_uses_free_when_used_missing() {
        let stdout = r#"
GPU 00000000:01:00.0
    FB Memory Usage
        Total                             : 24576 MiB
        Free                              : 24000 MiB
"#;
        let map = parse_nvidia_smi_q_memory(stdout);
        let (total, used) = map.get(&0).copied().expect("gpu 0");
        assert!((total - 24576.0).abs() < 0.1);
        assert!((used - 576.0).abs() < 0.1, "used {used}");
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn merge_table_vram_onto_name_only_csv_devices() {
        let mut devices = parse_nvidia_detect_csv("0, NVIDIA RTX PRO 4000 Blackwell\n");
        assert_eq!(devices.len(), 1);
        assert!(devices[0].vram_gb.is_none());
        let table = parse_nvidia_smi_table(
            r#"
|   0  NVIDIA RTX PRO 4000 Black...  On   | 00000000:01:00.0 Off |                  N/A |
| 30%   42C    P2             45W /  140W |    1024MiB /  24576MiB |      0%      Default |
"#,
        );
        merge_nvidia_vram_from_table(&mut devices, &table);
        assert_eq!(devices[0].vram_gb, Some(24));
        assert_eq!(devices[0].vram_used_gb, Some(1));
    }

    #[test]
    fn amd_igpu_names_are_integrated() {
        assert!(is_integrated_pci_name("AMD Radeon Graphics"));
        assert!(is_integrated_pci_name("AMD Radeon(TM) Graphics"));
        assert!(is_integrated_pci_name(
            "AMD Ryzen AI 9 HX PRO 370 w/ Radeon 890M"
        ));
        assert!(!is_integrated_pci_name("AMD Radeon RX 7900 XTX"));
    }
}
