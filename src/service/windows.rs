use crate::config::AgentConfig;
use crate::paths::{agent_log_path, install_dir, lib_dir, resolve_agent_binary};
use crate::service::BackgroundStatus;
use anyhow::{bail, Context, Result};
use std::fs;
use std::os::windows::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const DETACHED_PROCESS: u32 = 0x0000_0008;
const TASK_NAME: &str = "ScalatticeAgent";
const TASK_NAME_RETRY: &str = "ScalatticeAgentRetry";
/// Starts the agent at machine boot (before interactive login), as SYSTEM.
const TASK_NAME_BOOT: &str = "ScalatticeAgentBoot";
const TRAY_TASK_NAME: &str = "ScalatticeAgentTray";
const STARTUP_AGENT_VBS: &str = "ScalatticeAgent.vbs";
const STARTUP_TRAY_VBS: &str = "ScalatticeAgentTray.vbs";
const RUN_KEY_AGENT: &str = "ScalatticeAgent";
const RUN_KEY_PATH: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";
/// Cross-session single-instance lock (Session 0 boot agent + interactive logon).
const BACKGROUND_MUTEX: &str = "Global\\ScalatticeAgentBackground";

pub fn background_status() -> BackgroundStatus {
    if service_active() {
        return BackgroundStatus::Running;
    }
    // A saved token means setup was requested: treat as Stopped so the tray watchdog
    // restarts the worker even if Startup shortcuts were never registered (common after
    // installer launch-without-set-token, or an early-return save path).
    if autostart_configured() || crate::config::read_saved_agent_token().is_some() {
        BackgroundStatus::Stopped
    } else {
        BackgroundStatus::NotInstalled
    }
}

pub fn start_background_from_config(config: &AgentConfig) -> Result<()> {
    ensure_background_task(config, false)
}

pub fn restart_background_from_config(config: &AgentConfig) -> Result<()> {
    force_restart_background(config, true)
}

pub fn ensure_reconnect_watchdog() -> Result<()> {
    if crate::config::update_smoke_test() {
        return Ok(());
    }
    sync_launch_scripts()?;
    try_create_retry_task()
}

/// Restart the live agent using the saved provider token.
///
/// When called **from inside** the background agent (remote control `restart`),
/// we must not `taskkill` our own PID mid-function — that aborted the restart
/// before a replacement was spawned (fleet: DESKTOP-SJVL4OL). Schedule a helper
/// that starts the new process after this PID exits; the caller then `exit(0)`.
///
/// External callers (updater / CLI) still use stop-then-start.
pub fn restart_runtime_from_saved_token() -> Result<()> {
    let token = crate::config::read_saved_agent_token()
        .context("no saved provider token; run scalattice-agent set-token first")?;
    let config = AgentConfig::from_env_and_cli(Some(token))?;
    let _ = crate::service::persist_agent_token(&config.token)?;
    let _ = write_background_runner_with_token(&config.token)?;
    sync_launch_scripts()?;
    ensure_agent_autostart_registered()?;

    let self_pid = std::process::id();
    let we_are_live_agent = invoked_by_background_service()
        || background_pid_path()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            == Some(self_pid);
    if we_are_live_agent {
        // Kill slot-worker siblings only; leave this process and the tray alone.
        kill_non_tray_agent_processes();
        schedule_restart_after_pid_exits(self_pid)?;
        return Ok(());
    }

    stop_agents_for_update();
    std::thread::sleep(std::time::Duration::from_millis(500));
    force_restart_background(&config, false)
}

/// Called right before a deliberate `process::exit` (wedge watchdog): start a detached
/// helper that relaunches the agent once this PID is gone. Without it the restart
/// depends entirely on Task Scheduler, which may not run (e.g. laptop on battery).
pub fn schedule_self_restart() {
    if let Err(err) = schedule_restart_after_pid_exits(std::process::id()) {
        tracing::warn!("could not schedule self-restart after wedge exit: {err:#}");
    }
}

/// Detached helper: wait until `pid` is gone, then launch background (+ tray).
fn schedule_restart_after_pid_exits(pid: u32) -> Result<()> {
    let install = install_dir()?;
    let vbs = install.join("launch-restart-after-exit.vbs");
    if !vbs.is_file() {
        sync_launch_scripts()?;
    }
    if !vbs.is_file() {
        bail!("launch-restart-after-exit.vbs missing under {}", install.display());
    }
    spawn_detached(Command::new("wscript.exe").args([
        "//nologo",
        &vbs.display().to_string(),
        &pid.to_string(),
    ]))?;
    Ok(())
}

fn force_restart_background(config: &AgentConfig, skip_tray: bool) -> Result<()> {
    let _ = crate::service::persist_agent_token(&config.token)?;
    let _ = write_background_runner_with_token(&config.token)?;
    sync_launch_scripts()?;
    ensure_agent_autostart_registered()?;

    // Sweep first even when stop loops think nothing is running — orphan workers
    // can survive a soft stop and then block the next mutex acquire / eat VRAM.
    kill_non_tray_agent_processes();
    stop_background_for_token_restart().or_else(|err| {
        // Last resort: kill again and proceed; spawn still takes the mutex.
        kill_non_tray_agent_processes();
        if background_agent_running() {
            Err(err)
        } else {
            Ok(())
        }
    })?;
    spawn_background_detached()?;

    if !skip_tray && !in_tray_process() && !crate::config::update_smoke_test() {
        ensure_tray_autostart_registered()?;
        launch_tray_if_needed()?;
    }

    Ok(())
}

pub fn in_tray_process() -> bool {
    std::env::var("SCALATTICE_TRAY")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

pub fn acquire_agent_runtime_lock() -> Result<crate::service::AgentRuntimeLock> {
    // Cross-session mutex is acquired elsewhere on Windows; nothing extra here.
    Ok(crate::service::AgentRuntimeLock { _priv: () })
}

pub fn invoked_by_systemd() -> bool {
    false
}

pub fn invoked_by_background_service() -> bool {
    std::env::var("SCALATTICE_BACKGROUND")
        .ok()
        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
}

pub fn background_service_available() -> bool {
    schtasks_available() || startup_dir().map(|d| d.is_dir()).unwrap_or(false)
}

pub fn service_active() -> bool {
    background_agent_running()
}

pub fn follow_service_logs(verbose: bool) -> Result<()> {
    if !service_active() {
        bail!(
            "scalattice-agent is not running; save your token with `scalattice-agent set-token` first"
        );
    }

    let log_path = agent_log_path()?;
    if !log_path.is_file() {
        bail!(
            "log file not found at {} (the agent may still be starting)",
            log_path.display()
        );
    }

    let mut child = Command::new("powershell")
        .args([
            "-NoProfile",
            "-Command",
            &format!(
                "Get-Content -Path '{}' -Wait -Tail 30",
                log_path.display().to_string().replace('\'', "''")
            ),
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::inherit())
        .spawn()
        .context("failed to run powershell log tail")?;

    let stdout = child.stdout.take().context("powershell stdout missing")?;
    crate::logging::pipe_log_lines(stdout, verbose)?;

    match child.wait().context("wait for log tail")?.code() {
        Some(0) | Some(130) => Ok(()),
        Some(code) => bail!("log tail exited with status {code}"),
        None => bail!("log tail terminated by signal"),
    }
}

pub fn sync_background_env() -> Result<()> {
    if let Some(token) = crate::config::read_saved_agent_token() {
        write_background_runner_with_token(&token).map(|_| ())
    } else {
        write_background_runner_with_token("").map(|_| ())
    }
}

pub fn remove_background_service() -> Result<()> {
    if crate::config::update_smoke_test() {
        // Isolated CI install: never delete the host machine's scheduled tasks
        // or taskkill every scalattice-agent.exe (the self-hosted runner has a
        // real agent).
        stop_smoke_background_only();
        return Ok(());
    }
    let _ = Command::new("schtasks")
        .args(["/End", "/TN", TASK_NAME_BOOT])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("schtasks")
        .args(["/Delete", "/TN", TASK_NAME_BOOT, "/F"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("schtasks")
        .args(["/End", "/TN", TASK_NAME])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("schtasks")
        .args(["/End", "/TN", TASK_NAME_RETRY])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("schtasks")
        .args(["/End", "/TN", TRAY_TASK_NAME])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("schtasks")
        .args(["/Delete", "/TN", TASK_NAME, "/F"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("schtasks")
        .args(["/Delete", "/TN", TASK_NAME_RETRY, "/F"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    let _ = Command::new("schtasks")
        .args(["/Delete", "/TN", TRAY_TASK_NAME, "/F"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    remove_startup_shortcuts();
    remove_run_key_agent();
    stop_background_agent_only();
    stop_tray_agent_only();
    // Uninstall / wipe: force-kill any remaining agent processes so DLLs and
    // GGUFs unlock (pid-file stops alone can miss a wedged tray).
    force_kill_all_agent_processes();
    Ok(())
}

fn force_kill_all_agent_processes() {
    if crate::config::update_smoke_test() {
        stop_smoke_background_only();
        return;
    }
    for _ in 0..8 {
        // Kill by PID so we catch supervisor, tray hardlink, and scalattice-slot-*.exe.
        // `/IM scalattice-agent.exe` alone leaves named slot orphans.
        for pid in agent_exe_pids() {
            let _ = taskkill_pid(pid);
        }
        std::thread::sleep(std::time::Duration::from_millis(350));
        if !background_agent_running() && !tray_instance_running() {
            break;
        }
    }
    std::thread::sleep(std::time::Duration::from_millis(800));
}

pub fn background_runner_path() -> Result<PathBuf> {
    Ok(install_dir()?.join("run-background.cmd"))
}

pub fn autostart_method_line() -> Option<String> {
    let mut agent_parts = Vec::new();
    if startup_agent_shortcut_exists() {
        agent_parts.push("Startup");
    }
    if task_exists() {
        agent_parts.push("Task");
    }
    if boot_task_exists() {
        agent_parts.push("Boot");
    }
    if retry_task_exists() {
        agent_parts.push("Watchdog");
    }
    if run_key_agent_exists() {
        agent_parts.push("Run");
    }
    if agent_parts.is_empty() {
        return None;
    }

    let tray = if startup_tray_shortcut_exists() {
        "tray: Startup"
    } else if tray_task_exists() {
        "tray: Task"
    } else {
        "tray: not configured"
    };

    Some(format!("agent: {}; {tray}", agent_parts.join("+")))
}

fn ensure_background_task(config: &AgentConfig, skip_tray: bool) -> Result<()> {
    let token_changed = crate::service::persist_agent_token(&config.token)?;
    let _runner_changed = write_background_runner_with_token(&config.token)?;
    sync_launch_scripts()?;

    // Always (re)register agent + tray autostart so upgrades / partial installs recover
    // after reboot. Single-instance mutexes prevent double-start if both Startup and
    // scheduled tasks fire.
    ensure_agent_autostart_registered()?;

    let running = background_agent_running();
    let orphaned = background_looks_orphaned();
    let wedged = crate::state::connection_state_looks_wedged();
    // Soft-skip only when a healthy mutex-holding agent is already up. Orphans /
    // wedge leftovers used to count as "running" via process listing alone, so
    // Save token never restarted (fleet: DESKTOP-SJVL4OL / Haithem).
    if token_changed || !running || orphaned || wedged {
        if running || orphaned {
            stop_background_for_token_restart()?;
        }
        start_background_with_retry()?;
    }

    if !skip_tray && !in_tray_process() && !crate::config::update_smoke_test() {
        ensure_tray_autostart_registered()?;
        launch_tray_if_needed()?;
    }

    Ok(())
}

/// Agent exe processes exist but the Global background mutex does not — leftover
/// slot workers (or a dead supervisor) after wedge/`process::exit` skipped Drop.
pub fn background_looks_orphaned() -> bool {
    if crate::config::update_smoke_test() {
        return false;
    }
    if background_mutex_held() {
        return false;
    }
    let me = std::process::id();
    let tray_pid = tray_pid_from_file();
    agent_exe_pids()
        .into_iter()
        .any(|pid| pid != me && Some(pid) != tray_pid)
}

fn start_background_with_retry() -> Result<()> {
    spawn_background_detached()?;
    wait_for_background_start_gentle();
    if !background_agent_running() {
        spawn_background_detached()?;
        wait_for_background_start_gentle();
    }
    Ok(())
}

fn wait_for_background_start_gentle() {
    // Keep this short: callers (tray Save token) must not look hung. The watchdog
    // retries if the mutex is not held yet.
    for delay_ms in [200_u64, 400, 800] {
        std::thread::sleep(std::time::Duration::from_millis(delay_ms));
        if background_agent_running() {
            return;
        }
    }
}

/// True when the background single-instance mutex is held.
/// Prefer this over WMI/`Get-CimInstance`: that path can hang while CUDA/driver init is wedged.
fn background_agent_running() -> bool {
    if crate::config::update_smoke_test() {
        // The self-hosted Windows runner already has a production agent. Global
        // mutex / IMAGENAME listing would report *that* process as "our" agent.
        return smoke_mutex_held() || background_pid_alive();
    }
    background_mutex_held() || background_pid_alive() || background_agent_process_listed()
}

fn mutex_openable(name: &str) -> bool {
    let wide: Vec<u16> = format!("{name}\0").encode_utf16().collect();
    unsafe {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{OpenMutexW, SYNCHRONIZATION_SYNCHRONIZE};
        let handle = OpenMutexW(SYNCHRONIZATION_SYNCHRONIZE, 0, wide.as_ptr());
        if handle.is_null() {
            false
        } else {
            CloseHandle(handle);
            true
        }
    }
}

fn background_mutex_held() -> bool {
    mutex_openable(BACKGROUND_MUTEX) || mutex_openable("Local\\ScalatticeAgentBackground")
}

fn smoke_mutex_name() -> String {
    let key = std::env::var("SCALATTICE_HOME")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| install_dir().ok().map(|p| p.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "smoke".to_string());
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&key, &mut hasher);
    format!(
        "Local\\ScalatticeAgentSmoke-{:x}",
        std::hash::Hasher::finish(&hasher)
    )
}

fn smoke_mutex_held() -> bool {
    mutex_openable(&smoke_mutex_name())
}

fn instance_mutex_name() -> String {
    if crate::config::update_smoke_test() {
        smoke_mutex_name()
    } else {
        BACKGROUND_MUTEX.to_string()
    }
}

/// Create the cross-session background mutex with a DACL the user tray can query.
/// SYSTEM boot agents used to create a default-ACL Global mutex → tray OpenMutex
/// failed and the UI showed "stopped · auto-restarting…" while the agent was live.
pub fn try_acquire_background_instance_mutex() -> Result<bool> {
    use windows_sys::Win32::Foundation::{
        CloseHandle, GetLastError, LocalFree, SetLastError, ERROR_ALREADY_EXISTS,
    };
    use windows_sys::Win32::Security::Authorization::ConvertStringSecurityDescriptorToSecurityDescriptorW;
    use windows_sys::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
    use windows_sys::Win32::System::Threading::CreateMutexW;

    const SDDL_REVISION_1: u32 = 1;
    // SYSTEM + Administrators full; Everyone can SYNCHRONIZE + query (tray status).
    let sddl: Vec<u16> = "D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;0x100001;;;WD)\0"
        .encode_utf16()
        .collect();
    let name: Vec<u16> = format!("{}\0", instance_mutex_name())
        .encode_utf16()
        .collect();

    unsafe {
        let mut sd: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
        let converted = ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut sd,
            std::ptr::null_mut(),
        );
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: sd,
            bInheritHandle: 0,
        };
        let sa_ptr = if converted != 0 && !sd.is_null() {
            &sa as *const SECURITY_ATTRIBUTES
        } else {
            std::ptr::null()
        };
        SetLastError(0);
        let handle = CreateMutexW(sa_ptr, 1, name.as_ptr());
        if !sd.is_null() {
            LocalFree(sd as _);
        }
        if handle.is_null() {
            bail!(
                "failed to create background instance mutex (err {})",
                GetLastError()
            );
        }
        if GetLastError() == ERROR_ALREADY_EXISTS {
            CloseHandle(handle);
            return Ok(false);
        }
        // Intentionally do not CloseHandle: the mutex must outlive this function.
        let _ = handle;
        Ok(true)
    }
}

fn background_pid_path() -> Option<PathBuf> {
    install_dir().ok().map(|d| d.join("background.pid"))
}

fn background_pid_alive() -> bool {
    let Some(path) = background_pid_path() else {
        return false;
    };
    let Ok(raw) = fs::read_to_string(&path) else {
        return false;
    };
    let Ok(pid) = raw.trim().parse::<u32>() else {
        return false;
    };
    process_id_alive(pid)
}

fn process_id_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, STILL_ACTIVE};
        use windows_sys::Win32::System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
        };
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            // SYSTEM boot agent: users often cannot OpenProcess it. Snapshot still lists it.
            return process_id_listed(pid);
        }
        let mut code: u32 = 0;
        let ok = GetExitCodeProcess(handle, &mut code) != 0;
        CloseHandle(handle);
        ok && code == STILL_ACTIVE as u32
    }
}

fn process_id_listed(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return false;
        }
        let mut entry = std::mem::zeroed::<PROCESSENTRY32W>();
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        let mut found = false;
        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                if entry.th32ProcessID == pid {
                    found = true;
                    break;
                }
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
        found
    }
}

fn tray_pid_from_file() -> Option<u32> {
    let path = install_dir().ok()?.join("tray.pid");
    let raw = fs::read_to_string(path).ok()?;
    raw.trim().parse().ok()
}

/// True if another scalattice-agent.exe is running besides this process / the tray.
/// Covers SYSTEM boot agents whose mutex/PID the user session cannot open.
fn background_agent_process_listed() -> bool {
    let me = std::process::id();
    let tray_pid = tray_pid_from_file();
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return false;
        }
        let mut entry = std::mem::zeroed::<PROCESSENTRY32W>();
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        let mut found = false;
        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                let pid = entry.th32ProcessID;
                if pid != 0 && pid != me && Some(pid) != tray_pid {
                    let name = String::from_utf16_lossy(
                        entry
                            .szExeFile
                            .iter()
                            .copied()
                            .take_while(|&c| c != 0)
                            .collect::<Vec<_>>()
                            .as_slice(),
                    );
                    let lower = name.to_ascii_lowercase();
                    if lower == "scalattice-agent.exe"
                        || (lower.starts_with("scalattice-slot-") && lower.ends_with(".exe"))
                    {
                        found = true;
                        break;
                    }
                }
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
        found
    }
}

fn stop_smoke_background_only() {
    if let Some(path) = background_pid_path() {
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(pid) = raw.trim().parse::<u32>() {
                let _ = taskkill_pid(pid);
            }
        }
        let _ = fs::remove_file(&path);
    }
}

fn stop_background_agent_only() {
    if crate::config::update_smoke_test() {
        stop_smoke_background_only();
        return;
    }
    let self_pid = std::process::id();
    if let Some(path) = background_pid_path() {
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(pid) = raw.trim().parse::<u32>() {
                // Never taskkill ourselves — remote restart used to die here
                // before spawn_background_detached ran.
                if pid != self_pid {
                    let _ = taskkill_pid(pid);
                }
            }
        }
        let _ = fs::remove_file(&path);
    }
    // Always sweep leftover supervisor + slot workers. `process::exit` (wedge /
    // update) skips Drop, so kill_on_drop never runs and orphans keep looking
    // like a live agent to background_agent_process_listed — tray then refuses
    // to start a fresh background process. Never taskkill /IM (that kills tray).
    kill_non_tray_agent_processes();
    // Second pass: first /T tree kill can race a respawning worker.
    std::thread::sleep(std::time::Duration::from_millis(150));
    kill_non_tray_agent_processes();
}

/// Kill every scalattice-agent.exe except this process and the tray.
/// Used on wedge exit and stop so orphaned slot workers cannot block restart.
pub fn kill_non_tray_agent_processes() {
    if crate::config::update_smoke_test() {
        return;
    }
    let tray_pid = tray_pid_from_file();
    let self_pid = std::process::id();
    for pid in agent_exe_pids() {
        if pid == self_pid || Some(pid) == tray_pid {
            continue;
        }
        let _ = taskkill_pid(pid);
    }
}

fn taskkill_pid(pid: u32) -> bool {
    // /T: also kill slot-worker children when the supervisor PID is targeted.
    Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/F", "/T"])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn agent_exe_pids() -> Vec<u32> {
    // Lightweight: Toolhelp snapshot so we catch both `scalattice-agent.exe` and
    // per-slot hardlinks `scalattice-slot-*.exe` (tasklist /FI is one image name).
    let mut pids = Vec::new();
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE || snap.is_null() {
            return pids;
        }
        let mut entry = std::mem::zeroed::<PROCESSENTRY32W>();
        entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        if Process32FirstW(snap, &mut entry) != 0 {
            loop {
                let name = String::from_utf16_lossy(
                    entry
                        .szExeFile
                        .iter()
                        .copied()
                        .take_while(|&c| c != 0)
                        .collect::<Vec<_>>()
                        .as_slice(),
                );
                let lower = name.to_ascii_lowercase();
                if lower == "scalattice-agent.exe"
                    || (lower.starts_with("scalattice-slot-") && lower.ends_with(".exe"))
                    || lower == "scalattice-tray.exe"
                {
                    let pid = entry.th32ProcessID;
                    if pid != 0 {
                        pids.push(pid);
                    }
                }
                if Process32NextW(snap, &mut entry) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
    }
    pids
}

fn stop_background_for_token_restart() -> Result<()> {
    for _ in 0..6 {
        stop_background_agent_only();
        if !background_agent_running() {
            std::thread::sleep(std::time::Duration::from_millis(150));
            if !background_agent_running() {
                return Ok(());
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    }

    bail!("could not stop the background agent; close it from Task Manager and try again")
}

fn stop_tray_agent_only() {
    if let Ok(path) = install_dir().map(|d| d.join("tray.pid")) {
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(pid) = raw.trim().parse::<u32>() {
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/F"])
                    .creation_flags(CREATE_NO_WINDOW)
                    .output();
            }
        }
    }
}

pub fn stop_agents_for_update() {
    stop_background_agent_only();
    stop_tray_agent_only();
}

fn write_background_runner_with_token(token: &str) -> Result<bool> {
    let install = install_dir()?;
    fs::create_dir_all(&install)?;

    // Keep the token out of the process command line (visible in Task Manager / WMI).
    // Persist to agent.env and let `foreground` load SCALATTICE_AGENT_TOKEN from disk.
    let token_changed = crate::service::persist_agent_token(token.trim())?;

    // Legacy helper used to host the agent under cmd.exe - that left a killable
    // console window. Remove it so nothing can launch it by accident.
    let legacy = install.join("run-background.cmd");
    let removed_legacy = if legacy.is_file() {
        fs::remove_file(&legacy).is_ok()
    } else {
        false
    };

    Ok(token_changed || removed_legacy)
}

fn sync_launch_scripts() -> Result<()> {
    let install = install_dir()?;
    fs::create_dir_all(&install)?;

    // Distinct Task Manager name for the tray (same binary via hardlink).
    if let Ok(agent_bin) = crate::paths::resolve_agent_binary() {
        let _ = crate::supervisor::worker_job::tray_image(&agent_bin);
    } else {
        let agent_bin = install.join("scalattice-agent.exe");
        if agent_bin.is_file() {
            let _ = crate::supervisor::worker_job::tray_image(&agent_bin);
        }
    }

    // Keep in sync with installer/windows/scalattice-run.cmd
    let run_cmd = "@echo off\r\n\
setlocal\r\n\
set \"INSTALL=%~dp0\"\r\n\
set \"LIB=%LOCALAPPDATA%\\Scalattice\\lib\"\r\n\
if not exist \"%LIB%\" set \"LIB=%INSTALL%lib\"\r\n\
set \"PATH=%INSTALL%;%LIB%;%PATH%\"\r\n\
cd /d \"%INSTALL%\"\r\n\
\r\n\
if /I \"%~1\"==\"uninstall\" goto :RunAgent\r\n\
if /I \"%~1\"==\"notify-uninstall\" goto :RunAgent\r\n\
if /I \"%~1\"==\"set-token\" goto :RunAgent\r\n\
\r\n\
call :CheckCudaRuntime\r\n\
if errorlevel 1 (\r\n\
  echo.\r\n\
  echo Scalattice Agent cannot start: CUDA 12 runtime DLLs are missing.\r\n\
  echo Expected under: %LIB%\r\n\
  echo   cudart64_12.dll\r\n\
  echo   cublas64_12.dll\r\n\
  echo   cublasLt64_12.dll\r\n\
  echo.\r\n\
  echo Reinstall Scalattice Agent from https://scalattice.cloud\r\n\
  echo Do not launch scalattice-agent.exe directly without the installer bundle.\r\n\
  call :LogCudaMissing\r\n\
  exit /b 1\r\n\
)\r\n\
\r\n\
call :CheckNvidiaDriver\r\n\
if errorlevel 1 (\r\n\
  echo.\r\n\
  echo WARNING: NVIDIA driver not found (nvcuda.dll).\r\n\
  echo GPU jobs will not run until you install a Game Ready or Studio driver from:\r\n\
  echo   https://www.nvidia.com/Download/index.aspx\r\n\
  echo The agent will still start for CPU-compatible models when this build supports it.\r\n\
  echo.\r\n\
  call :LogNvidiaDriverMissing\r\n\
)\r\n\
\r\n\
:RunAgent\r\n\
if /I \"%~1\"==\"tray\" (\r\n\
  if exist \"%INSTALL%launch-tray.vbs\" (\r\n\
    wscript.exe //nologo \"%INSTALL%launch-tray.vbs\"\r\n\
    exit /b 0\r\n\
  )\r\n\
)\r\n\
if /I \"%~1\"==\"tray-open\" (\r\n\
  if exist \"%INSTALL%launch-tray-interactive.vbs\" (\r\n\
    wscript.exe //nologo \"%INSTALL%launch-tray-interactive.vbs\"\r\n\
    exit /b 0\r\n\
  )\r\n\
)\r\n\
if /I \"%~1\"==\"tray-debug\" (\r\n\
  if exist \"%INSTALL%scalattice-tray.exe\" (\r\n\
    \"%INSTALL%scalattice-tray.exe\" tray --force\r\n\
  ) else (\r\n\
    \"%INSTALL%scalattice-agent.exe\" tray --force\r\n\
  )\r\n\
  exit /b %ERRORLEVEL%\r\n\
)\r\n\
\"%INSTALL%scalattice-agent.exe\" %*\r\n\
exit /b %ERRORLEVEL%\r\n\
\r\n\
:CheckCudaRuntime\r\n\
if not exist \"%LIB%\\cudart64_12.dll\" if not exist \"%INSTALL%cudart64_12.dll\" exit /b 1\r\n\
if not exist \"%LIB%\\cublas64_12.dll\" if not exist \"%INSTALL%cublas64_12.dll\" exit /b 1\r\n\
if not exist \"%LIB%\\cublasLt64_12.dll\" if not exist \"%INSTALL%cublasLt64_12.dll\" exit /b 1\r\n\
exit /b 0\r\n\
\r\n\
:CheckNvidiaDriver\r\n\
if exist \"%SystemRoot%\\System32\\nvcuda.dll\" exit /b 0\r\n\
if exist \"%SystemRoot%\\SysWOW64\\nvcuda.dll\" exit /b 0\r\n\
exit /b 1\r\n\
\r\n\
:LogCudaMissing\r\n\
set \"LOGDIR=%LOCALAPPDATA%\\Scalattice\\logs\"\r\n\
if not exist \"%LOGDIR%\" mkdir \"%LOGDIR%\" >nul 2>&1\r\n\
>>\"%LOGDIR%\\agent.log\" echo [%DATE% %TIME%] CUDA runtime missing under %LIB%: reinstall Scalattice Agent\r\n\
exit /b 0\r\n\
\r\n\
:LogNvidiaDriverMissing\r\n\
set \"LOGDIR=%LOCALAPPDATA%\\Scalattice\\logs\"\r\n\
if not exist \"%LOGDIR%\" mkdir \"%LOGDIR%\" >nul 2>&1\r\n\
>>\"%LOGDIR%\\agent.log\" echo [%DATE% %TIME%] NVIDIA driver missing (nvcuda.dll): install Game Ready/Studio driver for GPU jobs\r\n\
exit /b 0\r\n";

    fs::write(install.join("scalattice-run.cmd"), run_cmd)?;

    for (name, content) in [
        ("launch-tray.vbs", LAUNCH_TRAY_VBS),
        ("launch-tray-interactive.vbs", LAUNCH_TRAY_INTERACTIVE_VBS),
        ("launch-background.vbs", LAUNCH_BACKGROUND_VBS),
        (
            "launch-background-delayed.vbs",
            LAUNCH_BACKGROUND_DELAYED_VBS,
        ),
        ("launch-watchdog.vbs", LAUNCH_WATCHDOG_VBS),
        (
            "launch-restart-after-exit.vbs",
            LAUNCH_RESTART_AFTER_EXIT_VBS,
        ),
    ] {
        fs::write(install.join(name), content)?;
    }

    refresh_startup_shortcuts()?;

    Ok(())
}

// Keep in sync with installer/windows/launch-*.vbs
const LAUNCH_TRAY_VBS: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
If Not fso.FolderExists(install) Then install = fso.GetParentFolderName(WScript.ScriptFullName)
lib = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\lib")
If Not fso.FolderExists(lib) Then lib = install & "\lib"
If Not CudaRuntimeOk(fso, lib, install) Then
  LogCudaMissing sh, fso, lib
  MsgBox "Scalattice Agent cannot start because the CUDA 12 runtime is missing." & vbCrLf & vbCrLf & _
    "Expected under:" & vbCrLf & "  " & lib & vbCrLf & vbCrLf & _
    "Reinstall Scalattice Agent from https://scalattice.cloud", _
    vbCritical, "Scalattice Agent"
  WScript.Quit 1
End If
Set env = sh.Environment("PROCESS")
env("SCALATTICE_TRAY_HIDDEN") = "1"
env("SCALATTICE_TRAY") = "1"
env("PATH") = install & ";" & lib & ";" & env("PATH")
sh.CurrentDirectory = install
exe = install & "\scalattice-tray.exe"
If Not fso.FileExists(exe) Then exe = install & "\scalattice-agent.exe"
sh.Run """" & exe & """ tray", 0, False

Function CudaRuntimeOk(fso, lib, install)
  Dim names, i, name
  names = Array("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
  For i = 0 To UBound(names)
    name = names(i)
    If Not fso.FileExists(lib & "\" & name) And Not fso.FileExists(install & "\" & name) Then
      CudaRuntimeOk = False
      Exit Function
    End If
  Next
  CudaRuntimeOk = True
End Function

Sub LogCudaMissing(sh, fso, lib)
  Dim logDir, logPath, ts, stream
  On Error Resume Next
  logDir = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\logs")
  If Not fso.FolderExists(logDir) Then fso.CreateFolder logDir
  logPath = logDir & "\agent.log"
  ts = Now
  Set stream = fso.OpenTextFile(logPath, 8, True)
  stream.WriteLine "[" & ts & "] CUDA runtime missing under " & lib & ": reinstall Scalattice Agent"
  stream.Close
  On Error Goto 0
End Sub
"#;

const LAUNCH_TRAY_INTERACTIVE_VBS: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
If Not fso.FolderExists(install) Then install = fso.GetParentFolderName(WScript.ScriptFullName)
lib = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\lib")
If Not fso.FolderExists(lib) Then lib = install & "\lib"
If Not CudaRuntimeOk(fso, lib, install) Then
  LogCudaMissing sh, fso, lib
  MsgBox "Scalattice Agent cannot start because the CUDA 12 runtime is missing." & vbCrLf & vbCrLf & _
    "Expected under:" & vbCrLf & "  " & lib & vbCrLf & vbCrLf & _
    "Reinstall Scalattice Agent from https://scalattice.cloud", _
    vbCritical, "Scalattice Agent"
  WScript.Quit 1
End If
Set env = sh.Environment("PROCESS")
env("SCALATTICE_TRAY_OPEN") = "1"
env("SCALATTICE_TRAY") = "1"
env("PATH") = install & ";" & lib & ";" & env("PATH")
sh.CurrentDirectory = install
exe = install & "\scalattice-tray.exe"
If Not fso.FileExists(exe) Then exe = install & "\scalattice-agent.exe"
sh.Run """" & exe & """ tray --open", 0, False

Function CudaRuntimeOk(fso, lib, install)
  Dim names, i, name
  names = Array("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
  For i = 0 To UBound(names)
    name = names(i)
    If Not fso.FileExists(lib & "\" & name) And Not fso.FileExists(install & "\" & name) Then
      CudaRuntimeOk = False
      Exit Function
    End If
  Next
  CudaRuntimeOk = True
End Function

Sub LogCudaMissing(sh, fso, lib)
  Dim logDir, logPath, ts, stream
  On Error Resume Next
  logDir = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\logs")
  If Not fso.FolderExists(logDir) Then fso.CreateFolder logDir
  logPath = logDir & "\agent.log"
  ts = Now
  Set stream = fso.OpenTextFile(logPath, 8, True)
  stream.WriteLine "[" & ts & "] CUDA runtime missing under " & lib & ": reinstall Scalattice Agent"
  stream.Close
  On Error Goto 0
End Sub
"#;

// Crash/wedge recovery: OS watchdog every 2 minutes (scalattice-agent watchdog)
// plus the tray watchdog. Linux uses systemd Restart=always + a timer; macOS
// uses KeepAlive + a StartInterval LaunchAgent. Do not host the agent in cmd.exe.
const LAUNCH_BACKGROUND_VBS: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
If Not fso.FolderExists(install) Then install = fso.GetParentFolderName(WScript.ScriptFullName)
lib = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\lib")
If Not fso.FolderExists(lib) Then lib = install & "\lib"
If Not CudaRuntimeOk(fso, lib, install) Then
  LogCudaMissing sh, fso, lib
End If
Set env = sh.Environment("PROCESS")
env("SCALATTICE_BACKGROUND") = "1"
env("PATH") = install & ";" & lib & ";" & env("PATH")
sh.CurrentDirectory = install
sh.Run """" & install & "\scalattice-agent.exe"" foreground", 0, False

Function CudaRuntimeOk(fso, lib, install)
  Dim names, i, name
  names = Array("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")
  For i = 0 To UBound(names)
    name = names(i)
    If Not fso.FileExists(lib & "\" & name) And Not fso.FileExists(install & "\" & name) Then
      CudaRuntimeOk = False
      Exit Function
    End If
  Next
  CudaRuntimeOk = True
End Function

Sub LogCudaMissing(sh, fso, lib)
  Dim logDir, logPath, ts, stream
  On Error Resume Next
  logDir = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\logs")
  If Not fso.FolderExists(logDir) Then fso.CreateFolder logDir
  logPath = logDir & "\agent.log"
  ts = Now
  Set stream = fso.OpenTextFile(logPath, 8, True)
  stream.WriteLine "[" & ts & "] CUDA runtime missing under " & lib & ": starting agent anyway (Vulkan/CPU)"
  stream.Close
  On Error Goto 0
End Sub
"#;

/// Delayed second chance after logon (slow disks / Fast Startup). Mutex prevents doubles.
const LAUNCH_BACKGROUND_DELAYED_VBS: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
If Not fso.FolderExists(install) Then install = fso.GetParentFolderName(WScript.ScriptFullName)
target = install & "\launch-background.vbs"
If Not fso.FileExists(target) Then WScript.Quit 0
WScript.Sleep 45000
sh.Run "wscript.exe //nologo """ & target & """", 0, False
"#;

/// Remote-control restart helper: wait for the dying agent PID, then start a
/// fresh background process (and tray if needed). Avoids taskkill-of-self.
const LAUNCH_RESTART_AFTER_EXIT_VBS: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
If WScript.Arguments.Count < 1 Then WScript.Quit 1
pid = WScript.Arguments(0)
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
If Not fso.FolderExists(install) Then install = fso.GetParentFolderName(WScript.ScriptFullName)
bg = install & "\launch-background.vbs"
tray = install & "\launch-tray.vbs"
' Cap wait so a stuck PID cannot hang forever (~60s).
For i = 1 To 240
  If Not ProcessExists(pid) Then Exit For
  WScript.Sleep 250
Next
WScript.Sleep 400
If fso.FileExists(bg) Then
  sh.Run "wscript.exe //nologo """ & bg & """", 0, False
End If
WScript.Sleep 600
If fso.FileExists(tray) Then
  sh.Run "wscript.exe //nologo """ & tray & """", 0, False
End If

Function ProcessExists(pid)
  Dim shell, exec, out
  On Error Resume Next
  Set shell = CreateObject("WScript.Shell")
  Set exec = shell.Exec("tasklist /FI ""PID eq " & pid & """ /NH")
  out = ""
  If Not exec Is Nothing Then out = exec.StdOut.ReadAll
  On Error Goto 0
  ProcessExists = (InStr(1, out, CStr(pid), 1) > 0)
End Function
"#;

const LAUNCH_WATCHDOG_VBS: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
If Not fso.FolderExists(install) Then install = fso.GetParentFolderName(WScript.ScriptFullName)
exe = install & "\scalattice-agent.exe"
If Not fso.FileExists(exe) Then WScript.Quit 0
sh.Run """" & exe & """ watchdog", 0, False
"#;

const STARTUP_AGENT_VBS_CONTENT: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
target = install & "\launch-background.vbs"
If Not fso.FileExists(target) Then WScript.Quit 0
sh.Run "wscript.exe //nologo """ & target & """", 0, False
"#;

const STARTUP_TRAY_VBS_CONTENT: &str = r#"Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
install = sh.ExpandEnvironmentStrings("%LOCALAPPDATA%\Scalattice\bin")
target = install & "\launch-tray.vbs"
If Not fso.FileExists(target) Then WScript.Quit 0
sh.Run "wscript.exe //nologo """ & target & """", 0, False
"#;

fn schtasks_available() -> bool {
    Command::new("schtasks")
        .arg("/?")
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn startup_dir() -> Result<PathBuf> {
    let appdata = std::env::var("APPDATA").context("APPDATA is not set")?;
    Ok(PathBuf::from(appdata)
        .join("Microsoft")
        .join("Windows")
        .join("Start Menu")
        .join("Programs")
        .join("Startup"))
}

fn autostart_configured() -> bool {
    startup_agent_shortcut_exists() || task_exists() || run_key_agent_exists() || boot_task_exists()
}

fn task_exists() -> bool {
    Command::new("schtasks")
        .args(["/Query", "/TN", TASK_NAME])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn boot_task_exists() -> bool {
    Command::new("schtasks")
        .args(["/Query", "/TN", TASK_NAME_BOOT])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn tray_task_exists() -> bool {
    Command::new("schtasks")
        .args(["/Query", "/TN", TRAY_TASK_NAME])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn startup_agent_shortcut_exists() -> bool {
    startup_dir()
        .map(|d| d.join(STARTUP_AGENT_VBS).is_file())
        .unwrap_or(false)
}

fn startup_tray_shortcut_exists() -> bool {
    startup_dir()
        .map(|d| d.join(STARTUP_TRAY_VBS).is_file())
        .unwrap_or(false)
}

fn ensure_agent_autostart_registered() -> Result<()> {
    if crate::config::update_smoke_test() {
        // Do not overwrite the host runner's Startup / schtasks / Run key.
        return Ok(());
    }
    // Triple rail + delayed retry + boot-before-login. Global\ScalatticeAgentBackground
    // mutex prevents double-start across Session 0 (boot) and interactive logon.
    sync_launch_scripts()?;
    let _ = write_boot_runner_script();
    install_startup_agent_shortcut()?;
    let _ = install_run_key_agent();
    let _ = try_create_scheduled_task();
    let _ = try_create_retry_task();
    let _ = ensure_boot_start_registered();

    if startup_agent_shortcut_exists()
        || task_exists()
        || run_key_agent_exists()
        || boot_task_exists()
    {
        Ok(())
    } else {
        bail!("failed to register agent autostart (Startup / Task / Run / Boot)")
    }
}

/// Write a boot launcher that pins this user's profile paths so SYSTEM (Session 0)
/// can load the same token, models, and CUDA libs before anyone signs in.
fn write_boot_runner_script() -> Result<PathBuf> {
    let install = install_dir()?;
    fs::create_dir_all(&install)?;
    let userprofile = std::env::var("USERPROFILE").context("USERPROFILE is not set")?;
    let localappdata = std::env::var("LOCALAPPDATA")
        .unwrap_or_else(|_| format!("{}\\AppData\\Local", userprofile.trim_end_matches('\\')));
    let appdata = std::env::var("APPDATA")
        .unwrap_or_else(|_| format!("{}\\AppData\\Roaming", userprofile.trim_end_matches('\\')));
    let lib = lib_dir().unwrap_or_else(|_| install.join("lib"));
    let exe = install.join("scalattice-agent.exe");

    let homedrive = userprofile.chars().take(2).collect::<String>();
    let homepath = if userprofile.len() > 2 {
        userprofile[2..].to_string()
    } else {
        String::new()
    };

    let script = format!(
        "@echo off\r\n\
setlocal\r\n\
rem Generated by Scalattice: starts the agent at boot before interactive login.\r\n\
set \"USERPROFILE={userprofile}\"\r\n\
set \"HOMEDRIVE={homedrive}\"\r\n\
set \"HOMEPATH={homepath}\"\r\n\
set \"LOCALAPPDATA={localappdata}\"\r\n\
set \"APPDATA={appdata}\"\r\n\
set \"SCALATTICE_BACKGROUND=1\"\r\n\
set \"PATH={install};{lib};%PATH%\"\r\n\
cd /d \"{install}\"\r\n\
\"{exe}\" foreground\r\n\
",
        userprofile = userprofile,
        homedrive = homedrive,
        homepath = homepath,
        localappdata = localappdata,
        appdata = appdata,
        install = install.display(),
        lib = lib.display(),
        exe = exe.display(),
    );

    let path = install.join("run-boot.cmd");
    fs::write(&path, script).with_context(|| format!("write {}", path.display()))?;
    Ok(path)
}

/// Keep the boot runner script fresh. Never recreate the SYSTEM task from normal
/// launches: `/Create /RU SYSTEM` elevates and pops UAC on every sign-in.
fn ensure_boot_start_registered() -> Result<()> {
    let _ = write_boot_runner_script()?;
    Ok(())
}

fn try_create_boot_task() -> Result<()> {
    let cmd = write_boot_runner_script()?;
    if !cmd.is_file() {
        bail!("boot runner missing at {}", cmd.display());
    }
    let tr = format!("cmd.exe /c \"{}\"", cmd.display());
    let output = Command::new("schtasks")
        .args([
            "/Create",
            "/TN",
            TASK_NAME_BOOT,
            "/TR",
            &tr,
            "/SC",
            "ONSTART",
            "/RU",
            "SYSTEM",
            "/RL",
            "HIGHEST",
            "/F",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .context("failed to run schtasks for boot task")?;

    if output.status.success() || boot_task_exists() {
        relax_task_power_conditions(TASK_NAME_BOOT);
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("Access is denied") || stderr.contains("denied") {
        bail!("schtasks boot task access denied (elevation required)");
    }
    bail!("schtasks boot task failed: {}", stderr.trim());
}

/// One-shot elevated registration (set-token / tray Save). Never call from boot or
/// background watchdog: that re-prompts UAC on every sign-in.
pub fn install_boot_start_elevated() -> Result<()> {
    write_boot_runner_script()?;
    if boot_task_exists() {
        println!("Scalattice Agent already starts at Windows boot (before sign-in).");
        return Ok(());
    }
    try_create_boot_task()?;
    if let Ok(marker) = install_dir().map(|d| d.join("boot-uac-attempted")) {
        let _ = fs::remove_file(marker);
    }
    println!("Scalattice Agent will now start at Windows boot (before sign-in).");
    Ok(())
}

/// Interactive path only: if the boot task is missing, ask for admin once.
pub fn ensure_boot_start_interactive() -> Result<()> {
    if crate::config::update_smoke_test() {
        return Ok(());
    }
    let _ = write_boot_runner_script()?;
    if boot_task_exists() {
        return Ok(());
    }
    if try_create_boot_task().is_ok() {
        return Ok(());
    }
    let marker = install_dir().ok().map(|d| d.join("boot-uac-attempted"));
    if marker.as_ref().is_some_and(|p| p.is_file()) {
        return Ok(());
    }
    if let Some(path) = &marker {
        let _ = fs::write(path, b"1");
    }
    let _ = request_elevated_boot_install();
    Ok(())
}

fn request_elevated_boot_install() -> Result<()> {
    let bin = resolve_agent_binary()?;
    // PowerShell Start-Process -Verb RunAs shows UAC; wait so set-token can detect success.
    let ps = format!(
        "Start-Process -FilePath '{}' -ArgumentList 'install-boot-start' -Verb RunAs -Wait",
        bin.display().to_string().replace('\'', "''")
    );
    let _ = Command::new("powershell")
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", &ps])
        .creation_flags(CREATE_NO_WINDOW)
        .status();
    Ok(())
}

fn ensure_tray_autostart_registered() -> Result<()> {
    // Tray stays Startup-primary; also keep ONLOGON task as backup.
    install_startup_tray_shortcut()?;
    let _ = try_create_tray_task();
    if startup_tray_shortcut_exists() || tray_task_exists() {
        Ok(())
    } else {
        bail!("failed to register tray autostart")
    }
}

fn try_create_scheduled_task() -> Result<()> {
    let vbs = install_dir()?.join("launch-background.vbs");
    if !vbs.is_file() {
        bail!("failed to write {}", vbs.display());
    }

    let tr = format!("wscript.exe //nologo \"{}\"", vbs.display());
    let output = Command::new("schtasks")
        .args([
            "/Create", "/TN", TASK_NAME, "/TR", &tr, "/SC", "ONLOGON", "/RL", "LIMITED", "/F",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .context("failed to run schtasks")?;

    if output.status.success() || task_exists() {
        relax_task_power_conditions(TASK_NAME);
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("Access is denied") || stderr.contains("denied") {
        bail!("schtasks access denied");
    }

    bail!("schtasks failed: {}", stderr.trim());
}

fn try_create_retry_task() -> Result<()> {
    let vbs = install_dir()?.join("launch-watchdog.vbs");
    if !vbs.is_file() {
        bail!("failed to write {}", vbs.display());
    }

    let tr = format!("wscript.exe //nologo \"{}\"", vbs.display());
    let output = Command::new("schtasks")
        .args([
            "/Create",
            "/TN",
            TASK_NAME_RETRY,
            "/TR",
            &tr,
            "/SC",
            "MINUTE",
            "/MO",
            "2",
            "/RL",
            "LIMITED",
            "/F",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .context("failed to create retry scheduled task")?;

    if output.status.success() || retry_task_exists() {
        relax_task_power_conditions(TASK_NAME_RETRY);
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("Access is denied") || stderr.contains("denied") {
        bail!("schtasks access denied");
    }

    bail!("failed to register retry task: {}", stderr.trim());
}

/// `schtasks /Create` leaves Task Scheduler's default power conditions on: "don't
/// start on battery" and "stop if switching to battery". On a laptop that means the
/// 2-minute watchdog (and the logon/boot launchers) silently never run while
/// unplugged, so an agent that exits after a network drop / wedge stays dead for
/// hours. Relax those conditions and let missed runs fire as soon as possible.
/// Best-effort: ignored when the task is not ours to modify (e.g. SYSTEM boot task
/// outside an elevated session).
fn relax_task_power_conditions(task_name: &str) {
    let ps = format!(
        "Set-ScheduledTask -TaskName '{}' -Settings (New-ScheduledTaskSettingsSet \
         -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable)",
        task_name.replace('\'', "''")
    );
    let _ = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", &ps])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status();
}

fn retry_task_exists() -> bool {
    Command::new("schtasks")
        .args(["/Query", "/TN", TASK_NAME_RETRY])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn install_run_key_agent() -> Result<()> {
    let vbs = install_dir()?.join("launch-background.vbs");
    if !vbs.is_file() {
        bail!("launch-background.vbs missing");
    }
    let value = format!("wscript.exe //nologo \"{}\"", vbs.display());
    let output = Command::new("reg")
        .args([
            "add",
            RUN_KEY_PATH,
            "/v",
            RUN_KEY_AGENT,
            "/t",
            "REG_SZ",
            "/d",
            &value,
            "/f",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .context("failed to write HKCU Run key")?;
    if output.status.success() || run_key_agent_exists() {
        return Ok(());
    }
    bail!(
        "reg add failed: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
}

fn remove_run_key_agent() {
    let _ = Command::new("reg")
        .args(["delete", RUN_KEY_PATH, "/v", RUN_KEY_AGENT, "/f"])
        .creation_flags(CREATE_NO_WINDOW)
        .output();
}

fn run_key_agent_exists() -> bool {
    Command::new("reg")
        .args(["query", RUN_KEY_PATH, "/v", RUN_KEY_AGENT])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn try_create_tray_task() -> Result<()> {
    let vbs = install_dir()?.join("launch-tray.vbs");
    if !vbs.is_file() {
        bail!("failed to write {}", vbs.display());
    }

    let tr = format!("wscript.exe //nologo \"{}\"", vbs.display());
    let output = Command::new("schtasks")
        .args([
            "/Create",
            "/TN",
            TRAY_TASK_NAME,
            "/TR",
            &tr,
            "/SC",
            "ONLOGON",
            "/RL",
            "LIMITED",
            "/F",
        ])
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .context("failed to create tray scheduled task")?;

    if output.status.success() || tray_task_exists() {
        relax_task_power_conditions(TRAY_TASK_NAME);
        return Ok(());
    }

    let stderr = String::from_utf8_lossy(&output.stderr);
    if stderr.contains("Access is denied") || stderr.contains("denied") {
        bail!("schtasks access denied");
    }

    bail!("failed to register tray task: {}", stderr.trim());
}

fn install_startup_agent_shortcut() -> Result<()> {
    write_startup_shortcut(STARTUP_AGENT_VBS, STARTUP_AGENT_VBS_CONTENT)
}

fn install_startup_tray_shortcut() -> Result<()> {
    write_startup_shortcut(STARTUP_TRAY_VBS, STARTUP_TRAY_VBS_CONTENT)
}

fn write_startup_shortcut(name: &str, content: &str) -> Result<()> {
    let startup = startup_dir()?;
    fs::create_dir_all(&startup)?;
    let dest = startup.join(name);
    fs::write(&dest, content).with_context(|| format!("failed to install {}", dest.display()))?;
    Ok(())
}

fn refresh_startup_shortcuts() -> Result<()> {
    if startup_agent_shortcut_exists() {
        install_startup_agent_shortcut()?;
    }
    if startup_tray_shortcut_exists() {
        install_startup_tray_shortcut()?;
    }
    Ok(())
}

fn remove_startup_shortcuts() {
    if let Ok(startup) = startup_dir() {
        let _ = fs::remove_file(startup.join(STARTUP_AGENT_VBS));
        let _ = fs::remove_file(startup.join(STARTUP_TRAY_VBS));
    }
}

/// `CommandExt::inherit_handles` is still unstable (rustc 1.98). Clearing
/// HANDLE_FLAG_INHERIT on this process's stdio is the stable equivalent: a
/// piped parent (CI `communicate()`, shells) then gets EOF when we exit,
/// instead of waiting for the detached agent to die.
pub(crate) fn prevent_stdio_handle_inheritance() {
    use windows_sys::Win32::Foundation::{
        SetHandleInformation, HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::System::Console::{
        GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
    };
    unsafe {
        for id in [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE] {
            let handle = GetStdHandle(id);
            if handle != INVALID_HANDLE_VALUE && !handle.is_null() {
                let _ = SetHandleInformation(handle, HANDLE_FLAG_INHERIT, 0);
            }
        }
    }
}

fn spawn_detached(cmd: &mut Command) -> Result<std::process::Child> {
    prevent_stdio_handle_inheritance();
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        // Do not use CREATE_BREAKAWAY_FROM_JOB: GitHub Actions job objects
        // reject it with ERROR_ACCESS_DENIED (5).
        .creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS)
        .spawn()
        .context("failed to spawn detached process")
}

fn spawn_background_detached() -> Result<()> {
    if crate::config::update_smoke_test() {
        return spawn_foreground_exe();
    }
    let vbs = install_dir()?.join("launch-background.vbs");
    if vbs.is_file() {
        spawn_detached(Command::new("wscript.exe").args(["//nologo", &vbs.display().to_string()]))?;
        return Ok(());
    }

    spawn_foreground_exe()
}

fn spawn_foreground_exe() -> Result<()> {
    let bin = resolve_agent_binary()?;
    let lib = lib_dir().unwrap_or_else(|_| {
        bin.parent()
            .unwrap_or(std::path::Path::new("."))
            .to_path_buf()
    });
    let install = install_dir().unwrap_or_else(|_| {
        bin.parent()
            .unwrap_or(std::path::Path::new("."))
            .to_path_buf()
    });
    let path = format!(
        "{};{};{}",
        install.display(),
        lib.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    spawn_detached(
        Command::new(&bin)
            .arg("foreground")
            .env("SCALATTICE_BACKGROUND", "1")
            .env("PATH", path)
            .current_dir(&install),
    )?;
    Ok(())
}

fn launch_tray_if_needed() -> Result<()> {
    if tray_instance_running() {
        activate_tray_window();
        return Ok(());
    }

    let vbs = install_dir()?.join("launch-tray.vbs");
    Command::new("wscript.exe")
        .args(["//nologo", &vbs.display().to_string()])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .context("failed to launch tray")?;
    Ok(())
}

fn activate_tray_window() {
    let title: Vec<u16> = "Scalattice Agent\0".encode_utf16().collect();
    unsafe {
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            FindWindowW, SetForegroundWindow, ShowWindow, SW_RESTORE, SW_SHOW,
        };
        let hwnd = FindWindowW(std::ptr::null(), title.as_ptr());
        if !hwnd.is_null() {
            ShowWindow(hwnd, SW_RESTORE);
            ShowWindow(hwnd, SW_SHOW);
            let _ = SetForegroundWindow(hwnd);
        }
    }
}

fn tray_instance_running() -> bool {
    let name: Vec<u16> = "ScalatticeAgentTray\0".encode_utf16().collect();
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS};
        use windows_sys::Win32::System::Threading::CreateMutexW;

        let handle = CreateMutexW(std::ptr::null(), 1, name.as_ptr());
        if handle.is_null() {
            return false;
        }
        let already = GetLastError() == ERROR_ALREADY_EXISTS;
        CloseHandle(handle);
        already
    }
}
