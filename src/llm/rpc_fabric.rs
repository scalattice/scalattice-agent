//! Cross-machine Lattice shard fabric via llama.cpp GGML RPC.
//!
//! Peer agents expose a LAN-only RPC endpoint (GPU as a remote ggml device).
//! The pod coordinator registers those endpoints, then loads one model across
//! local + remote devices so every member works the same forward pass.
//!
//! Symbols are resolved through the RPC backend's `get_proc_address` (same
//! pattern as llama.cpp `add_rpc_devices`) so we do not hard-link when
//! `GGML_RPC` was off at build time — `supports_rpc()` simply stays false.

use anyhow::{bail, Context, Result};
use llama_cpp_sys_2::{
    ggml_backend_dev_count, ggml_backend_dev_get, ggml_backend_dev_name, ggml_backend_dev_t,
    ggml_backend_load_all, ggml_backend_reg_by_name, ggml_backend_reg_get_proc_address,
    ggml_backend_register, ggml_backend_reg_t, llama_supports_rpc,
};
use std::ffi::{c_char, c_void, CStr, CString};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use tracing::{info, warn};

const DEFAULT_RPC_PORT: u16 = 50_052;

type RpcAddServerFn = unsafe extern "C" fn(*const c_char) -> ggml_backend_reg_t;
type RpcStartServerFn = unsafe extern "C" fn(
    *const c_char,
    *const c_char,
    usize,
    usize,
    *mut ggml_backend_dev_t,
);

static LISTENER_STARTED: AtomicBool = AtomicBool::new(false);
static SHARD_COORDINATOR: AtomicBool = AtomicBool::new(false);
static ADVERTISED: OnceLock<Mutex<Option<String>>> = OnceLock::new();
static PEERS_ATTACHED: OnceLock<Mutex<Vec<String>>> = OnceLock::new();

fn advertised_slot() -> &'static Mutex<Option<String>> {
    ADVERTISED.get_or_init(|| Mutex::new(None))
}

fn peers_slot() -> &'static Mutex<Vec<String>> {
    PEERS_ATTACHED.get_or_init(|| Mutex::new(Vec::new()))
}

/// Load dynamic ggml modules before probing RPC. `load_backends_from_path` is
/// idempotent (already-loaded backend names are skipped), unlike the embedded
/// loader's first-directory-wins Once — the main process may probe RPC before
/// slot workers choose their CUDA directory.
fn load_dynamic_backends_for_rpc() {
    #[cfg(feature = "dynamic-backends")]
    {
        let mut dirs = Vec::new();
        if let Ok(lib) = crate::paths::lib_dir() {
            dirs.push(lib.join("backends"));
            dirs.push(lib);
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                dirs.push(parent.join("../lib/scalattice/backends"));
                dirs.push(parent.join("../lib/scalattice"));
            }
        }
        for dir in dirs {
            if dir.is_dir() {
                llama_cpp_2::llama_backend::load_backends_from_path(&dir);
            }
        }
        llama_cpp_2::llama_backend::load_backends();
    }
}

/// True when this binary's llama.cpp build loaded an RPC backend.
pub fn supports_rpc() -> bool {
    unsafe {
        load_dynamic_backends_for_rpc();
        ggml_backend_load_all();
        llama_supports_rpc()
    }
}

/// LAN endpoint this agent advertises (`host:port`), if the RPC listener is up.
pub fn advertised_endpoint() -> Option<String> {
    advertised_slot()
        .lock()
        .ok()
        .and_then(|g| g.clone())
}

fn rpc_reg() -> Result<ggml_backend_reg_t> {
    unsafe {
        ggml_backend_load_all();
        let name = CString::new("RPC").context("rpc backend name")?;
        let reg = ggml_backend_reg_by_name(name.as_ptr());
        if reg.is_null() {
            bail!("rpc_backend_missing (build with GGML_RPC=ON)");
        }
        Ok(reg)
    }
}

fn proc_address(reg: ggml_backend_reg_t, name: &str) -> Result<*mut c_void> {
    let c_name = CString::new(name).context("rpc proc name")?;
    let ptr = unsafe { ggml_backend_reg_get_proc_address(reg, c_name.as_ptr()) };
    if ptr.is_null() {
        bail!("rpc_proc_missing:{name}");
    }
    Ok(ptr)
}

fn rpc_port() -> u16 {
    std::env::var("SCALATTICE_RPC_PORT")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .filter(|p: &u16| *p > 0)
        .unwrap_or(DEFAULT_RPC_PORT)
}

/// Prefer explicit advertise, else RFC1918 address used to reach the lab WS host,
/// else UDP-trick private IPv4.
pub fn discover_lan_ipv4() -> Option<Ipv4Addr> {
    if let Ok(raw) = std::env::var("SCALATTICE_RPC_ADVERTISE") {
        let host = raw.trim().split(':').next().unwrap_or("").trim();
        if let Ok(ip) = host.parse::<Ipv4Addr>() {
            if is_rfc1918_or_loopback(ip) {
                return Some(ip);
            }
        }
    }
    if let Ok(ws) = std::env::var("SCALATTICE_WS_URL") {
        if let Ok(url) = url::Url::parse(ws.trim()) {
            if let Some(host) = url.host_str() {
                if let Ok(peer) = host.parse::<Ipv4Addr>() {
                    if let Some(local) = udp_local_toward(peer) {
                        // A coordinator's loopback WS does not mean peers can
                        // reach its RPC listener on loopback. Advertise the LAN
                        // interface; explicit loopback remains an opt-in above.
                        if is_rfc1918(local) {
                            return Some(local);
                        }
                        if local.is_loopback() && peer.is_loopback() {
                            if let Some(lan) = discover_primary_lan_ipv4() {
                                return Some(lan);
                            }
                            return Some(local);
                        }
                    }
                }
            }
        }
    }
    discover_primary_lan_ipv4()
}

fn discover_primary_lan_ipv4() -> Option<Ipv4Addr> {
    // Fall back: any private address we can bind toward a LAN probe.
    for probe in [
        Ipv4Addr::new(192, 168, 0, 1),
        Ipv4Addr::new(10, 0, 0, 1),
        Ipv4Addr::new(172, 16, 0, 1),
    ] {
        if let Some(local) = udp_local_toward(probe) {
            if is_rfc1918(local) {
                return Some(local);
            }
        }
    }
    None
}

fn udp_local_toward(peer: Ipv4Addr) -> Option<Ipv4Addr> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect(SocketAddr::new(IpAddr::V4(peer), 9)).ok()?;
    match sock.local_addr().ok()?.ip() {
        IpAddr::V4(v4) => Some(v4),
        _ => None,
    }
}

fn is_rfc1918(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    o[0] == 10 || (o[0] == 172 && (16..=31).contains(&o[1])) || (o[0] == 192 && o[1] == 168)
}

fn is_rfc1918_or_loopback(ip: Ipv4Addr) -> bool {
    ip.is_loopback() || is_rfc1918(ip)
}

/// Localhost GGML-RPC for fabric termination is on whenever the backend
/// supports RPC and we are not in the forbidden "insecure on cloud" state.
/// Naked LAN listen still requires [`crate::llm::shard_fabric::rpc_insecure_allowed`].
pub fn rpc_listen_enabled() -> bool {
    !crate::llm::shard_fabric::rpc_insecure_on_cloud()
}

/// Start the LAN RPC listener once (dedicated thread; `start_server` blocks).
/// Returns the advertised `host:port` when ready (or already running).
pub fn ensure_listener() -> Option<String> {
    if let Some(ep) = advertised_endpoint() {
        return Some(ep);
    }
    if !rpc_listen_enabled() {
        return None;
    }
    if !supports_rpc() {
        warn!("lattice RPC requested but GGML_RPC backend is not built/loaded");
        return None;
    }
    let port = rpc_port();
    let insecure_lan = crate::llm::shard_fabric::rpc_insecure_allowed();
    let (listen, advertise) = if insecure_lan {
        let lan = discover_lan_ipv4()?;
        (
            format!("0.0.0.0:{port}"),
            format!("{lan}:{port}"),
        )
    } else {
        // Production / fabric: localhost only — never expose naked GGML-RPC on LAN.
        (
            format!("127.0.0.1:{port}"),
            format!("127.0.0.1:{port}"),
        )
    };

    if LISTENER_STARTED
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return advertised_endpoint().or(Some(advertise));
    }

    let listen_c = match CString::new(listen.clone()) {
        Ok(c) => c,
        Err(err) => {
            warn!(error = %err, "rpc listen endpoint invalid");
            LISTENER_STARTED.store(false, Ordering::SeqCst);
            return None;
        }
    };

    let reg = match rpc_reg() {
        Ok(r) => r,
        Err(err) => {
            warn!(error = %format!("{err:#}"), "rpc listener unavailable");
            LISTENER_STARTED.store(false, Ordering::SeqCst);
            return None;
        }
    };
    let start_ptr = match proc_address(reg, "ggml_backend_rpc_start_server") {
        Ok(p) => p,
        Err(err) => {
            warn!(error = %format!("{err:#}"), "rpc start_server missing");
            LISTENER_STARTED.store(false, Ordering::SeqCst);
            return None;
        }
    };
    let start_fn: RpcStartServerFn = unsafe { std::mem::transmute(start_ptr) };

    // Collect device indices on this thread; re-resolve pointers inside the
    // listener thread (raw ggml_backend_dev_t is !Send).
    // Shard placement is the remote GPU. CPU and duplicate backends advertise
    // system RAM and pull most layers off the card, then the weight upload
    // cannot finish inside the load wall.
    let device_indices: Vec<usize> = rpc_gpu_device_indices();
    if device_indices.is_empty() {
        warn!("rpc listener: no GPU devices to expose");
        LISTENER_STARTED.store(false, Ordering::SeqCst);
        return None;
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let advertise_for_thread = advertise.clone();
    let cache_dir = crate::paths::rpc_tensor_cache_dir();
    if let Err(err) = std::fs::create_dir_all(&cache_dir) {
        warn!(
            path = %cache_dir.display(),
            error = %err,
            "rpc tensor cache dir create failed; hash cache disabled"
        );
        LISTENER_STARTED.store(false, Ordering::SeqCst);
        return None;
    }
    let cache_c = match CString::new(cache_dir.to_string_lossy().as_ref()) {
        Ok(c) => c,
        Err(err) => {
            warn!(error = %err, "rpc cache path invalid");
            LISTENER_STARTED.store(false, Ordering::SeqCst);
            return None;
        }
    };
    // start_server blocks for the process life and retains this pointer.
    let cache_c = Box::leak(Box::new(cache_c));
    thread::Builder::new()
        .name("scalattice-ggml-rpc".into())
        .spawn(move || {
            let mut devices: Vec<ggml_backend_dev_t> = Vec::with_capacity(device_indices.len());
            unsafe {
                for i in device_indices {
                    let dev = ggml_backend_dev_get(i);
                    if !dev.is_null() {
                        devices.push(dev);
                    }
                }
            }
            if devices.is_empty() {
                warn!("rpc listener: devices vanished before start");
                LISTENER_STARTED.store(false, Ordering::SeqCst);
                return;
            }
            let names: Vec<String> = devices
                .iter()
                .map(|dev| {
                    let name = ggml_dev_name(*dev);
                    let desc = ggml_dev_text(*dev, true);
                    if desc.is_empty() {
                        name
                    } else {
                        format!("{name}:{desc}")
                    }
                })
                .collect();
            info!(
                endpoint = %advertise_for_thread,
                listen = %listen_c.to_string_lossy(),
                devices = devices.len(),
                names = %names.join(","),
                cache = %cache_dir.display(),
                "lattice RPC listener starting (hash cache enabled)"
            );
            unsafe {
                start_fn(
                    listen_c.as_ptr(),
                    cache_c.as_ptr(),
                    n_threads,
                    devices.len(),
                    devices.as_mut_ptr(),
                );
            }
            warn!("lattice RPC listener exited");
            LISTENER_STARTED.store(false, Ordering::SeqCst);
            if let Ok(mut g) = advertised_slot().lock() {
                *g = None;
            }
        })
        .ok()?;

    if let Ok(mut g) = advertised_slot().lock() {
        *g = Some(advertise.clone());
    }
    Some(advertise)
}

/// Register remote RPC servers so their devices appear in ggml device lists.
/// Idempotent per process for a given endpoint set.
pub fn attach_peers(peers: &[String]) -> Result<usize> {
    let cleaned: Vec<String> = peers
        .iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if cleaned.is_empty() {
        return Ok(0);
    }
    if !supports_rpc() {
        bail!("rpc_backend_missing (build with GGML_RPC=ON)");
    }
    let reg = rpc_reg()?;
    let add_ptr = proc_address(reg, "ggml_backend_rpc_add_server")?;
    let add_fn: RpcAddServerFn = unsafe { std::mem::transmute(add_ptr) };

    let allow_lan = crate::llm::shard_fabric::rpc_insecure_allowed();
    let mut attached = peers_slot().lock().unwrap_or_else(|e| e.into_inner());
    let mut added = 0usize;
    for ep in &cleaned {
        if attached.iter().any(|a| a == ep) {
            continue;
        }
        if !is_loopback_endpoint(ep) && !allow_lan {
            bail!("rpc_peer_not_localhost:{ep} (enable fabric relay or lab SCALATTICE_RPC_INSECURE)");
        }
        if !is_loopback_endpoint(ep) && crate::llm::shard_fabric::rpc_insecure_on_cloud() {
            bail!("rpc_insecure_on_cloud:{ep}");
        }
        let c_ep = CString::new(ep.as_str()).context("rpc peer endpoint")?;
        let peer_reg = unsafe { add_fn(c_ep.as_ptr()) };
        if peer_reg.is_null() {
            warn!(endpoint = %ep, "rpc add_server returned null");
            continue;
        }
        unsafe { ggml_backend_register(peer_reg) };
        info!(endpoint = %ep, "lattice RPC peer attached");
        attached.push(ep.clone());
        added += 1;
    }
    Ok(added)
}

fn is_loopback_endpoint(ep: &str) -> bool {
    let host = ep.split(':').next().unwrap_or("").trim();
    host == "127.0.0.1" || host.eq_ignore_ascii_case("localhost") || host == "::1" || host == "[::1]"
}

/// Clear remembered peer attachments (does not unload ggml regs — process-lifetime).
/// Callers that tear down a fabric tunnel must also respawn the slot worker;
/// ggml keeps dead RPC sockets for previously `add_server`'d endpoints.
pub fn clear_peer_memory() {
    if let Ok(mut g) = peers_slot().lock() {
        g.clear();
    }
}

/// Mark this worker invoke as a Lattice shard coordinator (local + RPC devices).
pub fn set_shard_coordinator(on: bool) {
    SHARD_COORDINATOR.store(on, Ordering::SeqCst);
}

pub fn is_shard_coordinator() -> bool {
    SHARD_COORDINATOR.load(Ordering::SeqCst)
}

fn ggml_dev_text(dev: ggml_backend_dev_t, description: bool) -> String {
    if dev.is_null() {
        return String::new();
    }
    unsafe {
        let p = if description {
            llama_cpp_sys_2::ggml_backend_dev_description(dev)
        } else {
            ggml_backend_dev_name(dev)
        };
        if p.is_null() {
            return String::new();
        }
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

fn ggml_dev_name(dev: ggml_backend_dev_t) -> String {
    ggml_dev_text(dev, false)
}

/// GPU devices a fabric peer may expose. CUDA wins when present so the same
/// card is not also offered through Vulkan. NVIDIA devices exposed only via
/// Vulkan (e.g. a CPU-slot worker) are skipped — the CUDA slot owns that card.
/// CPU devices stay local.
fn rpc_gpu_device_indices() -> Vec<usize> {
    let n = unsafe { ggml_backend_dev_count() };
    let mut cuda = Vec::new();
    let mut other_gpu = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for i in 0..n {
        let dev = unsafe { ggml_backend_dev_get(i) };
        let name = ggml_dev_name(dev);
        let upper = name.to_ascii_uppercase();
        let desc = ggml_dev_text(dev, true);
        let key = if desc.is_empty() {
            name.clone()
        } else {
            desc.clone()
        };
        if !seen.insert(key) {
            continue;
        }
        if upper.starts_with("CUDA") {
            cuda.push(i);
        } else if upper.starts_with("VULKAN") || upper.starts_with("MTL") {
            // Never advertise NVIDIA through Vulkan when a CUDA backend exists
            // on this process, and never advertise NVIDIA Vulkan alone (CUDA
            // slot / driver owns that card for fabric peers).
            let desc_u = desc.to_ascii_uppercase();
            if desc_u.contains("NVIDIA") || desc_u.contains("GEFORCE") || desc_u.contains("RTX") {
                continue;
            }
            other_gpu.push(i);
        }
    }
    if cuda.is_empty() {
        other_gpu
    } else {
        cuda
    }
}

// RPC backend registrations are named RPC or RPC[endpoint].
fn is_rpc_device(backend: &str, name: &str) -> bool {
    let backend = backend.trim();
    let name = name.trim();
    backend.eq_ignore_ascii_case("RPC")
        || backend.to_ascii_uppercase().starts_with("RPC[")
        || name.to_ascii_uppercase().starts_with("RPC")
}

/// Endpoints currently exposed by registered RPC devices.
pub fn rpc_device_endpoints() -> Vec<String> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter(|d| is_rpc_device(&d.backend, &d.name))
        .map(|d| {
            let desc = d.description.trim().to_string();
            if !desc.is_empty() {
                return desc;
            }
            d.backend
                .trim()
                .strip_prefix("RPC[")
                .and_then(|rest| rest.strip_suffix(']'))
                .unwrap_or("")
                .to_string()
        })
        .filter(|ep| !ep.is_empty())
        .collect()
}

/// ggml device indices whose backend name is RPC (after [`attach_peers`]).
pub fn rpc_device_indices() -> Vec<usize> {
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter(|d| is_rpc_device(&d.backend, &d.name))
        .map(|d| d.index)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpc_backend_name_includes_endpoint() {
        assert!(is_rpc_device("RPC", "RPC0"));
        assert!(is_rpc_device("RPC[127.0.0.1:51630]", "RPC0"));
        assert!(!is_rpc_device("CUDA", "CUDA0"));
    }

    #[test]
    fn rfc1918_helpers() {
        assert!(is_rfc1918(Ipv4Addr::new(192, 168, 0, 85)));
        assert!(is_rfc1918(Ipv4Addr::new(10, 1, 2, 3)));
        assert!(!is_rfc1918(Ipv4Addr::new(8, 8, 8, 8)));
        assert!(is_rfc1918_or_loopback(Ipv4Addr::LOCALHOST));
    }
}
