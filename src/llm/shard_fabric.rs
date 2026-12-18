//! Scalattice Shard Fabric — router-relayed, ticket-gated GPU tunnels.
//!
//! Production path: coordinator dials opaque `fabric://relay/...` URLs through
//! the authenticated agent WebSocket. The router bridges sealed frames to the
//! peer. Peers never learn each other's host addresses.
//!
//! Each fabric session terminates on a localhost GGML-RPC port so existing
//! `ggml_backend_rpc_add_server` keeps working without peer IPs.

use anyhow::{bail, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};
use tracing::{info, warn};

static SLOT_RPC_PORTS: OnceLock<Mutex<HashMap<String, u16>>> = OnceLock::new();
static FABRIC_OUTBOX: OnceLock<Mutex<Vec<serde_json::Value>>> = OnceLock::new();
static FABRIC_EVENTS: OnceLock<Mutex<HashMap<String, FabricInbox>>> = OnceLock::new();
static BRIDGE_SEQ: AtomicU64 = AtomicU64::new(1);
static PEER_SESSIONS: AtomicUsize = AtomicUsize::new(0);
static COORD_TUNNELS: OnceLock<Mutex<Vec<(String, u16)>>> = OnceLock::new();
/// GGML keeps RPC devices for the life of the slot worker. Reuse this port so
/// the next shard job talks to the same devices instead of a closed tunnel.
static LAST_COORD_PORT: AtomicU16 = AtomicU16::new(0);

/// True while this machine is serving a shard peer RPC session.
/// Warm loads must wait: the RPC thread and a local preload share one worker.
pub fn peer_session_active() -> bool {
    PEER_SESSIONS.load(Ordering::SeqCst) > 0
}

/// True while a coordinator tunnel or peer proxy is live, or fabric frames are
/// waiting to go out. Used so shard loads are not silence-killed mid-upload.
pub fn fabric_transfer_busy() -> bool {
    if peer_session_active() {
        return true;
    }
    if outbox()
        .lock()
        .map(|g| !g.is_empty())
        .unwrap_or(false)
    {
        return true;
    }
    coord_tunnels()
        .lock()
        .map(|g| !g.is_empty())
        .unwrap_or(false)
}

struct PeerSessionGuard;

impl Drop for PeerSessionGuard {
    fn drop(&mut self) {
        PEER_SESSIONS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Per-bridge inbound state. Frames are queued: a later frame must not
/// overwrite an unread one, or the GGML-RPC byte stream desynchronizes and
/// the shard load stalls after the handshake.
#[derive(Debug, Default)]
struct FabricInbox {
    ready: bool,
    reject: Option<String>,
    closed: bool,
    frames: VecDeque<Vec<u8>>,
}

#[derive(Debug)]
enum InboxPop {
    Frame(Vec<u8>),
    Closed,
    Empty,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FabricPeer {
    pub relay_url: String,
    pub ticket: String,
    #[serde(default)]
    pub peer_node_id: String,
    #[serde(default)]
    pub slot_ids: Vec<String>,
}

fn slot_ports() -> &'static Mutex<HashMap<String, u16>> {
    SLOT_RPC_PORTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn outbox() -> &'static Mutex<Vec<serde_json::Value>> {
    FABRIC_OUTBOX.get_or_init(|| Mutex::new(Vec::new()))
}

fn coord_tunnels() -> &'static Mutex<Vec<(String, u16)>> {
    COORD_TUNNELS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Close coordinator fabric tunnels after a shard invoke. GGML drops its RPC
/// socket when the last caller returns, then reconnects on the next call.
/// The local tunnel therefore has to accept more than one connection *within*
/// one invoke — across invokes the slot worker is respawned and the tunnel
/// binds a fresh port so ggml does not reuse a dead `add_server` socket.
pub fn close_coordinator_peers() {
    let tunnels = coord_tunnels()
        .lock()
        .map(|mut guard| std::mem::take(&mut *guard))
        .unwrap_or_default();
    for (id, port) in tunnels {
        with_inbox(&id, |entry| entry.closed = true);
        let _ = TcpStream::connect(("127.0.0.1", port));
    }
    // Next open always picks an ephemeral port; do not sticky-reuse.
    LAST_COORD_PORT.store(0, Ordering::SeqCst);
    crate::llm::rpc_fabric::clear_peer_memory();
}

fn bind_coord_listener() -> Result<TcpListener> {
    // Always ephemeral. Reusing the previous job's port makes ggml's process-
    // lifetime RPC device keep a dead TCP socket (send failed, size_to_send=8).
    let listener = TcpListener::bind("127.0.0.1:0").context("fabric local bind")?;
    LAST_COORD_PORT.store(listener.local_addr()?.port(), Ordering::SeqCst);
    Ok(listener)
}

fn connect_local_rpc(local_port: u16) -> Result<TcpStream> {
    let rpc = TcpStream::connect(("127.0.0.1", local_port))
        .with_context(|| format!("connect local rpc :{local_port}"))?;
    rpc.set_read_timeout(Some(Duration::from_millis(200))).ok();
    rpc.set_write_timeout(Some(Duration::from_secs(30))).ok();
    Ok(rpc)
}

fn reconnect_local_rpc(bridge_id: &str, local_port: u16) -> Result<TcpStream> {
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if pop_closed(bridge_id) {
            bail!("fabric_closed_during_rpc_reconnect");
        }
        if Instant::now() > deadline {
            bail!("local_rpc_reconnect_timeout");
        }
        match connect_local_rpc(local_port) {
            Ok(rpc) => return Ok(rpc),
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

fn local_rpc_gone(err: &std::io::Error) -> bool {
    matches!(
        err.kind(),
        std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe
            | std::io::ErrorKind::UnexpectedEof
    )
}

fn io_interrupted(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::Interrupted
}

fn io_retry(err: &std::io::Error) -> bool {
    io_interrupted(err)
        || err.kind() == std::io::ErrorKind::WouldBlock
        || err.kind() == std::io::ErrorKind::TimedOut
}

fn discard_frames(id: &str) {
    with_inbox(id, |entry| entry.frames.clear());
}

/// Fresh local RPC sockets must HELLO before any other command.
/// The coordinator may already have finished HELLO against the cached reply.
fn rehandshake_local_rpc(
    rpc: &mut TcpStream,
    bridge_id: &str,
    hello_req: &[u8],
    hello_rsp: &mut Vec<u8>,
) -> Result<()> {
    if hello_req.len() < 9 || hello_req[0] != RPC_CMD_HELLO {
        bail!("local rpc rehandshake missing hello request");
    }
    rpc.write_all(hello_req)?;
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut rsp = Vec::new();
    let mut buf = [0u8; 4096];
    while Instant::now() < deadline && !pop_closed(bridge_id) {
        match rpc.read(&mut buf) {
            Ok(0) => bail!("local rpc closed during hello"),
            Ok(n) => {
                rsp.extend_from_slice(&buf[..n]);
                if rsp.len() >= 8 {
                    let size = u64::from_le_bytes(rsp[0..8].try_into().unwrap()) as usize;
                    let total = 8usize.saturating_add(size);
                    if rsp.len() >= total {
                        rsp.truncate(total);
                        *hello_rsp = rsp;
                        return Ok(());
                    }
                }
            }
            Err(err) if io_retry(&err) => thread::sleep(Duration::from_millis(5)),
            Err(err) => return Err(err.into()),
        }
    }
    bail!("local rpc hello timeout")
}

fn local_rpc_closed(rpc: &mut TcpStream) -> bool {
    let _ = rpc.set_read_timeout(Some(Duration::from_millis(1)));
    let mut byte = [0u8; 1];
    let closed = match rpc.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(err) if io_retry(&err) => false,
        Err(err) if local_rpc_gone(&err) => true,
        Err(_) => false,
    };
    let _ = rpc.set_read_timeout(Some(Duration::from_millis(200)));
    closed
}

fn inbox() -> &'static Mutex<HashMap<String, FabricInbox>> {
    FABRIC_EVENTS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn with_inbox(id: &str, update: impl FnOnce(&mut FabricInbox)) {
    if let Ok(mut guard) = inbox().lock() {
        update(guard.entry(id.to_string()).or_default());
    }
}

fn pop_closed(id: &str) -> bool {
    let Ok(guard) = inbox().lock() else {
        return false;
    };
    guard
        .get(id)
        .map(|entry| entry.closed || entry.reject.is_some())
        .unwrap_or(false)
}

fn pop_inbox(id: &str) -> InboxPop {
    let Ok(mut guard) = inbox().lock() else {
        return InboxPop::Empty;
    };
    let Some(entry) = guard.get_mut(id) else {
        return InboxPop::Empty;
    };
    if let Some(frame) = entry.frames.pop_front() {
        return InboxPop::Frame(frame);
    }
    if entry.closed || entry.reject.is_some() {
        return InboxPop::Closed;
    }
    InboxPop::Empty
}

/// Record a slot worker's localhost GGML-RPC port (CVD-pinned).
pub fn register_slot_rpc_port(slot_id: &str, port: u16) {
    if let Ok(mut g) = slot_ports().lock() {
        g.insert(slot_id.to_string(), port);
    }
}

pub fn slot_rpc_port(slot_id: &str) -> Option<u16> {
    slot_ports().lock().ok()?.get(slot_id).copied()
}

pub fn any_slot_rpc_port() -> Option<u16> {
    slot_ports().lock().ok()?.values().next().copied()
}

pub fn fabric_ready() -> bool {
    crate::llm::supports_rpc()
        && any_slot_rpc_port().is_some()
        && !rpc_insecure_on_cloud()
        && !rpc_insecure_allowed()
}

/// Naked LAN RPC is lab-only. On cloud WS it is forcibly disabled.
pub fn rpc_insecure_allowed() -> bool {
    let insecure = env_flag("SCALATTICE_RPC_INSECURE");
    if !insecure {
        return false;
    }
    // Dual gate: private-WS lab marker required.
    if !env_flag("SCALATTICE_TEST_ALLOW_PRIVATE_WS") {
        return false;
    }
    !is_cloud_ws()
}

pub fn rpc_insecure_on_cloud() -> bool {
    env_flag("SCALATTICE_RPC_INSECURE") && is_cloud_ws()
}

fn is_cloud_ws() -> bool {
    let ws = std::env::var("SCALATTICE_WS_URL").unwrap_or_default();
    if ws.trim().is_empty() {
        // Default built-in endpoint is cloud.
        return true;
    }
    let lower = ws.to_ascii_lowercase();
    lower.contains("scalattice.cloud")
        || lower.starts_with("wss://")
        || (!lower.contains("127.0.0.1")
            && !lower.contains("localhost")
            && !lower.contains("192.168.")
            && !lower.contains("10.")
            && !lower.contains("[::1]"))
}

fn env_flag(key: &str) -> bool {
    matches!(
        std::env::var(key)
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Drain outbound fabric WS messages for the agent session writer.
pub fn drain_outbox() -> Vec<serde_json::Value> {
    outbox()
        .lock()
        .map(|mut g| std::mem::take(&mut *g))
        .unwrap_or_default()
}

fn enqueue(msg: serde_json::Value) {
    if let Ok(mut g) = outbox().lock() {
        g.push(msg);
    }
}

/// Put unsent fabric messages back in front of anything queued while the send ran.
pub fn requeue_outbox(msgs: Vec<serde_json::Value>) {
    if msgs.is_empty() {
        return;
    }
    if let Ok(mut g) = outbox().lock() {
        let mut rest = std::mem::take(&mut *g);
        *g = msgs;
        g.append(&mut rest);
    }
}

/// Handle inbound fabric_* WS messages from the router.
pub fn handle_router_message(kind: &str, value: &serde_json::Value) -> Result<()> {
    let id = value
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    match kind {
        "fabric_offer" => accept_offer(value)?,
        "fabric_ready" => {
            with_inbox(&id, |entry| entry.ready = true);
        }
        "fabric_reject" => {
            let err = value
                .get("error")
                .and_then(|v| v.as_str())
                .unwrap_or("fabric_reject")
                .to_string();
            with_inbox(&id, |entry| entry.reject = Some(err));
        }
        "fabric_frame" => {
            let data = value.get("data").and_then(|v| v.as_str()).unwrap_or("");
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data)
                .or_else(|_| base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(data))
                .context("fabric_frame_b64")?;
            with_inbox(&id, |entry| entry.frames.push_back(bytes));
        }
        "fabric_close" => {
            with_inbox(&id, |entry| entry.closed = true);
        }
        _ => {}
    }
    Ok(())
}

fn accept_offer(value: &serde_json::Value) -> Result<()> {
    let id = value
        .get("id")
        .and_then(|v| v.as_str())
        .context("fabric_offer_id")?
        .to_string();
    let ticket = value
        .get("ticket")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let slot_ids: Vec<String> = value
        .get("slotIds")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    if rpc_insecure_on_cloud() {
        enqueue(serde_json::json!({
            "type": "fabric_reject",
            "id": id,
            "error": "fabric_insecure_on_cloud"
        }));
        return Ok(());
    }

    // Fabric tickets always require a configured secret (cloud-pushed or lab env).
    if let Err(err) = crate::lattice_ticket::verify_ticket(&ticket, "", "", "") {
        let code = if err.to_string().contains("lattice_ticket_secret_unset") {
            "fabric_ticket_secret_unset"
        } else {
            "fabric_ticket_invalid"
        };
        enqueue(serde_json::json!({
            "type": "fabric_reject",
            "id": id,
            "error": code
        }));
        return Ok(());
    }

    let port = slot_ids
        .iter()
        .find_map(|s| slot_rpc_port(s))
        .or_else(any_slot_rpc_port);
    let Some(port) = port else {
        enqueue(serde_json::json!({
            "type": "fabric_reject",
            "id": id,
            "error": "fabric_no_local_rpc"
        }));
        return Ok(());
    };

    enqueue(serde_json::json!({ "type": "fabric_accept", "id": id }));
    // Kick a non-blocking prime for ready GGUFs so SET_TENSOR_HASH can hit
    // before / during the coordinator weight pass (startup/download also prime).
    for runtime in crate::models::list_cached_runtime_models() {
        if let Some(path) = crate::models::resolve_model_gguf(&runtime) {
            crate::llm::spawn_prime_runtime_model(runtime, path);
        }
    }
    let bridge_id = id.clone();
    thread::Builder::new()
        .name("scalattice-fabric-peer".into())
        .spawn(move || {
            if let Err(err) = peer_proxy_loop(&bridge_id, port) {
                warn!(error = %format!("{err:#}"), id = %bridge_id, "fabric peer proxy ended");
                enqueue(serde_json::json!({
                    "type": "fabric_close",
                    "id": bridge_id
                }));
            }
        })
        .ok();
    Ok(())
}

const RPC_CMD_HELLO: u8 = 14;

fn send_fabric_bytes(bridge_id: &str, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let data = base64::engine::general_purpose::STANDARD.encode(bytes);
    enqueue(serde_json::json!({
        "type": "fabric_frame",
        "id": bridge_id,
        "data": data
    }));
}

fn take_rpc_request(buf: &mut Vec<u8>) -> Option<Vec<u8>> {
    if buf.len() < 9 {
        return None;
    }
    let size = u64::from_le_bytes(buf[1..9].try_into().ok()?) as usize;
    let total = 9usize.checked_add(size)?;
    if buf.len() < total {
        return None;
    }
    Some(buf.drain(..total).collect())
}

fn peer_proxy_loop(bridge_id: &str, local_port: u16) -> Result<()> {
    PEER_SESSIONS.fetch_add(1, Ordering::SeqCst);
    let _guard = PeerSessionGuard;
    let mut rpc = connect_local_rpc(local_port)?;
    info!(id = %bridge_id, port = local_port, "fabric peer connected to local rpc");
    let mut rpc_buf = [0u8; 64 * 1024];
    let mut inbound = Vec::new();
    let mut from_rpc = 0usize;
    let mut to_rpc = 0usize;
    let mut fabric_in = 0usize;
    let mut hello_rsp = Vec::new();
    let mut hello_req = Vec::new();
    let mut hello_rsp_left = 0usize;
    let mut hello_ready = false;
    loop {
        if pop_closed(bridge_id) {
            info!(id = %bridge_id, from_rpc, to_rpc, fabric_in, inbound = inbound.len(), "fabric peer received close");
            break;
        }
        // Pull every queued fabric frame before the local RPC read. That read
        // waits up to 200ms, and one frame per wait cannot carry a weight upload.
        loop {
            match pop_inbox(bridge_id) {
                InboxPop::Frame(bytes) => {
                    fabric_in += bytes.len();
                    inbound.extend_from_slice(&bytes);
                }
                InboxPop::Closed => {
                    info!(id = %bridge_id, from_rpc, to_rpc, fabric_in, inbound = inbound.len(), "fabric peer received close");
                    info!(id = %bridge_id, from_rpc, to_rpc, "fabric peer proxy ended");
                    return Ok(());
                }
                InboxPop::Empty => break,
            }
        }
        while let Some(req) = take_rpc_request(&mut inbound) {
            if req[0] == RPC_CMD_HELLO {
                hello_req = req.clone();
            }
            if req[0] == RPC_CMD_HELLO && hello_ready {
                send_fabric_bytes(bridge_id, &hello_rsp);
                info!(id = %bridge_id, "fabric peer answered rpc hello from the live session");
                continue;
            }
            if local_rpc_closed(&mut rpc) {
                rpc = reconnect_local_rpc(bridge_id, local_port)?;
                hello_ready = false;
                hello_rsp.clear();
                hello_rsp_left = 0;
            }
            if req[0] != RPC_CMD_HELLO && !hello_ready {
                rehandshake_local_rpc(&mut rpc, bridge_id, &hello_req, &mut hello_rsp)?;
                hello_ready = true;
                info!(id = %bridge_id, "fabric peer reopened local rpc with hello");
            }
            if req[0] == RPC_CMD_HELLO {
                hello_ready = false;
                hello_rsp.clear();
                hello_rsp_left = usize::MAX;
            }
            if req.len() > 4096 || req[0] != RPC_CMD_HELLO {
                info!(id = %bridge_id, cmd = req[0], bytes = req.len(), "fabric peer rpc command");
            }
            to_rpc += req.len();
            rpc.write_all(&req)?;
            if req[0] == RPC_CMD_HELLO {
                let deadline = Instant::now() + Duration::from_secs(10);
                while hello_rsp_left > 0 && Instant::now() < deadline && !pop_closed(bridge_id) {
                    match rpc.read(&mut rpc_buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            from_rpc += n;
                            if hello_rsp_left == usize::MAX {
                                hello_rsp.extend_from_slice(&rpc_buf[..n]);
                                if hello_rsp.len() >= 8 {
                                    let size = u64::from_le_bytes(hello_rsp[0..8].try_into().unwrap()) as usize;
                                    let total = 8 + size;
                                    if hello_rsp.len() >= total {
                                        hello_rsp.truncate(total);
                                        hello_rsp_left = 0;
                                        hello_ready = true;
                                    } else {
                                        hello_rsp_left = total - hello_rsp.len();
                                    }
                                }
                            } else {
                                let take = n.min(hello_rsp_left);
                                hello_rsp.extend_from_slice(&rpc_buf[..take]);
                                hello_rsp_left -= take;
                                if hello_rsp_left == 0 {
                                    hello_ready = true;
                                }
                            }
                            send_fabric_bytes(bridge_id, &rpc_buf[..n]);
                        }
                        Err(err) if io_retry(&err) => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(err) => return Err(err.into()),
                    }
                }
            }
        }
        // Keep the local RPC session open. GGML drops its own socket and sends
        // HELLO again on the next call. Answer that HELLO from the live session
        // instead of tearing the server connection down between calls.
        match rpc.read(&mut rpc_buf) {
            Ok(0) => {
                info!(id = %bridge_id, from_rpc, to_rpc, "fabric peer local rpc closed; reconnecting");
                rpc = reconnect_local_rpc(bridge_id, local_port)?;
                hello_ready = false;
                hello_rsp.clear();
                hello_rsp_left = 0;
                info!(id = %bridge_id, port = local_port, "fabric peer reconnected to local rpc");
                continue;
            }
            Ok(n) => {
                from_rpc += n;
                if hello_rsp_left > 0 {
                    let take = n.min(hello_rsp_left);
                    hello_rsp.extend_from_slice(&rpc_buf[..take]);
                    hello_rsp_left -= take;
                    if hello_rsp_left == 0 {
                        hello_ready = !hello_rsp.is_empty();
                    }
                }
                send_fabric_bytes(bridge_id, &rpc_buf[..n]);
            }
            Err(err) if io_retry(&err) => {}
            Err(err) if local_rpc_gone(&err) => {
                info!(id = %bridge_id, from_rpc, to_rpc, error = %err, "fabric peer local rpc reset; reconnecting");
                rpc = reconnect_local_rpc(bridge_id, local_port)?;
                hello_ready = false;
                hello_rsp.clear();
                hello_rsp_left = 0;
                info!(id = %bridge_id, port = local_port, "fabric peer reconnected to local rpc");
                continue;
            }
            Err(err) => return Err(err.into()),
        }

        if inbound.len() < 9 {
            thread::sleep(Duration::from_millis(2));
        }
    }
    info!(id = %bridge_id, from_rpc, to_rpc, "fabric peer proxy ended");
    Ok(())
}

/// Open fabric tunnels for coordinator peers; returns localhost `host:port` list
/// suitable for ggml `add_server` (no peer IPs).
pub fn open_coordinator_peers(peers: &[FabricPeer]) -> Result<Vec<String>> {
    if peers.is_empty() {
        return Ok(Vec::new());
    }
    if rpc_insecure_on_cloud() {
        bail!("fabric_insecure_on_cloud");
    }
    let mut out = Vec::with_capacity(peers.len());
    for peer in peers {
        let local = open_one_peer(peer)?;
        out.push(local);
    }
    Ok(out)
}

fn open_one_peer(peer: &FabricPeer) -> Result<String> {
    let bridge_id = format!(
        "fb-{}-{}",
        BRIDGE_SEQ.fetch_add(1, Ordering::Relaxed),
        short_hash(&peer.ticket)
    );
    let listener = bind_coord_listener()?;
    let local_port = listener.local_addr()?.port();
    let peer_node = if peer.peer_node_id.is_empty() {
        peer.relay_url
            .rsplit('/')
            .next()
            .unwrap_or("")
            .to_string()
    } else {
        peer.peer_node_id.clone()
    };

    enqueue(serde_json::json!({
        "type": "fabric_dial",
        "id": bridge_id,
        "relayUrl": peer.relay_url,
        "ticket": peer.ticket,
        "peerNodeId": peer_node,
        "slotIds": peer.slot_ids,
    }));

    // Wait for fabric_ready / reject
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        if Instant::now() > deadline {
            bail!("fabric_dial_timeout");
        }
        let (ready, reject, closed) = {
            let mut guard = inbox().lock().unwrap_or_else(|e| e.into_inner());
            let entry = guard.entry(bridge_id.clone()).or_default();
            (entry.ready, entry.reject.clone(), entry.closed)
        };
        if let Some(err) = reject {
            bail!("fabric_rejected:{err}");
        }
        if closed {
            bail!("fabric_closed_before_ready");
        }
        if ready {
            break;
        }
        thread::sleep(Duration::from_millis(20));
    }

    let bridge_id_accept = bridge_id.clone();
    if let Ok(mut guard) = coord_tunnels().lock() {
        guard.push((bridge_id.clone(), local_port));
    }
    thread::Builder::new()
        .name("scalattice-fabric-coord".into())
        .spawn(move || {
            loop {
                if matches!(pop_closed(&bridge_id_accept), true) {
                    break;
                }
                match listener.accept() {
                    Ok((stream, _)) => {
                        if pop_closed(&bridge_id_accept) {
                            break;
                        }
                        if let Err(err) = coordinator_proxy_loop(&bridge_id_accept, stream) {
                            warn!(error = %format!("{err:#}"), id = %bridge_id_accept, "fabric coord proxy ended");
                        }
                    }
                    Err(err) => {
                        warn!(error = %err, "fabric local accept failed");
                        break;
                    }
                }
            }
            enqueue(serde_json::json!({ "type": "fabric_close", "id": bridge_id_accept }));
        })
        .context("spawn fabric coord proxy")?;

    info!(
        bridge = %bridge_id,
        local = %format!("127.0.0.1:{local_port}"),
        "fabric coordinator tunnel ready"
    );
    Ok(format!("127.0.0.1:{local_port}"))
}

fn coordinator_proxy_loop(bridge_id: &str, mut stream: TcpStream) -> Result<()> {
    stream
        .set_read_timeout(Some(Duration::from_millis(200)))
        .ok();
    stream.set_write_timeout(Some(Duration::from_secs(30))).ok();
    let mut buf = [0u8; 64 * 1024];
    let mut from_local = 0usize;
    let mut to_local = 0usize;
    loop {
        match stream.read(&mut buf) {
            Ok(0) => {
                // A late reply belongs to this closed client socket. The next
                // GGML reconnect must not receive those bytes as its HELLO reply.
                discard_frames(bridge_id);
                info!(id = %bridge_id, from_local, to_local, "fabric coordinator local rpc closed");
                break;
            }
            Ok(n) => {
                from_local += n;
                let data = base64::engine::general_purpose::STANDARD.encode(&buf[..n]);
                enqueue(serde_json::json!({
                    "type": "fabric_frame",
                    "id": bridge_id,
                    "data": data
                }));
            }
            Err(err) if io_retry(&err) => {}
            Err(err) => return Err(err.into()),
        }
        loop {
            match pop_inbox(bridge_id) {
                InboxPop::Frame(bytes) => {
                    to_local += bytes.len();
                    stream.write_all(&bytes)?;
                }
                InboxPop::Closed => {
                    info!(id = %bridge_id, from_local, to_local, "fabric coordinator bridge closed");
                    return Ok(());
                }
                InboxPop::Empty => break,
            }
        }
        if from_local == 0 {
            thread::sleep(Duration::from_millis(2));
        }
    }
    Ok(())
}

fn short_hash(s: &str) -> String {
    let dig = Sha256::digest(s.as_bytes());
    hex_prefix(&dig, 6)
}

fn hex_prefix(bytes: &[u8], n: usize) -> String {
    bytes
        .iter()
        .take(n)
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine;

    #[test]
    fn fabric_frames_stay_queued_in_order() {
        let id = "test-bridge-queue";
        handle_router_message("fabric_ready", &serde_json::json!({ "id": id })).unwrap();
        let first = base64::engine::general_purpose::STANDARD.encode(b"hello");
        let second = base64::engine::general_purpose::STANDARD.encode(b"world");
        handle_router_message(
            "fabric_frame",
            &serde_json::json!({ "id": id, "data": first }),
        )
        .unwrap();
        handle_router_message(
            "fabric_frame",
            &serde_json::json!({ "id": id, "data": second }),
        )
        .unwrap();

        match pop_inbox(id) {
            InboxPop::Frame(bytes) => assert_eq!(bytes, b"hello"),
            other => panic!("expected first frame, got {other:?}"),
        }
        match pop_inbox(id) {
            InboxPop::Frame(bytes) => assert_eq!(bytes, b"world"),
            other => panic!("expected second frame, got {other:?}"),
        }
        assert!(matches!(pop_inbox(id), InboxPop::Empty));
    }
}
