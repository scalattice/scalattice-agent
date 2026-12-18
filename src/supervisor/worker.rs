use super::ipc::{WorkerBootConfig, WorkerRequest, WorkerResponse};
use crate::compute_pool::{apply_slot_backend_visibility, PoolStrategy};
use crate::llm::{
    evict_all, generate_with_callback_cancellable, init_backend, list_gpu_resident_runtime_models,
    preload_model, GenerateConfig,
};
use crate::models::resolve_model_gguf;
use crate::protocol::InvokeTimings;
use anyhow::{Context, Result};
use std::io::{BufRead, BufReader, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::{info, warn};

/// Set when the supervisor sends Cancel for the active invoke request id.
static INVOKE_CANCEL: AtomicBool = AtomicBool::new(false);
static ACTIVE_INVOKE_ID: Mutex<Option<String>> = Mutex::new(None);

/// Entry point for `scalattice-agent worker`: owns one slot's llama backend.
pub fn run_worker(config_json: &str) -> Result<()> {
    let boot: WorkerBootConfig =
        serde_json::from_str(config_json).context("parse worker boot config")?;
    apply_slot_backend_visibility(boot.card.strategy, &boot.cuda_visible);
    if matches!(boot.card.strategy, PoolStrategy::Metal) {
        // llama.cpp Metal 4 tensor kernels are still experimental: a failed
        // compile + embedded metallib mismatch yields inf MUL_MAT. Disable the
        // tensor fast-path on every Metal worker, not a single chip name.
        std::env::set_var("GGML_METAL_TENSOR_DISABLE", "1");
        crate::llm::apply_metal_gpu_decode_unreliable_hint(boot.metal_gpu_decode_unreliable);
    }
    info!(
        slot = %boot.slot_id,
        strategy = ?boot.card.strategy,
        cuda_visible = ?boot.cuda_visible,
        cuda_device_order = %std::env::var("CUDA_DEVICE_ORDER").unwrap_or_default(),
        "compute worker starting"
    );

    let watches_accelerator = matches!(
        boot.card.strategy,
        PoolStrategy::Single | PoolStrategy::TensorParallel | PoolStrategy::Vulkan | PoolStrategy::Metal
    );
    if watches_accelerator {
        crate::specs::arm_accelerator_compat_watch();
    }
    if let Err(err) = init_backend() {
        warn!(slot = %boot.slot_id, error = %err, "worker llama backend init failed");
        // Metal's first start compiles shaders and can time out while still being fine.
        let retry_later = format!("{err:#}").to_ascii_lowercase().contains("will keep trying");
        if watches_accelerator && !retry_later {
            crate::specs::mark_accelerator_incompatible();
        }
    }

    // Per-slot localhost GGML-RPC for Scalattice Shard Fabric termination.
    // CPU slots must not expose the NVIDIA card via Vulkan (double-claim).
    let may_listen_rpc = matches!(
        boot.card.strategy,
        PoolStrategy::Single
            | PoolStrategy::TensorParallel
            | PoolStrategy::Vulkan
            | PoolStrategy::Metal
    );
    if may_listen_rpc {
        if let Some(ep) = crate::llm::ensure_listener() {
            info!(slot = %boot.slot_id, endpoint = %ep, "slot RPC listener ready");
        }
    }

    let busy = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::sync_channel::<WorkerRequest>(4);
    // Dedicated stdin reader so Cancel can arrive while invoke is blocked in llama.cpp.
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        let mut line = String::new();
        loop {
            line.clear();
            let n = match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(n) => n,
                Err(_) => break,
            };
            if n == 0 {
                break;
            }
            let req: WorkerRequest = match serde_json::from_str(line.trim()) {
                Ok(r) => r,
                Err(err) => {
                    let mut out = std::io::stdout();
                    let resp = WorkerResponse::Error {
                        id: "unknown".into(),
                        error: format!("bad request: {err}"),
                    };
                    let _ = write_response(&mut out, &resp);
                    continue;
                }
            };
            if let WorkerRequest::Cancel { id } = &req {
                let active = ACTIVE_INVOKE_ID.lock().ok().and_then(|g| g.clone());
                if active.as_deref() == Some(id.as_str()) {
                    INVOKE_CANCEL.store(true, Ordering::Release);
                    info!(id = %id, "cooperative cancel accepted");
                } else {
                    // Stale cancel for a finished job — ignore quietly.
                    debug_stale_cancel(id);
                }
                continue;
            }
            if tx.send(req).is_err() {
                break;
            }
        }
    });

    let mut stdout = std::io::stdout();
    while let Ok(req) = rx.recv() {
        let req_id = request_id(&req);
        match handle_request(&boot, req, &busy, &mut stdout) {
            Ok(()) => {}
            Err(err) => {
                let resp = WorkerResponse::Error {
                    id: req_id,
                    error: format!("{err:#}"),
                };
                let _ = write_response(&mut stdout, &resp);
            }
        }
    }
    Ok(())
}

fn debug_stale_cancel(id: &str) {
    tracing::debug!(id = %id, "cancel for inactive invoke ignored");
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

fn write_response(out: &mut impl Write, resp: &WorkerResponse) -> Result<()> {
    serde_json::to_writer(&mut *out, resp)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

fn handle_request(
    boot: &WorkerBootConfig,
    req: WorkerRequest,
    busy: &AtomicBool,
    stdout: &mut impl Write,
) -> Result<()> {
    match req {
        WorkerRequest::Ping { id } => {
            let rpc_port = crate::llm::advertised_endpoint()
                .and_then(|ep| ep.rsplit(':').next()?.parse().ok())
                .unwrap_or(0);
            write_response(
                stdout,
                &WorkerResponse::Pong {
                    id,
                    incompatible: crate::specs::accelerator_runtime_incompatible(),
                    rpc_port,
                },
            )
        }
        WorkerRequest::Shutdown { id } => {
            evict_all();
            write_response(stdout, &WorkerResponse::Ok { id })
        }
        WorkerRequest::Evict { id } => {
            evict_all();
            write_response(stdout, &WorkerResponse::Ok { id })
        }
        WorkerRequest::Cancel { id } => {
            // Handled on the stdin thread; should not reach here.
            write_response(stdout, &WorkerResponse::Ok { id })
        }
        WorkerRequest::Health { id } => write_response(
            stdout,
            &WorkerResponse::Health {
                id,
                ready: !crate::specs::accelerator_runtime_incompatible(),
                loaded_models: list_gpu_resident_runtime_models(),
                busy: busy.load(Ordering::Relaxed),
            },
        ),
        WorkerRequest::Warm { id, runtime_model } => {
            let Some(path) = resolve_model_gguf(&runtime_model) else {
                return write_response(
                    stdout,
                    &WorkerResponse::Error {
                        id,
                        error: format!("weights not found for {runtime_model}"),
                    },
                );
            };
            match preload_model(&path, &boot.card) {
                Ok(()) => write_response(stdout, &WorkerResponse::Ok { id }),
                Err(err) => write_response(
                    stdout,
                    &WorkerResponse::Error {
                        id,
                        error: format!("{err:#}"),
                    },
                ),
            }
        }
        WorkerRequest::Invoke {
            id,
            job_id: _,
            model_id,
            runtime_model,
            messages,
            max_tokens,
            stream,
            n_ctx,
            offload_kqv,
            chat_template,
            short_completion_cutoff,
            controls,
            selection,
            lattice_rpc_peers,
        } => {
            busy.store(true, Ordering::Relaxed);
            INVOKE_CANCEL.store(false, Ordering::Release);
            if let Ok(mut guard) = ACTIVE_INVOKE_ID.lock() {
                *guard = Some(id.clone());
            }
            let result = run_invoke(
                boot,
                &id,
                &model_id,
                &runtime_model,
                messages,
                max_tokens,
                stream,
                n_ctx,
                offload_kqv.unwrap_or(true),
                chat_template,
                short_completion_cutoff,
                controls,
                selection,
                lattice_rpc_peers,
                stdout,
            );
            if let Ok(mut guard) = ACTIVE_INVOKE_ID.lock() {
                *guard = None;
            }
            INVOKE_CANCEL.store(false, Ordering::Release);
            busy.store(false, Ordering::Relaxed);
            result
        }
    }
}

fn run_invoke(
    boot: &WorkerBootConfig,
    id: &str,
    model_id: &str,
    runtime_model: &str,
    messages: Vec<crate::protocol::ChatMessage>,
    max_tokens: u32,
    stream: bool,
    n_ctx: u32,
    offload_kqv: bool,
    chat_template: String,
    short_completion_cutoff: String,
    controls: Vec<crate::protocol::ControlSpec>,
    selection: crate::protocol::ControlSelection,
    lattice_rpc_peers: Vec<String>,
    stdout: &mut impl Write,
) -> Result<()> {
    let job_id = id.to_string();
    let output = crate::llm::with_work_progress(
        {
            let job_id = job_id.clone();
            move |phase, pct| {
                let mut out = std::io::stdout();
                let _ = write_response(
                    &mut out,
                    &WorkerResponse::Progress {
                        id: job_id.clone(),
                        phase: phase.to_string(),
                        pct: Some(pct),
                    },
                );
            }
        },
        || {
            crate::llm::report_work_progress("resolve", 0.0);
            let started = Instant::now();
            info!(
                slot = %boot.slot_id,
                model = %runtime_model,
                "worker invoke accepted"
            );
            if !lattice_rpc_peers.is_empty() {
                match crate::llm::attach_peers(&lattice_rpc_peers) {
                    Ok(n) => {
                        crate::llm::set_shard_coordinator(true);
                        let live = crate::llm::rpc_device_endpoints();
                        let stale: Vec<String> = live
                            .into_iter()
                            .filter(|ep| {
                                !lattice_rpc_peers
                                    .iter()
                                    .any(|peer| peer.trim() == ep.as_str())
                            })
                            .collect();
                        if !stale.is_empty() {
                            crate::llm::set_shard_coordinator(false);
                            anyhow::bail!(
                                "lattice_rpc_stale_endpoint: worker still has {}",
                                stale.join(",")
                            );
                        }
                        let rpc_devices = crate::llm::rpc_device_indices();
                        if rpc_devices.is_empty() {
                            crate::llm::set_shard_coordinator(false);
                            anyhow::bail!("lattice_rpc_devices_missing");
                        }
                        info!(
                            peers = lattice_rpc_peers.len(),
                            newly_attached = n,
                            rpc_devices = rpc_devices.len(),
                            "lattice RPC peers ready for shard load"
                        );
                    }
                    Err(err) => {
                        crate::llm::set_shard_coordinator(false);
                        return Err(err).context("attach lattice RPC peers");
                    }
                }
            } else {
                crate::llm::set_shard_coordinator(false);
            }
            let model_path = resolve_model_gguf(runtime_model)
                .with_context(|| format!("model weights not found for {runtime_model}"))?;
            info!(
                slot = %boot.slot_id,
                elapsed_ms = started.elapsed().as_millis() as u64,
                path = %model_path.display(),
                "worker resolved gguf"
            );
            crate::llm::report_work_progress("resolve", 1.0);
            let n_ctx = if n_ctx == 0 {
                if crate::protocol::messages_have_images(&messages) {
                    8192
                } else {
                    4096
                }
            } else {
                n_ctx
            };
            let config = GenerateConfig {
                model_path,
                pool: boot.card.clone(),
                messages,
                max_tokens: max_tokens.max(1).min(crate::protocol::ABSOLUTE_MAX_COMPLETION_TOKENS),
                model_id: model_id.to_string(),
                n_ctx,
                offload_kqv,
                chat_template,
                short_completion_cutoff,
                controls,
                selection,
            };
            crate::llm::report_work_progress("start", 0.0);
            let out = generate_with_callback_cancellable(
                &config,
                |piece| {
                    if piece.is_empty() {
                        return;
                    }
                    if stream {
                        let _ = write_response(
                            stdout,
                            &WorkerResponse::Delta {
                                id: job_id.clone(),
                                text: piece.to_string(),
                            },
                        );
                    }
                },
                || INVOKE_CANCEL.load(Ordering::Acquire),
            );
            crate::llm::set_shard_coordinator(false);
            out
        },
    );

    match output {
        Ok(out) => write_response(
            stdout,
            &WorkerResponse::Result {
                id: id.to_string(),
                content: out.content,
                prompt_tokens: out.prompt_tokens,
                completion_tokens: out.completion_tokens,
                timings: InvokeTimings {
                    model_load_ms: Some(out.timings.model_load_ms),
                    prefill_ms: Some(out.timings.prefill_ms),
                    decode_ms: Some(out.timings.decode_ms),
                    total_ms: Some(out.timings.total_ms),
                },
                loaded_models: list_gpu_resident_runtime_models(),
            },
        ),
        Err(err) => {
            let detail = format!("{err:#}");
            write_response(
                stdout,
                &WorkerResponse::Error {
                    id: id.to_string(),
                    error: detail,
                },
            )
        }
    }
}
