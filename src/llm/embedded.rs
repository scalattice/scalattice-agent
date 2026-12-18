//! Embedded llama.cpp inference (no external llama-cli binary required).

use crate::compute_pool::{
    cuda_device_vram_gb, offload_layer_budget, primary_cuda_device, primary_cuda_vram_gb,
    PoolStrategy, VirtualCard,
};
use crate::protocol::ChatMessage;
use anyhow::{anyhow, Context, Result};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::{LlamaModelParams, LlamaSplitMode};
use llama_cpp_2::model::{AddBos, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::logit_bias::LlamaLogitBias;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::LogOptions;
use std::io::Read;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Mutex, Once, OnceLock};
use std::time::{Duration, Instant};
use tracing::{info, warn};

use super::ggml_devices::{metal_ggml_device_indices, vulkan_ggml_device_indices, cuda_ggml_device_indices};
use super::prompt::{build_chat_prompt, prompt_opens_think_block, sanitize_completion, PromptPolicy};
use super::vision::{prefill_vision, prompt_needs_vision};

static BACKEND: OnceLock<Result<LlamaBackend, String>> = OnceLock::new();

enum BackendInit {
    Idle,
    Waiting(mpsc::Receiver<Result<LlamaBackend, String>>),
}

static BACKEND_INIT: Mutex<BackendInit> = Mutex::new(BackendInit::Idle);

fn backend_init_timeout() -> Duration {
    // CUDA driver mismatches can stall forever inside ggml_cuda_init (12s is a
    // hang detector). Metal's first ggml init compiles shaders and routinely
    // exceeds 12s; poisoning the OnceLock after that made every later warm
    // fail with a bogus NVIDIA-driver message.
    if cfg!(target_os = "macos") {
        Duration::from_secs(90)
    } else {
        Duration::from_secs(12)
    }
}

fn backend_timeout_message() -> &'static str {
    if cfg!(target_os = "macos") {
        "timed out initializing llama.cpp Metal: first GPU setup can take a while; will keep trying"
    } else {
        "timed out initializing llama.cpp: update the NVIDIA driver or use CPU-only models"
    }
}

#[derive(Debug, Clone)]
pub struct GenerateConfig {
    pub model_path: PathBuf,
    pub pool: VirtualCard,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub model_id: String,
    /// Catalog window. Server owns the number; agent just allocates it.
    pub n_ctx: u32,
    /// llama.cpp `offload_kqv`. False keeps KV in system RAM.
    pub offload_kqv: bool,
    /// Catalog `chatTemplate`: `gguf` or `chatml`.
    pub chat_template: String,
    /// Catalog `shortCompletionCutoff`: `auto`, `never`, or `always`.
    pub short_completion_cutoff: String,
    /// The model's controls from the catalog, in config order.
    pub controls: Vec<crate::protocol::ControlSpec>,
    /// The request's choice for each control (control name → option id).
    pub selection: crate::protocol::ControlSelection,
}

#[derive(Debug, Clone, Default)]
pub struct GenerateTimings {
    pub model_load_ms: u64,
    pub prefill_ms: u64,
    pub decode_ms: u64,
    pub total_ms: u64,
}

#[derive(Debug, Clone)]
pub struct GenerateOutput {
    pub content: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub timings: GenerateTimings,
}

/// Load ggml CUDA/Vulkan/CPU modules from the install lib dir (or build-time
/// backends dir). Must run before [`LlamaBackend::init`] when built with
/// `dynamic-backends` — otherwise only the CPU backend is available and the
/// main binary would otherwise DT_NEEDED `libcuda.so.1` (breaks AMD-only hosts).
fn load_dynamic_ggml_backends() {
    #[cfg(feature = "dynamic-backends")]
    {
        use std::path::PathBuf;
        use std::sync::Once;
        static LOADED: Once = Once::new();
        LOADED.call_once(|| {
            let mut dirs: Vec<PathBuf> = Vec::new();
            if let Ok(lib) = crate::paths::lib_dir() {
                dirs.push(lib.join("backends"));
                dirs.push(lib);
            }
            if let Ok(exe) = std::env::current_exe() {
                if let Some(parent) = exe.parent() {
                    dirs.push(parent.join("../lib/scalattice/backends"));
                    dirs.push(parent.join("../lib/scalattice"));
                    dirs.push(parent.join("backends"));
                    dirs.push(parent.to_path_buf());
                }
            }
            if let Some(dir) = llama_cpp_2::llama_backend::BACKENDS_DIR {
                dirs.push(PathBuf::from(dir));
            }
            let looks_like_backend = |name: &str| {
                let n = name.to_ascii_lowercase();
                (n.contains("ggml") || n.starts_with("libggml"))
                    && (n.contains(".so") || n.ends_with(".dll") || n.ends_with(".dylib"))
            };
            for dir in dirs {
                let Ok(entries) = std::fs::read_dir(&dir) else {
                    continue;
                };
                let has = entries.filter_map(|e| e.ok()).any(|e| {
                    looks_like_backend(&e.file_name().to_string_lossy())
                });
                if !has {
                    continue;
                }
                info!(path = %dir.display(), "loading ggml dynamic backends");
                llama_cpp_2::llama_backend::load_backends_from_path(&dir);
                return;
            }
            // Dev builds: compile-time OUT_DIR/backends via BACKENDS_DIR.
            llama_cpp_2::llama_backend::load_backends();
        });
    }
}

pub fn init_backend() -> Result<()> {
    llama_cpp_2::send_logs_to_tracing(LogOptions::default());
    if BACKEND.get().is_some() {
        return backend_ready();
    }

    let mut slot = BACKEND_INIT.lock().unwrap_or_else(|err| err.into_inner());
    if BACKEND.get().is_some() {
        drop(slot);
        return backend_ready();
    }

    if matches!(*slot, BackendInit::Idle) {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new()
            .name("llama-backend-init".into())
            .spawn(move || {
                load_dynamic_ggml_backends();
                let result = LlamaBackend::init().map_err(|err| err.to_string());
                let _ = tx.send(result);
            })
            .context("spawn llama.cpp backend init thread")?;
        *slot = BackendInit::Waiting(rx);
        info!(
            timeout_secs = backend_init_timeout().as_secs(),
            "initializing llama.cpp backend"
        );
    }

    let BackendInit::Waiting(rx) = &mut *slot else {
        drop(slot);
        return backend_ready();
    };

    match rx.recv_timeout(backend_init_timeout()) {
        Ok(result) => {
            match &result {
                Ok(_) => info!("llama.cpp backend ready"),
                Err(err) => warn!(error = %err, "llama.cpp backend init failed"),
            }
            let _ = BACKEND.set(result);
            *slot = BackendInit::Idle;
        }
        Err(RecvTimeoutError::Timeout) => {
            warn!(
                timeout_secs = backend_init_timeout().as_secs(),
                "{}",
                backend_timeout_message()
            );
            if !cfg!(target_os = "macos") {
                // CUDA hang almost never recovers; cache the failure so warm
                // does not block 12s on every heartbeat.
                let _ = BACKEND.set(Err(backend_timeout_message().into()));
                *slot = BackendInit::Idle;
            }
            anyhow::bail!("{}", backend_timeout_message());
        }
        Err(RecvTimeoutError::Disconnected) => {
            let msg = "llama.cpp backend init thread exited without a result";
            let _ = BACKEND.set(Err(msg.into()));
            *slot = BackendInit::Idle;
        }
    }
    drop(slot);
    backend_ready()
}

fn backend_ready() -> Result<()> {
    backend().map(|_| ())
}

pub(crate) fn decode_token(model: &LlamaModel, token: LlamaToken) -> Result<String> {
    let mut decoder = encoding_rs::UTF_8.new_decoder();
    model
        .token_to_piece(token, &mut decoder, true, None)
        .context("decode generated token")
}

/// Broken GPU kernels (wrong Metal metallib, starved offload) collapse to
/// vocab[0] for the whole completion — `!` on Qwen, `<unk>` / pad on Mistral
/// family. The generate loop treats a trip as a failed placement tier so the
/// cache can walk to the next one.
pub(crate) const VOCAB_ZERO_COLLAPSE: &str = "vocab_zero_collapse";

/// Set when Metal GPU layers produce garbage logits. Later loads on this
/// worker skip GPU tiers — unified RAM still hosts the model on CPU.
static METAL_GPU_DECODE_UNRELIABLE: AtomicBool = AtomicBool::new(false);

pub(crate) fn is_cpu_load_label(label: &str) -> bool {
    matches!(label, "cpu-only" | "cpu-metal")
}

pub(crate) fn is_vocab_zero_collapse(err: &anyhow::Error) -> bool {
    format!("{err:#}")
        .to_ascii_lowercase()
        .contains(VOCAB_ZERO_COLLAPSE)
}

/// Prefill/decode GPU failures that should drop the resident and cascade tiers
/// (Metal `GGML_STATUS_FAILED` surfaces as `Decode Error -3`).
pub(crate) fn is_gpu_decode_failure(err: &anyhow::Error) -> bool {
    let detail = format!("{err:#}").to_ascii_lowercase();
    detail.contains("decode error -3")
        || detail.contains("decode error: unknown(-3)")
        || (detail.contains("decode prompt")
            && (detail.contains("decode error")
                || detail.contains("ggml_status_failed")
                || detail.contains("unknown(-3)")))
}

pub(crate) fn mark_metal_gpu_decode_unreliable() {
    METAL_GPU_DECODE_UNRELIABLE.store(true, Ordering::Relaxed);
}

/// Apply supervisor boot hint so respawned Metal workers skip broken GPU tiers.
pub fn apply_metal_gpu_decode_unreliable_hint(enabled: bool) {
    if enabled {
        METAL_GPU_DECODE_UNRELIABLE.store(true, Ordering::Relaxed);
    }
}

pub(crate) fn bump_vocab_zero_run(token: LlamaToken, piece: &str, run: &mut u32) -> bool {
    let collapsed = token.0 == 0 || (!piece.is_empty() && piece.chars().all(|c| c == '!'));
    if collapsed {
        *run = run.saturating_add(1);
    } else {
        *run = 0;
    }
    *run >= 8
}

/// Greedy argmax on broken Metal logits always picks token 0 (`!` on Qwen,
/// `<unk>` on Mistral/Ministral). Always mask it so decode can continue on
/// any tokenizer; an 8-token vocab-zero run still fails the placement tier.
fn sampler_for_model(model: &LlamaModel) -> LlamaSampler {
    LlamaSampler::chain_simple(vec![
        LlamaSampler::logit_bias(
            model.n_vocab(),
            &[LlamaLogitBias::new(LlamaToken(0), -1.0e9)],
        ),
        LlamaSampler::greedy(),
    ])
}

pub(crate) fn backend() -> Result<&'static LlamaBackend> {
    if BACKEND.get().is_none() {
        init_backend()?;
    }
    BACKEND
        .get()
        .ok_or_else(|| anyhow::anyhow!(backend_timeout_message()))?
        .as_ref()
        .map_err(|err| anyhow::anyhow!(err.clone()))
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn generate_with_callback(
    config: &GenerateConfig,
    on_token: impl FnMut(&str),
) -> Result<GenerateOutput> {
    generate_with_callback_cancellable(config, on_token, || false)
}

/// Same as [`generate_with_callback`], but stops promptly when `is_cancelled` is true
/// so the worker can keep its warm model after a router `invoke_cancel`.
pub fn generate_with_callback_cancellable(
    config: &GenerateConfig,
    mut on_token: impl FnMut(&str),
    mut is_cancelled: impl FnMut() -> bool,
) -> Result<GenerateOutput> {
    let total_start = Instant::now();
    let backend = backend()?;
    let need_vision = prompt_needs_vision(&config.messages);

    let (output, model_load_ms) = super::model_cache::with_loaded_weights(
        &config.model_path,
        &config.pool,
        need_vision,
        |model, mtmd| {
            if is_cancelled() {
                anyhow::bail!("request_canceled");
            }
            let ctx_tokens = config.n_ctx.max(1);
            let threads = inference_thread_count(&config.pool);
            let mut ctx_params = LlamaContextParams::default()
                .with_n_ctx(Some(
                    NonZeroU32::new(ctx_tokens).context("invalid default context size")?,
                ))
                .with_n_threads(threads)
                .with_n_threads_batch(threads)
                .with_n_ubatch(inference_ubatch(&config.pool))
                .with_offload_kqv(config.offload_kqv);
            if should_disable_flash_attn(&config.pool) {
                ctx_params = with_flash_attn_disabled(ctx_params);
                tracing::info!("flash attention disabled (pre-Ampere CUDA abort)");
            }
            super::progress::report("context", 0.0);
            let context_start = Instant::now();
            let mut ctx = model
                .new_context(backend, ctx_params)
                .context("create llama context")?;
            tracing::info!(
                elapsed_ms = context_start.elapsed().as_millis() as u64,
                n_ctx = ctx_tokens,
                offload_kqv = config.offload_kqv,
                vision = need_vision,
                "llama context ready"
            );
            super::progress::report("context", 1.0);

            let prefill_start = Instant::now();
            let policy = PromptPolicy::from_catalog(
                &config.chat_template,
                &config.controls,
                &config.selection,
                &config.short_completion_cutoff,
            );
            let prompt = build_chat_prompt(
                model,
                &config.messages,
                config.max_tokens,
                ctx_tokens,
                &config.model_id,
                &policy,
            )?;
            let think_open = prompt_opens_think_block(&prompt, &policy);
            let max_tokens = config.max_tokens.max(1).min(crate::protocol::ABSOLUTE_MAX_COMPLETION_TOKENS)
                as usize;

            let (prompt_token_count, mut position, mut sample_idx) = if need_vision {
                let mtmd = mtmd.ok_or_else(|| {
                    anyhow!("image input requested but mmproj did not initialize")
                })?;
                let used_template = model.chat_template(None).is_ok();
                let (prompt_tokens, next_pos) =
                    prefill_vision(model, mtmd, &ctx, &prompt, &config.messages, !used_template)?;
                if prompt_tokens as usize + max_tokens > ctx.n_ctx() as usize {
                    anyhow::bail!(
                        "prompt too long for context window ({} + {} > {})",
                        prompt_tokens,
                        max_tokens,
                        ctx.n_ctx()
                    );
                }
                (prompt_tokens, next_pos, -1i32)
            } else {
                let prompt_tokens = model
                    .str_to_token(&prompt, AddBos::Never)
                    .context("tokenize prompt")?;

                if prompt_tokens.len() + max_tokens > ctx.n_ctx() as usize {
                    anyhow::bail!(
                        "prompt too long for context window ({} + {} > {})",
                        prompt_tokens.len(),
                        max_tokens,
                        ctx.n_ctx()
                    );
                }

                let prompt_token_count = prompt_tokens.len() as u32;
                let tokens = prompt_tokens;
                let n = tokens.len();

                let prefill_chunk = ctx.n_batch().max(1) as usize;
                let mut batch = LlamaBatch::new(prefill_chunk, 1);
                let mut i = 0usize;
                super::progress::report("prefill", 0.0);
                while i < n {
                    if is_cancelled() {
                        anyhow::bail!("request_canceled");
                    }
                    batch.clear();
                    let end = (i + prefill_chunk).min(n);
                    super::progress::report("prefill", i as f32 / n.max(1) as f32);
                    for pos in i..end {
                        let want_logits = pos + 1 == n;
                        batch
                            .add(tokens[pos], pos as i32, &[0], want_logits)
                            .context("add prompt token to batch")?;
                    }
                    ctx.decode(&mut batch).context("decode prompt")?;
                    super::progress::report("prefill", end as f32 / n.max(1) as f32);
                    i = end;
                }
                let sample_idx = if n == 0 {
                    -1i32
                } else {
                    batch.n_tokens() - 1
                };
                (prompt_token_count, n as i32, sample_idx)
            };

            let mut sampler = sampler_for_model(model);

            let mut content = String::new();
            let mut generated = 0u32;
            let mut prefill_ms = 0u64;
            let mut decode_ms = 0u64;
            let mut first_token = true;
            let mut batch = LlamaBatch::new(1, 1);
            let mut vocab_zero_run = 0u32;
            let mut vocab_zero_pending = String::new();
            if think_open {
                content.push_str(policy.reasoning_open());
                on_token(policy.reasoning_open());
            }

            while generated < max_tokens as u32 {
                if is_cancelled() {
                    anyhow::bail!("request_canceled");
                }
                let token = sampler.sample(&ctx, sample_idx);
                sampler.accept(token);

                if model.is_eog_token(token) {
                    break;
                }

                let piece = decode_token(model, token)?;
                if first_token {
                    prefill_ms = prefill_start.elapsed().as_millis() as u64;
                    first_token = false;
                }
                if bump_vocab_zero_run(token, &piece, &mut vocab_zero_run) {
                    if matches!(config.pool.strategy, PoolStrategy::Metal) {
                        mark_metal_gpu_decode_unreliable();
                    }
                    warn!(
                        generated,
                        "GPU decode collapsed to vocab[0]; failing this placement tier"
                    );
                    anyhow::bail!(
                        "{VOCAB_ZERO_COLLAPSE}: repeated vocab[0] pieces; trying next placement tier"
                    );
                }
                let decode_piece_start = Instant::now();
                if vocab_zero_run > 0 {
                    vocab_zero_pending.push_str(&piece);
                } else {
                    if !vocab_zero_pending.is_empty() {
                        content.push_str(&vocab_zero_pending);
                        on_token(&vocab_zero_pending);
                        vocab_zero_pending.clear();
                    }
                    content.push_str(&piece);
                    on_token(&piece);
                }
                super::progress::report(
                    "decode",
                    generated as f32 / (max_tokens as u32).max(1) as f32,
                );

                batch.clear();
                batch
                    .add(token, position, &[0], true)
                    .context("add generated token to batch")?;
                ctx.decode(&mut batch).context("decode generated token")?;
                decode_ms += decode_piece_start.elapsed().as_millis() as u64;
                position += 1;
                sample_idx = batch.n_tokens() - 1;
                generated += 1;
            }

            if !vocab_zero_pending.is_empty() {
                content.push_str(&vocab_zero_pending);
                on_token(&vocab_zero_pending);
            }

            if first_token {
                prefill_ms = prefill_start.elapsed().as_millis() as u64;
            }

            Ok(GenerateOutput {
                content: sanitize_completion(&config.model_id, &content),
                prompt_tokens: prompt_token_count,
                completion_tokens: generated.max(1),
                timings: GenerateTimings {
                    model_load_ms: 0, // filled by caller
                    prefill_ms,
                    decode_ms,
                    total_ms: 0,
                },
            })
        },
    )?;

    Ok(GenerateOutput {
        content: output.content,
        prompt_tokens: output.prompt_tokens,
        completion_tokens: output.completion_tokens,
        timings: GenerateTimings {
            model_load_ms,
            prefill_ms: output.timings.prefill_ms,
            decode_ms: output.timings.decode_ms,
            total_ms: total_start.elapsed().as_millis() as u64,
        },
    })
}

/// Matched cards use experimental tensor split. Mixed SKU/VRAM use layer split:
/// with no tensor_split set, llama.cpp sizes each card's share by its free VRAM.
fn pool_split_mode(pool: &VirtualCard) -> LlamaSplitMode {
    let names: Vec<String> = pool.devices.iter().map(|d| d.name.clone()).collect();
    let vrams: Vec<u32> = pool.devices.iter().map(|d| d.vram_gb).collect();
    if crate::compute_pool::cuda_name_vram_homogeneous(&names, &vrams) {
        LlamaSplitMode::Tensor
    } else {
        LlamaSplitMode::Layer
    }
}

pub(crate) fn model_params_for_pool(pool: &VirtualCard) -> Result<LlamaModelParams> {
    let ggml_devices: Vec<usize> = pool.cuda_device_ids.iter().map(|id| *id as usize).collect();

    let mut model_params = LlamaModelParams::default();

    // Lattice shard coordinator: local accelerators + remote RPC devices, layer split.
    // (RPC tensor-split is still fragile across >2 ranks; layer is the compatible path.)
    if super::rpc_fabric::is_shard_coordinator() {
        let mut devices = ggml_devices.clone();
        if devices.is_empty() {
            devices.extend(cuda_ggml_device_indices());
        }
        for idx in super::rpc_fabric::rpc_device_indices() {
            if !devices.contains(&idx) {
                devices.push(idx);
            }
        }
        if devices.len() > 1 {
            info!(
                devices = ?devices,
                "lattice shard load (local + RPC peers, split_mode=layer)"
            );
            return Ok(model_params
                .with_split_mode(LlamaSplitMode::Layer)
                .with_devices(&devices)
                .context("configure lattice RPC shard devices")?
                .with_n_gpu_layers(999));
        }
        warn!("lattice shard coordinator flagged but fewer than 2 devices; falling back");
    }

    match pool.strategy {
        PoolStrategy::TensorParallel if ggml_devices.len() > 1 => {
            let split_mode = pool_split_mode(pool);
            let cuda_indices = cuda_ggml_device_indices();
            let available_devices: Vec<usize> = ggml_devices.iter()
                .copied()
                .filter(|d| cuda_indices.contains(d))
                .collect();
            
            if available_devices.is_empty() {
                warn!(
                    requested = ?ggml_devices,
                    available = ?cuda_indices,
                    "No requested CUDA devices found in llama.cpp backend; falling back to n_gpu_layers only"
                );
                model_params = model_params.with_n_gpu_layers(999);
            } else if available_devices.len() < ggml_devices.len() {
                warn!(
                    requested = ?ggml_devices,
                    available = ?available_devices,
                    "Some requested CUDA devices not found in backend; using available devices"
                );
                info!(
                    devices = ?available_devices,
                    split_mode = ?split_mode,
                    "multi-GPU pod load"
                );
                model_params = model_params
                    .with_split_mode(split_mode)
                    .with_devices(&available_devices)
                    .context("configure multi-GPU tensor parallel devices")?
                    .with_n_gpu_layers(999);
            } else {
                info!(
                    devices = ?ggml_devices,
                    split_mode = ?split_mode,
                    "multi-GPU pod load"
                );
                model_params = model_params
                    .with_split_mode(split_mode)
                    .with_devices(&ggml_devices)
                    .context("configure multi-GPU tensor parallel devices")?
                    .with_n_gpu_layers(999);
            }
        }
        PoolStrategy::Single if !ggml_devices.is_empty() => {
            let cuda_indices = cuda_ggml_device_indices();
            if cuda_indices.contains(&ggml_devices[0]) {
                model_params = model_params
                    .with_devices(std::slice::from_ref(&ggml_devices[0]))
                    .context("configure primary GPU device")?
                    .with_n_gpu_layers(999);
            } else {
                warn!(
                    device = ggml_devices[0],
                    available_devices = ?cuda_indices,
                    "Primary CUDA device not found in llama.cpp backend; loading with n_gpu_layers only"
                );
                model_params = model_params.with_n_gpu_layers(999);
            }
        }
        PoolStrategy::Vulkan => {
            model_params = vulkan_full_params()?.with_n_gpu_layers(999);
        }
        PoolStrategy::Metal => {
            model_params = metal_full_params()?.with_n_gpu_layers(999);
        }
        PoolStrategy::CpuOnly => {
            model_params = model_params.with_n_gpu_layers(0);
        }
        _ => {
            model_params = model_params.with_n_gpu_layers(999);
        }
    }

    Ok(model_params)
}

/// Full Vulkan placement: pin ggml Vulkan GPU/iGPU indices when the backend exposes them.
///
/// If enumeration is empty (no ICD / wrong build), still request GPU layers and let
/// llama.cpp choose: cascade falls to CPU on failure.
fn vulkan_full_params() -> Result<LlamaModelParams> {
    let indices = vulkan_ggml_device_indices();
    let mut params = LlamaModelParams::default().with_use_mmap(true);
    if !indices.is_empty() {
        info!(
            devices = ?indices,
            "Vulkan pool: pinning ggml backend device(s)"
        );
        params = params
            .with_devices(&indices)
            .context("configure Vulkan ggml devices")?;
    } else {
        warn!(
            "Vulkan pool: no ggml Vulkan devices enumerated yet; \
             loading with n_gpu_layers only (needs a Vulkan ICD on the host)"
        );
    }
    Ok(params)
}

fn metal_full_params() -> Result<LlamaModelParams> {
    let indices = metal_ggml_device_indices();
    let mut params = LlamaModelParams::default().with_use_mmap(true);
    if !indices.is_empty() {
        info!(
            devices = ?indices,
            "Metal pool: pinning ggml backend device(s)"
        );
        params = params
            .with_devices(&indices)
            .context("configure Metal ggml devices")?;
    } else {
        static LOG_EMPTY: Once = Once::new();
        LOG_EMPTY.call_once(|| {
            tracing::debug!(
                "Metal pool: ggml has not enumerated Metal devices yet; \
                 loading with n_gpu_layers (llama.cpp still offloads to MTL0)"
            );
        });
    }
    Ok(params)
}

fn metal_offload_params(layers: u32) -> Result<LlamaModelParams> {
    let indices = metal_ggml_device_indices();
    let mut params = LlamaModelParams::default()
        .with_use_mmap(true)
        .with_n_gpu_layers(layers);
    if let Some(primary) = indices.first().copied() {
        params = params
            .with_devices(std::slice::from_ref(&primary))
            .context("configure primary Metal device for offload")?;
    }
    Ok(params)
}

fn vulkan_offload_params(layers: u32) -> Result<LlamaModelParams> {
    let indices = vulkan_ggml_device_indices();
    let mut params = LlamaModelParams::default()
        .with_use_mmap(true)
        .with_n_gpu_layers(layers);
    if let Some(primary) = indices.first().copied() {
        params = params
            .with_devices(std::slice::from_ref(&primary))
            .context("configure primary Vulkan device for offload")?;
    }
    Ok(params)
}

fn cuda_offload_params(device: usize, layers: u32) -> Result<LlamaModelParams> {
    let cuda_indices = cuda_ggml_device_indices();
    let mut params = LlamaModelParams::default()
        .with_use_mmap(true)
        .with_n_gpu_layers(layers);
    
    // Only pin the device if it exists in the backend
    if cuda_indices.contains(&device) {
        params = params
            .with_devices(std::slice::from_ref(&device))
            .context("configure GPU for CPU-offload fallback")?;
    } else {
        warn!(
            device,
            available_devices = ?cuda_indices,
            "CUDA device not found in llama.cpp backend; loading with n_gpu_layers only"
        );
    }
    
    Ok(params)
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Sequential read so unified-memory mmap during `load_tensors` hits warm pages.
/// On an M1 Max, walking 20 GiB of GGUF tensors cold was ~86s (~240 MiB/s);
/// SSD sequential is several GiB/s.
fn prefault_gguf_for_metal(model_path: &Path, pool: &VirtualCard) {
    if !matches!(pool.strategy, PoolStrategy::Metal) {
        return;
    }
    let Ok(meta) = std::fs::metadata(model_path) else {
        return;
    };
    let len = meta.len();
    if len == 0 {
        return;
    }
    let ram = crate::specs::detect_ram_gb().unwrap_or(pool.total_vram_gb.max(1));
    if !gguf_fits_unified_prefault(len, ram) {
        info!(
            path = %model_path.display(),
            file_gb = format!("{:.1}", len as f64 / GIB),
            ram_gb = ram,
            "skip GGUF prefault; file larger than unified working set"
        );
        return;
    }
    let start = Instant::now();
    match prefault_gguf_pages(model_path) {
        Ok(got) => info!(
            path = %model_path.display(),
            bytes = got,
            elapsed_ms = start.elapsed().as_millis() as u64,
            "prefaulted GGUF into page cache"
        ),
        Err(err) => warn!(
            path = %model_path.display(),
            error = %err,
            "GGUF prefault failed; llama.cpp will fault pages during load"
        ),
    }
}

/// True when `file_bytes` plus twice the OS RAM reserve still fits in `ram_gb`.
pub(crate) fn gguf_fits_unified_prefault(file_bytes: u64, ram_gb: u32) -> bool {
    let reserve = crate::specs::system_ram_reserve_gb(ram_gb);
    let room = ((f64::from(ram_gb) - 2.0 * reserve) * GIB).max(0.0);
    file_bytes as f64 + 0.05 <= room
}

fn prefault_gguf_pages(path: &Path) -> Result<u64> {
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    let mut got = 0u64;
    loop {
        let n = file.read(&mut buf).context("read GGUF for prefault")?;
        if n == 0 {
            break;
        }
        got += n as u64;
    }
    Ok(got)
}

/// Load the model for this pool, degrading gracefully instead of hard-failing.
///
/// Small / memory-constrained pools frequently OOM inside llama.cpp during load,
/// which surfaces as a null model pointer. Rather than fail the job, retry with
/// progressively less GPU offload. Discrete CUDA/Vulkan slots must not silently
/// run 0 layers. Metal may end on `cpu-metal` because unified RAM can host the
/// GGUF if GPU kernels decode garbage. Detailed failures are logged locally
/// only; the caller must keep provider-specific detail (paths, device names)
/// out of anything sent upstream.
///
/// Returns `(model, candidate_index)` so the cache can skip already-failed tiers
/// when context/KV allocation OOMs after a successful weight load.
pub(crate) fn load_model_for_pool(
    backend: &LlamaBackend,
    model_path: &Path,
    pool: &VirtualCard,
) -> Result<(LlamaModel, usize)> {
    load_model_for_pool_starting_at(backend, model_path, pool, 0)
}

/// Like [`load_model_for_pool`], but skips candidates before `start_at`.
///
/// Used after context create OOM: weights already loaded at a greedy tier, so the
/// next attempt must start at the following cascade step (not `gpu-full` again).
pub(crate) fn load_model_for_pool_starting_at(
    backend: &LlamaBackend,
    model_path: &Path,
    pool: &VirtualCard,
    start_at: usize,
) -> Result<(LlamaModel, usize)> {
    prefault_gguf_for_metal(model_path, pool);
    let candidates = load_param_candidates(pool, Some(model_path))?;
    let mut last_err: Option<anyhow::Error> = None;
    let mut skip_gpu = false;

    for (idx, (label, params)) in candidates.into_iter().enumerate().skip(start_at) {
        if skip_gpu && !is_cpu_load_label(label) {
            continue;
        }
        super::progress::report("load", 0.0);
        let params = super::progress::attach_llama_progress(params);
        match LlamaModel::load_from_file(backend, model_path, &params) {
            Ok(model) => {
                if start_at == 0 && idx > 0 {
                    warn!("model loaded via '{label}' fallback after primary load failed");
                }
                return Ok((model, idx));
            }
            Err(err) => {
                warn!("model load attempt '{label}' failed: {err}");
                let mut wrapped = anyhow!(err);
                // llama-cpp-2 often only returns "null result from llama cpp" even when
                // the log line said "tensor … not within the file bounds". Attach that
                // so health quarantine / model_load_failed classify correctly.
                if crate::models::gguf_payload_in_bounds(model_path).unwrap_or(true) == false {
                    wrapped = wrapped
                        .context("corrupted or incomplete GGUF (tensor payloads exceed file size)");
                }
                let gpu_oom = !is_cpu_load_label(label) && is_gpu_alloc_failure(&wrapped);
                last_err = Some(wrapped);
                if gpu_oom {
                    warn!("GPU load '{label}' hit VRAM/CUDA failure; skipping remaining GPU tiers");
                    skip_gpu = true;
                }
            }
        }
    }

    Err(last_err.unwrap_or_else(|| anyhow!("model failed to load")))
}

/// mmap GGUF into RAM with no GPU layers. Used to keep idle models hot for a later VRAM load.
pub(crate) fn load_cpu_mmap_model(backend: &LlamaBackend, model_path: &Path) -> Result<LlamaModel> {
    let params = super::progress::attach_llama_progress(
        LlamaModelParams::default()
            .with_use_mmap(true)
            .with_n_gpu_layers(0),
    );
    LlamaModel::load_from_file(backend, model_path, &params)
        .map_err(|err| anyhow!(err))
        .with_context(|| format!("cpu mmap load {}", model_path.display()))
}

/// Label for the load candidate at `index`, if any.
pub(crate) fn load_candidate_label(
    pool: &VirtualCard,
    model_path: &Path,
    index: usize,
) -> Result<Option<&'static str>> {
    Ok(load_param_candidates(pool, Some(model_path))?
        .get(index)
        .map(|(label, _)| *label))
}

pub(crate) fn load_candidate_labels(
    pool: &VirtualCard,
    model_path: &Path,
) -> Result<Vec<&'static str>> {
    Ok(load_param_candidates(pool, Some(model_path))?
        .into_iter()
        .map(|(label, _)| label)
        .collect())
}

/// GGUF on-disk size in GiB (approx weights). Used to skip suicidal gpu-full attempts.
pub(crate) fn gguf_weight_gb(path: &Path) -> Option<f64> {
    std::fs::metadata(path)
        .ok()
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn live_placement_vram_gb(advertised_gb: u32) -> f64 {
    #[cfg(test)]
    {
        return f64::from(advertised_gb);
    }
    #[cfg(not(test))]
    match crate::specs::live_cuda_free_vram_gb() {
        Some(free) if free.is_finite() && free >= 0.0 => {
            // Keep the measured fraction. Flooring 3.93 GB to 3 made a free
            // 4 GB card refuse ornith/qwen offload that 3.93 GB can still place.
            if free + 0.005 < f64::from(advertised_gb) {
                info!(
                    advertised_gb,
                    free_gb = format!("{:.2}", free),
                    "live GPU free VRAM is below advertised capacity"
                );
            }
            f64::from(advertised_gb).min(free)
        }
        _ => f64::from(advertised_gb),
    }
}

fn live_pooled_vram_gb(advertised_gb: u32) -> f64 {
    #[cfg(test)]
    {
        return f64::from(advertised_gb);
    }
    #[cfg(not(test))]
    match crate::specs::live_cuda_free_vram_sum_gb() {
        Some(free) if free.is_finite() && free >= 0.0 => f64::from(advertised_gb).min(free),
        _ => f64::from(advertised_gb),
    }
}

/// Mixed-card pod (layer split by free VRAM): pooled free must cover the full
/// host need plus a CUDA context/compute reserve on every card.
pub(crate) fn should_attempt_layer_pod(pool: &VirtualCard, pooled_free_gb: f64, weight_gb: Option<f64>) -> bool {
    const PER_GPU_RESERVE_GB: f64 = 0.6;
    let n = pool.cuda_device_ids.len();
    if n < 2 || cuda_devices_compatible_for_tp(pool) {
        return false;
    }
    let Some(w) = weight_gb.filter(|w| *w > 0.05) else {
        return false;
    };
    if should_attempt_single_gpu_full(pool, weight_gb) {
        return false;
    }
    let need = crate::models::full_host_need_from_weight(w, 4096) + PER_GPU_RESERVE_GB * n as f64;
    pooled_free_gb + 0.005 >= need
}

fn gpu_full_fits_available(available_gb: f64, weight_gb: Option<f64>) -> bool {
    match weight_gb {
        Some(w) if w > 0.05 => {
            available_gb.max(1.0) + 0.005 >= crate::models::full_host_need_from_weight(w, 4096)
        }
        _ => false,
    }
}

fn is_gpu_alloc_failure(err: &anyhow::Error) -> bool {
    let detail = format!("{err:#}").to_lowercase();
    detail.contains("out of memory")
        || detail.contains("cudamalloc")
        || detail.contains("unable to allocate")
        || detail.contains("failed to allocate")
        || detail.contains("null result")
}

fn full_placement_vram_gb(pool: &VirtualCard) -> u32 {
    match pool.strategy {
        // Single-GPU full fit uses the primary card only.
        PoolStrategy::Single => primary_cuda_vram_gb(pool).max(pool.total_vram_gb),
        // TP full fit uses pooled VRAM (only when should_attempt_tensor_parallel).
        PoolStrategy::TensorParallel => pool.total_vram_gb,
        PoolStrategy::Vulkan | PoolStrategy::Metal => pool.total_vram_gb,
        PoolStrategy::CpuOnly => 0,
    }
}

/// llama.cpp CUDA tensor-parallel across mismatched consumer cards (e.g. 1650 Super +
/// 1050 Ti) commonly `abort()`s. Require same SKU + near-equal VRAM.
pub(crate) fn cuda_devices_compatible_for_tp(pool: &VirtualCard) -> bool {
    if pool.cuda_device_ids.len() < 2 {
        return false;
    }
    let names: Vec<String> = pool
        .devices
        .iter()
        .filter(|d| d.cuda_index.is_some())
        .map(|d| d.name.clone())
        .collect();
    let vrams = cuda_device_vram_gb(pool);
    crate::compute_pool::cuda_name_vram_homogeneous(&names, &vrams)
}

/// Tensor-parallel gpu-full is safe for *this* model when GPUs are homogeneous and
/// each can hold its weight slice plus local KV/compute overhead. Prefer single-GPU
/// full when the model fits the largest card. TP is for models that need pooled VRAM.
pub(crate) fn should_attempt_tensor_parallel(pool: &VirtualCard, weight_gb: Option<f64>) -> bool {
    if pool.cuda_device_ids.len() < 2 {
        return false;
    }
    if !cuda_devices_compatible_for_tp(pool) {
        return false;
    }
    let Some(w) = weight_gb.filter(|w| *w > 0.05) else {
        // Unknown size → do not risk a CUDA abort() on TP.
        return false;
    };
    // If the largest GPU can take the whole model, TP adds crash risk for no gain.
    if should_attempt_single_gpu_full(pool, weight_gb) {
        return false;
    }
    let vrams = cuda_device_vram_gb(pool);
    if vrams.len() != pool.cuda_device_ids.len() || vrams.is_empty() {
        return false;
    }
    let n = vrams.len() as f64;
    let min_v = f64::from(*vrams.iter().min().unwrap_or(&0));
    let total = f64::from(vrams.iter().copied().sum::<u32>());

    // llama.cpp TP is not a perfect weight/n split: reserve overhead per device
    // and for the pool so we never ask CUDA for an allocation that abort()s.
    const PER_GPU_OVERHEAD_GB: f64 = 2.0;
    const TOTAL_OVERHEAD_GB: f64 = 2.0;
    let per_need = w / n + PER_GPU_OVERHEAD_GB;
    let tot_need = w + TOTAL_OVERHEAD_GB;
    min_v + 0.05 >= per_need && total + 0.05 >= tot_need
}

/// CPU threads for llama.cpp decode / batch. GPU-full barely uses them; offload,
/// CPU slots, and KV-on-RAM paths do. Leave one logical core for the supervisor.
fn inference_thread_count(pool: &VirtualCard) -> i32 {
    let cores = crate::specs::cpu_logical_cores().max(1);
    let capped = match pool.strategy {
        PoolStrategy::CpuOnly => cores.clamp(2, 32),
        _ => cores.saturating_sub(1).clamp(2, 16),
    };
    capped as i32
}

/// Micro-batch for prompt eval. Default llama.cpp ubatch is 512; matching n_batch
/// on accelerator slots speeds long prefills without changing decode.
fn inference_ubatch(pool: &VirtualCard) -> u32 {
    match pool.strategy {
        PoolStrategy::CpuOnly => 512,
        _ => 2048,
    }
}

/// llama.cpp CUDA Flash Attention abort()s on pre-Ampere (Turing GTX 16 / RTX 20,
/// Pascal GTX 10, Tesla T4). The worker then dies with "closed stdout during invoke".
fn should_disable_flash_attn(pool: &VirtualCard) -> bool {
    match pool.strategy {
        PoolStrategy::Single | PoolStrategy::TensorParallel => {}
        PoolStrategy::Metal | PoolStrategy::Vulkan | PoolStrategy::CpuOnly => return false,
    }
    if let Some(cap) = crate::specs::live_cuda_compute_cap() {
        return cap < 80;
    }
    pool.devices
        .iter()
        .any(|d| crate::specs::nvidia_name_is_pre_ampere(&d.name))
}

/// llama.h `LLAMA_FLASH_ATTN_TYPE_DISABLED = 0`.
fn with_flash_attn_disabled(params: LlamaContextParams) -> LlamaContextParams {
    params.with_flash_attention_policy(unsafe { std::mem::transmute::<i32, _>(0) })
}

/// Whether a greedy all-layers load on the *primary* GPU is safe to attempt.
pub(crate) fn should_attempt_single_gpu_full(pool: &VirtualCard, weight_gb: Option<f64>) -> bool {
    let available = f64::from(primary_cuda_vram_gb(pool).max(1));
    match weight_gb {
        Some(w) if w > 0.05 => {
            available + 0.005 >= crate::models::full_host_need_from_weight(w, 4096)
        }
        _ => false,
    }
}

/// Whether a greedy all-layers GPU load is safe to *attempt* for this pool/model.
///
/// llama.cpp's CUDA backend often `abort()`s on OOM instead of returning an error,
/// which kills the agent process and looks like a disconnect.
#[cfg(test)]
pub(crate) fn should_attempt_gpu_full(pool: &VirtualCard, weight_gb: Option<f64>) -> bool {
    match pool.strategy {
        PoolStrategy::TensorParallel => {
            should_attempt_single_gpu_full(pool, weight_gb)
                || should_attempt_tensor_parallel(pool, weight_gb)
        }
        PoolStrategy::Single => should_attempt_single_gpu_full(pool, weight_gb),
        PoolStrategy::Vulkan | PoolStrategy::Metal => {
            let available = f64::from(full_placement_vram_gb(pool));
            let headroom = if matches!(pool.strategy, PoolStrategy::Metal) {
                3.0
            } else {
                2.0
            };
            match weight_gb {
                Some(w) if w > 0.05 => available + 0.05 >= w + headroom,
                _ => false,
            }
        }
        PoolStrategy::CpuOnly => false,
    }
}

fn single_gpu_full_params(device: usize) -> Result<LlamaModelParams> {
    let cuda_indices = cuda_ggml_device_indices();
    let mut params = LlamaModelParams::default()
        .with_use_mmap(true)
        .with_n_gpu_layers(999);
    
    // Only pin the device if it exists in the backend
    if cuda_indices.contains(&device) {
        params = params
            .with_devices(std::slice::from_ref(&device))
            .context("configure primary GPU for single-device full load")?;
    } else {
        warn!(
            device,
            available_devices = ?cuda_indices,
            "CUDA device not found in llama.cpp backend; loading with n_gpu_layers only"
        );
    }
    
    Ok(params)
}

/// Ordered load configurations. CUDA and Vulkan share the same ladder.
///
/// For multi-GPU pools, TP gpu-full is only queued when the model fits per-GPU;
/// otherwise we try largest-GPU full, then offload: never a blind TP that abort()s.
fn load_param_candidates(
    pool: &VirtualCard,
    model_path: Option<&Path>,
) -> Result<Vec<(&'static str, LlamaModelParams)>> {
    let weight = model_path.and_then(gguf_weight_gb);
    let n_layer = model_path
        .and_then(crate::models::gguf_shape)
        .filter(|s| s.usable())
        .map(|s| s.n_layer);
    load_param_candidates_with_plan(pool, weight, n_layer)
}

#[cfg(test)]
fn load_param_candidates_with_weight(
    pool: &VirtualCard,
    weight_gb: Option<f64>,
) -> Result<Vec<(&'static str, LlamaModelParams)>> {
    load_param_candidates_with_plan(pool, weight_gb, None)
}

/// When GGUF `block_count` is missing, assume heavy layers so `n_gpu_layers`
/// under-shoots. Overestimating layer count dumps a 47-layer MoE onto 17 GB.
pub(crate) fn estimated_n_layer(weight_gb: f64) -> u32 {
    const HEAVY_LAYER_GB: f64 = 0.5;
    if weight_gb <= 0.05 {
        return 1;
    }
    ((weight_gb / HEAVY_LAYER_GB).round() as u32).max(1)
}

/// How many repeating layers fit in `available_gb` after KV/compute/CUDA extra.
///
/// Layer count comes from GGUF `block_count` (or a heavy-layer estimate).
/// `offload_layer_budget` is only a VRAM-sized backstop when weight is unknown.
pub(crate) fn offload_layers_for_available(
    available_gb: f64,
    weight_gb: Option<f64>,
    n_layer: Option<u32>,
) -> u32 {
    let available_floor = available_gb.max(0.0).floor() as u32;
    let vram_guess = offload_layer_budget(available_floor);
    let Some(w) = weight_gb.filter(|w| *w > 0.05) else {
        return vram_guess;
    };
    let extra = crate::models::full_host_need_from_weight(w, 4096) - w;
    let for_weights = (available_gb.max(0.0) - extra).max(0.0);
    if for_weights < 0.01 || vram_guess == 0 {
        return 0;
    }
    // Fleet LAPTOP/SJVL: 1–2 GB live free after foreign occupancy still produced a
    // 2–4 layer "offload" that mmap'd a 5+ GB GGUF for minutes and wedged the slot.
    // A partial offload only helps when free VRAM can host a meaningful weight slice.
    let min_useful = (w * 0.25).clamp(0.75, 2.0);
    if for_weights + 0.005 < min_useful {
        return 0;
    }
    let layers = n_layer
        .filter(|n| *n > 0)
        .unwrap_or_else(|| estimated_n_layer(w))
        .max(1);
    let per = w / f64::from(layers);
    let by_weight = if per > 0.01 {
        (for_weights / per).floor() as u32
    } else {
        vram_guess
    };
    by_weight.min(vram_guess)
}

fn load_param_candidates_with_plan(
    pool: &VirtualCard,
    weight_gb: Option<f64>,
    n_layer: Option<u32>,
) -> Result<Vec<(&'static str, LlamaModelParams)>> {
    let mut candidates = Vec::new();

    if matches!(pool.strategy, PoolStrategy::CpuOnly) {
        candidates.push((
            "cpu-only",
            LlamaModelParams::default()
                .with_use_mmap(true)
                .with_n_gpu_layers(0),
        ));
        return Ok(candidates);
    }

    if matches!(pool.strategy, PoolStrategy::Metal)
        && METAL_GPU_DECODE_UNRELIABLE.load(Ordering::Relaxed)
    {
        info!(
            "Metal GPU decode previously collapsed; loading n_gpu_layers=0 (unified memory)"
        );
        candidates.push((
            "cpu-metal",
            LlamaModelParams::default()
                .with_use_mmap(true)
                .with_n_gpu_layers(0),
        ));
        return Ok(candidates);
    }

    let advertised = full_placement_vram_gb(pool);
    let available = live_placement_vram_gb(advertised);

    // A single local GPU may be too small for the whole model. The shard
    // coordinator still has to load across the attached RPC devices.
    if super::rpc_fabric::is_shard_coordinator()
        && !super::rpc_fabric::rpc_device_indices().is_empty()
    {
        candidates.push(("lattice-shard", model_params_for_pool(pool)?));
    }

    match pool.strategy {
        PoolStrategy::TensorParallel => {
            // Prefer largest single GPU whenever the model fits there. TP on mixed
            // consumer cards (and on tiny models that already fit one GPU) has been
            // aborting the process via ggml-cuda.cu. Pooled VRAM must not make a
            // 2×4 GB box attempt gpu-full on one 4 GB card.
            if gpu_full_fits_available(available, weight_gb)
                && should_attempt_single_gpu_full(pool, weight_gb)
            {
                if let Some(primary) = primary_cuda_device(pool) {
                    info!(
                        weight_gb = weight_gb.unwrap_or(-1.0),
                        primary_vram_gb = available,
                        gpus = pool.cuda_device_ids.len(),
                        "model fits largest GPU; using single-device full (not tensor-parallel)"
                    );
                    candidates.push(("gpu-full", single_gpu_full_params(primary as usize)?));
                }
            } else if gpu_full_fits_available(available, weight_gb)
                && should_attempt_tensor_parallel(pool, weight_gb)
            {
                info!(
                    weight_gb = weight_gb.unwrap_or(-1.0),
                    gpus = pool.cuda_device_ids.len(),
                    total_vram_gb = pool.total_vram_gb,
                    "using tensor-parallel gpu-full (model exceeds single GPU)"
                );
                candidates.push(("gpu-full", model_params_for_pool(pool)?));
            } else if should_attempt_layer_pod(pool, live_pooled_vram_gb(advertised), weight_gb) {
                info!(
                    weight_gb = weight_gb.unwrap_or(-1.0),
                    gpus = pool.cuda_device_ids.len(),
                    total_vram_gb = pool.total_vram_gb,
                    "using layer-split pod gpu-full across mixed GPUs"
                );
                candidates.push(("gpu-full", model_params_for_pool(pool)?));
            } else {
                info!(
                    weight_gb = weight_gb.unwrap_or(-1.0),
                    min_vram_gb = cuda_device_vram_gb(pool).into_iter().min().unwrap_or(0),
                    primary_vram_gb = available,
                    pooled_free_gb = format!("{:.2}", live_pooled_vram_gb(advertised)),
                    tp_compatible = cuda_devices_compatible_for_tp(pool),
                    "skipping gpu-full (model does not fit GPUs safely); starting at offload"
                );
            }
        }
        PoolStrategy::Single | PoolStrategy::Vulkan | PoolStrategy::Metal => {
            if gpu_full_fits_available(available, weight_gb) {
                candidates.push(("gpu-full", model_params_for_pool(pool)?));
            } else {
                info!(
                    available_vram_gb = available,
                    weight_gb = weight_gb.unwrap_or(-1.0),
                    need_gb = format!(
                        "{:.2}",
                        crate::models::full_host_need_from_weight(weight_gb.unwrap_or(0.0), 4096)
                    ),
                    "skipping gpu-full placement (plan exceeds live free); starting at offload"
                );
            }
        }
        PoolStrategy::CpuOnly => {}
    }

    // Offload layer count from *free* VRAM and weight, not nameplate. A 10 GB
    // 3080 with 1 GB free must not try 32-layer offload (CUDA abort). A 48 GB
    // Turing card with 17 GB free must not offload all 47 GLM layers.
    let budget =
        offload_layers_for_available(available, weight_gb, n_layer).min(pool.gpu_layer_budget);
    if budget >= 1 && budget < 999 {
        match pool.strategy {
            PoolStrategy::Vulkan => {
                candidates.push(("gpu-offload", vulkan_offload_params(budget)?));
                let reduced = (budget / 2).max(1);
                if reduced < budget {
                    candidates.push(("gpu-offload-reduced", vulkan_offload_params(reduced)?));
                }
            }
            PoolStrategy::Metal => {
                candidates.push(("gpu-offload", metal_offload_params(budget)?));
                let reduced = (budget / 2).max(1);
                if reduced < budget {
                    candidates.push(("gpu-offload-reduced", metal_offload_params(reduced)?));
                }
            }
            PoolStrategy::Single | PoolStrategy::TensorParallel => {
                if let Some(primary) = primary_cuda_device(pool) {
                    let device = primary as usize;
                    candidates.push(("gpu-offload", cuda_offload_params(device, budget)?));
                    let reduced = (budget / 2).max(1);
                    if reduced < budget {
                        candidates
                            .push(("gpu-offload-reduced", cuda_offload_params(device, reduced)?));
                    }
                }
            }
            PoolStrategy::CpuOnly => {}
        }
    }

    // Apple Silicon unified memory can host the GGUF on CPU if GPU kernels
    // decode garbage (or GPU tiers OOM). Discrete CUDA/Vulkan slots must not
    // silently fall through to 0 layers.
    if matches!(pool.strategy, PoolStrategy::Metal)
        && !candidates.iter().any(|(label, _)| *label == "cpu-metal")
    {
        candidates.push((
            "cpu-metal",
            LlamaModelParams::default()
                .with_use_mmap(true)
                .with_n_gpu_layers(0),
        ));
    }

    if candidates.is_empty() {
        anyhow::bail!(
            "insufficient_vram: GPU slot has no placeable offload (live free VRAM too small)"
        );
    }

    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_pool::{
        build_virtual_card, offload_layer_budget, vulkan_runtime_supported, PoolDevice,
    };
    use crate::specs::ComputeDevice;

    /// Real-model check of the thinking switch and the opening-tag fix. Skipped
    /// unless a GGUF is given:
    /// SCALATTICE_TEST_GGUF=/path/model.gguf cargo test --bin scalattice-agent \
    ///   real_model_thinking_switch -- --ignored --nocapture
    #[test]
    #[ignore = "needs SCALATTICE_TEST_GGUF pointing at a real chat model"]
    fn real_model_thinking_switch() {
        let Ok(path) = std::env::var("SCALATTICE_TEST_GGUF") else {
            return;
        };
        init_backend().expect("init llama backend");
        let card = VirtualCard {
            devices: vec![PoolDevice {
                id: "cpu:0".into(),
                kind: "cpu".into(),
                name: "CPU".into(),
                vram_gb: 0,
                cuda_index: None,
            }],
            strategy: crate::compute_pool::PoolStrategy::CpuOnly,
            display_name: "CPU".into(),
            total_vram_gb: 0,
            tensor_split: vec![],
            cuda_device_ids: vec![],
            uses_vulkan: false,
            gpu_layer_budget: 0,
        };
        // An admin-defined control with values the agent has never heard of: it must
        // follow these, not `/think` and `/no_think`.
        let builtin = |on: &str, off: &str| crate::protocol::ControlSpec {
            name: "thinking".into(),
            options: vec![
                crate::protocol::ControlOption { id: "on".into(), value: on.into(), on: true },
                crate::protocol::ControlOption { id: "off".into(), value: off.into(), on: false },
            ],
            default_option: String::new(),
            local_agent: "auto".into(),
            response: crate::protocol::ControlResponse {
                reasoning_open: "<think>".into(),
                reasoning_close: "</think>".into(),
            },
        };
        let custom = crate::protocol::ControlSpec {
            local_agent: "empty_block".into(),
            ..builtin("/deep", "/quiet")
        };
        let pick = |id: &str| -> crate::protocol::ControlSelection {
            [("thinking".to_string(), id.to_string())].into_iter().collect()
        };
        let stock = vec![builtin("/think", "/no_think")];
        let custom_set = vec![custom];
        let cases: [(&str, Vec<crate::protocol::ControlSpec>, crate::protocol::ControlSelection); 5] = [
            ("What is 2+2? Answer in one short sentence.", stock.clone(), Default::default()),
            ("What is 2+2? Answer in one short sentence. /no_think", stock.clone(), pick("off")),
            ("What is 2+2? Answer in one short sentence. /think", stock.clone(), pick("on")),
            ("What is 2+2? Answer in one short sentence. /deep", custom_set.clone(), pick("on")),
            ("What is 2+2? Answer in one short sentence. /quiet", custom_set.clone(), pick("off")),
        ];
        for (user, controls, selection) in cases {
            let cfg = GenerateConfig {
                model_path: PathBuf::from(&path),
                pool: card.clone(),
                messages: vec![crate::protocol::ChatMessage {
                    role: "user".into(),
                    content: user.into(),
                    images: Vec::new(),
                }],
                // Large enough that the short-completion rule does not force thinking off.
                max_tokens: 768,
                model_id: "real-model-test".into(),
                n_ctx: 4096,
                offload_kqv: false,
                chat_template: "gguf".into(),
                short_completion_cutoff: "auto".into(),
                controls,
                selection,
            };
            let out = generate_with_callback(&cfg, |_| {}).expect("generate");
            println!("=== {user}\n{}\n", out.content);
        }
    }

    #[test]
    fn vocab_zero_run_trips_after_eight_bangs() {
        let mut run = 0u32;
        for _ in 0..7 {
            assert!(!bump_vocab_zero_run(LlamaToken(0), "!", &mut run));
        }
        assert!(bump_vocab_zero_run(LlamaToken(0), "!", &mut run));
        run = 0;
        assert!(!bump_vocab_zero_run(LlamaToken(0), "!", &mut run));
        assert!(!bump_vocab_zero_run(LlamaToken(42), "Hi", &mut run));
        assert_eq!(run, 0);
        // Mistral/Ministral vocab[0] is typically <unk>, not `!` — still trips.
        run = 0;
        for _ in 0..7 {
            assert!(!bump_vocab_zero_run(LlamaToken(0), "<unk>", &mut run));
        }
        assert!(bump_vocab_zero_run(LlamaToken(0), "<unk>", &mut run));
        assert!(is_cpu_load_label("cpu-metal"));
        assert!(is_cpu_load_label("cpu-only"));
        assert!(!is_cpu_load_label("gpu-full"));
        assert!(is_vocab_zero_collapse(&anyhow!("{VOCAB_ZERO_COLLAPSE}: repeated")));
        assert!(!is_vocab_zero_collapse(&anyhow!("out of memory")));
    }

    fn gpu_and_cpu(vram_gb: u32) -> VirtualCard {
        build_virtual_card(&[
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "Test GPU".into(),
                vram_gb: Some(vram_gb),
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
        ])
        .unwrap()
    }

    fn dual_gpu(a_gb: u32, b_gb: u32) -> VirtualCard {
        dual_gpu_named(a_gb, b_gb, "RTX 4090", "RTX 4090")
    }

    fn dual_gpu_named(a_gb: u32, b_gb: u32, name_a: &str, name_b: &str) -> VirtualCard {
        build_virtual_card(&[
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: name_a.into(),
                vram_gb: Some(a_gb),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
            ComputeDevice {
                id: "nvidia:1".into(),
                kind: "discrete".into(),
                name: name_b.into(),
                vram_gb: Some(b_gb),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
        ])
        .unwrap()
    }

    fn cascade_labels(pool: &VirtualCard, weight_gb: Option<f64>) -> Vec<&'static str> {
        load_param_candidates_with_weight(pool, weight_gb)
            .unwrap()
            .into_iter()
            .map(|(label, _)| label)
            .collect()
    }

    #[test]
    fn roomy_single_gpu_tries_full_then_offload_cascade() {
        for vram in [12u32, 24] {
            let pool = gpu_and_cpu(vram);
            assert_eq!(pool.strategy, PoolStrategy::Single);
            assert_eq!(
                cascade_labels(&pool, Some(4.0)),
                vec!["gpu-full", "gpu-offload", "gpu-offload-reduced"]
            );
        }
    }

    #[test]
    fn small_vram_skips_gpu_full_when_weights_do_not_fit() {
        let pool = gpu_and_cpu(4);
        assert_eq!(pool.strategy, PoolStrategy::Single);
        // ~5GB Q4 8B on 4GB card: must not attempt gpu-full (CUDA abort risk).
        assert_eq!(
            cascade_labels(&pool, Some(4.7)),
            vec!["gpu-offload", "gpu-offload-reduced"]
        );
        assert!(!should_attempt_gpu_full(&pool, Some(4.7)));
    }

    #[test]
    fn eight_gb_fits_qwen8b_full() {
        let pool = gpu_and_cpu(8);
        assert!(should_attempt_gpu_full(&pool, Some(4.68)));
        assert_eq!(
            cascade_labels(&pool, Some(4.68)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced"]
        );
    }

    #[test]
    fn dual_small_gpus_skip_unsafe_full_for_large_model() {
        let pool = dual_gpu(4, 4);
        assert_eq!(pool.strategy, PoolStrategy::TensorParallel);
        assert_eq!(pool.cuda_device_ids, vec![0, 1]);
        // ~4.7GB weights: per-GPU need ≈ 2.35+2 > 4GB → no TP; single also too small.
        assert!(!should_attempt_tensor_parallel(&pool, Some(4.7)));
        assert!(!should_attempt_single_gpu_full(&pool, Some(4.7)));
        assert_eq!(
            cascade_labels(&pool, Some(4.7)),
            vec!["gpu-offload", "gpu-offload-reduced"]
        );
    }

    #[test]
    fn chillblast_mixed_gpus_pool_is_single_not_tp() {
        // Real Chillblast box: 1650 Super + 1050 Ti. Pool demotes to Single.
        let pool = dual_gpu_named(4, 4, "GTX 1650 SUPER", "GTX 1050 Ti");
        assert_eq!(pool.strategy, PoolStrategy::Single);
        assert_eq!(pool.cuda_device_ids.len(), 1);
        assert!(!cuda_devices_compatible_for_tp(&pool));
        assert!(!should_attempt_tensor_parallel(&pool, Some(1.2)));
        assert!(should_attempt_single_gpu_full(&pool, Some(1.2)));
        assert_eq!(
            cascade_labels(&pool, Some(1.2)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced"]
        );
    }

    #[test]
    fn dual_gpus_prefer_single_when_model_fits_one_card() {
        let pool = dual_gpu(24, 24);
        // Fits one 24GB card → must not open TP (even though TP math would pass).
        assert!(should_attempt_single_gpu_full(&pool, Some(20.0)));
        assert!(!should_attempt_tensor_parallel(&pool, Some(20.0)));
        assert_eq!(
            cascade_labels(&pool, Some(20.0)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced"]
        );
    }

    #[test]
    fn dual_gpus_use_tp_when_model_exceeds_single_gpu() {
        let pool = dual_gpu(24, 24);
        // 30GB weights: too big for one 24GB card, OK as TP slices on 2×24.
        assert!(!should_attempt_single_gpu_full(&pool, Some(30.0)));
        assert!(should_attempt_tensor_parallel(&pool, Some(30.0)));
        assert_eq!(
            cascade_labels(&pool, Some(30.0)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced"]
        );
    }

    #[test]
    fn dual_gpus_fall_back_to_largest_full_when_tp_slice_too_big() {
        // 14GB model on 2×8GB: TP slice ≈7+2 > 8 → skip TP; primary 8 < 14+2 → offload.
        let pool = dual_gpu(8, 8);
        assert!(!should_attempt_tensor_parallel(&pool, Some(14.0)));
        assert!(!should_attempt_single_gpu_full(&pool, Some(14.0)));
        assert_eq!(
            cascade_labels(&pool, Some(14.0)),
            vec!["gpu-offload", "gpu-offload-reduced"]
        );
    }

    #[test]
    fn roomy_multi_gpu_uses_single_full_for_small_model() {
        let pool = dual_gpu(24, 24);
        assert_eq!(pool.strategy, PoolStrategy::TensorParallel);
        assert_eq!(
            cascade_labels(&pool, Some(4.0)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced"]
        );
        assert!(!should_attempt_tensor_parallel(&pool, Some(4.0)));
        assert!(should_attempt_single_gpu_full(&pool, Some(4.0)));
    }

    #[test]
    fn flash_attn_disabled_on_turing_not_ampere() {
        let turing = build_virtual_card(&[
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "NVIDIA GeForce GTX 1660 SUPER".into(),
                vram_gb: Some(6),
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
        ])
        .unwrap();
        let ampere = build_virtual_card(&[
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "NVIDIA GeForce RTX 3080".into(),
                vram_gb: Some(10),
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
        ])
        .unwrap();
        assert!(should_disable_flash_attn(&turing));
        assert!(!should_disable_flash_attn(&ampere));
    }

    fn metal_card(name: &str, vram_gb: u32) -> VirtualCard {
        VirtualCard {
            devices: vec![PoolDevice {
                id: "metal:0".into(),
                kind: "metal".into(),
                name: name.into(),
                vram_gb,
                cuda_index: None,
            }],
            strategy: PoolStrategy::Metal,
            display_name: name.into(),
            total_vram_gb: vram_gb,
            tensor_split: vec![],
            cuda_device_ids: vec![],
            uses_vulkan: false,
            gpu_layer_budget: offload_layer_budget(vram_gb),
        }
    }

    #[test]
    fn metal_pool_keeps_gpu_cascade_and_ends_with_cpu() {
        let pool = metal_card("Apple M4", 16);
        assert!(!should_disable_flash_attn(&pool));
        assert_eq!(
            cascade_labels(&pool, Some(4.0)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced", "cpu-metal"]
        );
        let big = metal_card("Apple M1 Max GPU", 64);
        assert_eq!(
            cascade_labels(&big, Some(16.0)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced", "cpu-metal"]
        );
    }

    #[test]
    fn amd_vulkan_pool_uses_same_cascade_ladder() {
        if !vulkan_runtime_supported() {
            return;
        }
        let pool = build_virtual_card(&[ComputeDevice {
            id: "amd:0".into(),
            kind: "discrete".into(),
            name: "AMD Radeon RX 6800".into(),
            vram_gb: Some(16),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert_eq!(pool.strategy, PoolStrategy::Vulkan);
        assert_eq!(
            cascade_labels(&pool, Some(4.0)),
            vec!["gpu-full", "gpu-offload", "gpu-offload-reduced"]
        );
    }

    #[test]
    fn unified_prefault_fits_20gb_on_64gb_mac() {
        let gib = 1024u64 * 1024 * 1024;
        assert!(gguf_fits_unified_prefault(20 * gib, 64));
        assert!(gguf_fits_unified_prefault(40 * gib, 64));
        // 64 - 2*8 = 48 GiB working set; 50 GiB would squeeze the OS.
        assert!(!gguf_fits_unified_prefault(50 * gib, 64));
        assert!(!gguf_fits_unified_prefault(20 * gib, 16));
    }

    #[test]
    fn glm_flash_offload_does_not_claim_all_layers_on_partial_free() {
        // 19.8 GB MoE, 47 layers, 17 GB live free: must leave KV/compute room.
        let n = offload_layers_for_available(17.0, Some(19.77), Some(47));
        assert!(n > 0, "{n}");
        assert!(n < 47, "would dump all layers into 17 GB free, got {n}");
        let guessed = offload_layers_for_available(17.0, Some(19.77), None);
        assert!(
            guessed < 47,
            "missing shape must not dump all layers, got {guessed}"
        );
        assert!(estimated_n_layer(19.77) < 47);
        assert_eq!(estimated_n_layer(4.7), 9);
    }

    #[test]
    fn tiny_live_free_refuses_token_offload_of_large_weight() {
        // Fleet LAPTOP/SJVL: 1–2 GB free on a 4–8 GB card still produced a
        // multi-layer offload that mmap'd ~5.5 GB for minutes.
        assert_eq!(offload_layers_for_available(1.0, Some(5.5), Some(32)), 0);
        assert_eq!(offload_layers_for_available(2.0, Some(5.5), Some(32)), 0);
        // Enough free for a meaningful slice should still offload.
        let n = offload_layers_for_available(4.0, Some(5.5), Some(32));
        assert!(n > 0, "{n}");
        // A nearly full 4 GB card still has the fraction the floor used to drop.
        let almost = offload_layers_for_available(3.93, Some(5.5), Some(32));
        assert!(almost > 0, "{almost}");
    }

    #[test]
    fn cpu_only_pool_uses_cpu_only_candidate() {
        let pool = build_virtual_card(&[ComputeDevice {
            id: "cpu:0".into(),
            kind: "cpu".into(),
            name: "CPU".into(),
            vram_gb: None,
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert_eq!(pool.strategy, PoolStrategy::CpuOnly);
        assert_eq!(cascade_labels(&pool, Some(4.0)), vec!["cpu-only"]);
    }

    #[test]
    fn starved_gpu_slot_fails_instead_of_cpu_only() {
        let pool = gpu_and_cpu(1);
        assert_eq!(pool.strategy, PoolStrategy::Single);
        let err = load_param_candidates_with_weight(&pool, Some(4.7)).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("insufficient_vram"), "{msg}");
    }
}
