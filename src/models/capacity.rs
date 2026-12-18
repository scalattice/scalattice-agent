#[cfg(test)]
use crate::compute_pool::{build_compute_slots, build_tp_card_for_group, build_virtual_card};
use crate::compute_pool::{PoolStrategy, VirtualCard};
use crate::protocol::CatalogModel;
#[cfg(test)]
use crate::specs::ComputeDevice;

use super::vram_plan::{extras_without_kv_gb, gpu_weights_need_gb, job_n_ctx, kv_gb};

fn gb_ceil(v: Option<f64>) -> u32 {
    let n = v.unwrap_or(0.0);
    if n <= 0.0 {
        return 0;
    }
    n.ceil().min(u32::MAX as f64) as u32
}

/// Platform default for CPU/offload RAM headroom (GB). Matches server
/// `DEFAULT_CPU_RAM_HEADROOM_GB`; used only until `ready` sets the live value.
pub const DEFAULT_CPU_RAM_HEADROOM_GB: u32 = 2;

fn model_is_vision(model: &CatalogModel) -> bool {
    model.vision_model
}

pub fn hosting_min_vram_gb(model: &CatalogModel) -> u32 {
    gb_ceil(model.min_vram_gb)
}

fn llama_weight_gb(model: &CatalogModel) -> f64 {
    model
        .weight_size_gb
        .filter(|w| *w > 0.05)
        .or_else(|| {
            super::storage::resolve_model_gguf(&model.runtime_model).and_then(|path| {
                std::fs::metadata(path)
                    .ok()
                    .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
            })
        })
        .unwrap_or(0.0)
}

fn llama_shape(model: &CatalogModel) -> Option<super::gguf_arch::GgufShape> {
    super::storage::resolve_model_gguf(&model.runtime_model)
        .and_then(|path| super::gguf_arch::gguf_shape(&path))
}

fn mmproj_gb(model: &CatalogModel, need_vision: bool) -> f64 {
    if need_vision {
        model.mmproj_size_gb.filter(|v| *v > 0.0).unwrap_or(0.0)
    } else {
        0.0
    }
}

fn effective_job_n_ctx(model: &CatalogModel, need_vision: bool, n_ctx_override: u32) -> u32 {
    let catalog = job_n_ctx(model, need_vision).max(1);
    if n_ctx_override > 0 {
        n_ctx_override.min(catalog).max(512)
    } else {
        catalog
    }
}

fn llama_job_parts(
    model: &CatalogModel,
    need_vision: bool,
    n_ctx_override: u32,
) -> (u32, f64, f64, f64, f64) {
    let n_ctx = effective_job_n_ctx(model, need_vision, n_ctx_override);
    let weight = llama_weight_gb(model);
    let shape = llama_shape(model);
    let kv = kv_gb(weight, shape, n_ctx);
    let extras = extras_without_kv_gb(weight, shape, n_ctx);
    (n_ctx, weight, kv, extras, mmproj_gb(model, need_vision))
}

/// GPU-full host need for a specific llama window. `n_ctx_override` 0 = catalog.
/// When a job window is set, do not apply the catalog-wide hosting floor (that
/// floor is sized for maxContextTokens, not prompt+max_tokens).
pub fn gpu_full_host_need_gb_at(
    model: &CatalogModel,
    need_vision: bool,
    n_ctx_override: u32,
) -> f64 {
    if !need_vision && n_ctx_override == 0 {
        if let Some(v) = model.catalog_gpu_full_vram_gb() {
            return v.max(f64::from(hosting_min_vram_gb(model)));
        }
    }
    let (_n_ctx, weight, kv, extras, mmproj) = llama_job_parts(model, need_vision, n_ctx_override);
    let need = weight + kv + extras + mmproj;
    let catalog_floor = if need_vision {
        f64::from(image_job_min_vram_gb(model))
    } else if n_ctx_override == 0 {
        f64::from(hosting_min_vram_gb(model))
    } else {
        0.0
    };
    need.max(catalog_floor)
}

fn gpu_weights_need_gb_for_job(model: &CatalogModel, need_vision: bool) -> f64 {
    gpu_weights_need_gb_at(model, need_vision, 0)
}

fn gpu_weights_need_gb_at(model: &CatalogModel, need_vision: bool, n_ctx_override: u32) -> f64 {
    if !need_vision && n_ctx_override == 0 {
        if let Some(v) = model.catalog_gpu_weights_vram_gb() {
            return v;
        }
    }
    let n_ctx = effective_job_n_ctx(model, need_vision, n_ctx_override);
    let weight = llama_weight_gb(model);
    gpu_weights_need_gb(weight, llama_shape(model), n_ctx) + mmproj_gb(model, need_vision)
}

fn job_kv_gb(model: &CatalogModel, need_vision: bool) -> f64 {
    job_kv_gb_at(model, need_vision, 0)
}

fn job_kv_gb_at(model: &CatalogModel, need_vision: bool, n_ctx_override: u32) -> f64 {
    if !need_vision && n_ctx_override == 0 {
        if let Some(v) = model.catalog_kv_cache_gb() {
            return v;
        }
    }
    llama_job_parts(model, need_vision, n_ctx_override).2
}

/// GiB of system RAM the KV cache needs when llama.cpp is not keeping it on the GPU.
pub fn kv_offload_ram_gb(model: &CatalogModel, need_vision: bool) -> u32 {
    gb_ceil(Some(job_kv_gb(model, need_vision))).max(1)
}

/// Pre-claim sys-RAM reserve when weights are already resident and KV is offloaded.
///
/// Full-window catalog KV (often 5–6 GiB at 32k) exceeds post-warm free RAM on
/// typical 16 GB laptops forever (fleet: Laptop / scalattice ornith — need 6 /
/// have 3–4). Cap the reserve so warm slots keep serving; a true llama OOM still
/// fails the invoke.
pub const WARM_KV_OFFLOAD_RAM_CAP_GB: u32 = 3;

pub fn warm_kv_offload_ram_need_gb(model: &CatalogModel, need_vision: bool) -> u32 {
    kv_offload_ram_gb(model, need_vision)
        .min(WARM_KV_OFFLOAD_RAM_CAP_GB)
        .max(1)
}

fn kv_ram_need_gb(model: &CatalogModel, need_vision: bool, cpu_ram_headroom_gb: u32) -> u32 {
    let kv = job_kv_gb(model, need_vision);
    let min_ram = gb_ceil(model.min_ram_gb);
    gb_ceil(Some(kv))
        .saturating_add(cpu_ram_headroom_gb)
        .max(min_ram)
        .max(1)
}

fn weight_plus_kv_ram_need_gb(
    model: &CatalogModel,
    need_vision: bool,
    cpu_ram_headroom_gb: u32,
) -> u32 {
    let weight = llama_weight_gb(model);
    let kv = job_kv_gb(model, need_vision);
    let min_ram = gb_ceil(model.min_ram_gb);
    gb_ceil(Some(weight + kv))
        .saturating_add(cpu_ram_headroom_gb)
        .max(min_ram)
}

/// System RAM can hold this chat model on the CPU slot: weights + KV + the
/// same headroom a CPU-only machine already uses. Image jobs stay on a GPU.
/// `free_gb` is installed RAM, or installed minus RAM already in use.
pub fn cpu_fallback_fits(model: &CatalogModel, free_gb: u32, cpu_ram_headroom_gb: u32) -> bool {
    if model.is_image_job() || llama_weight_gb(model) <= 0.05 {
        return false;
    }
    free_gb >= weight_plus_kv_ram_need_gb(model, false, cpu_ram_headroom_gb)
}

/// Whether the CPU slot is strong enough that a RAM-only run is likely to
/// finish under router timeouts. Weak consumer CPUs may hold weights in RAM
/// but still crawl into `invoke_timeout`; fat datacenter CPUs may earn.
///
/// Budget is continuous: about `CPU_GB_PER_LOGICAL_CORE` GB of Q4 weights per
/// logical thread (llama.cpp CPU decode scales with threads more than with
/// advertised GHz, which we do not get reliably on Windows/macOS). Unknown
/// cores (0) only allow a small model so old agents cannot re-open the
/// "30B on a laptop CPU" hole.
pub const CPU_GB_PER_LOGICAL_CORE: f64 = 0.75;

pub fn cpu_slot_capable(model: &CatalogModel, cpu_logical_cores: u32) -> bool {
    if model.is_image_job() {
        return false;
    }
    let weight = llama_weight_gb(model);
    if weight <= 0.05 {
        return false;
    }
    let cores = cpu_logical_cores;
    if cores == 0 {
        return weight <= 6.0;
    }
    let budget = f64::from(cores) * CPU_GB_PER_LOGICAL_CORE;
    weight <= budget + 0.05
}

/// CPU slot may serve this model: RAM covers weights+KV and the CPU is capable.
pub fn cpu_slot_may_serve(
    model: &CatalogModel,
    ram_gb: u32,
    cpu_ram_headroom_gb: u32,
    cpu_logical_cores: u32,
) -> bool {
    cpu_slot_capable(model, cpu_logical_cores)
        && cpu_fallback_fits(model, ram_gb, cpu_ram_headroom_gb)
}

/// System RAM this placement will need beyond the GPU/Metal pool — layer spill,
/// KV left in RAM, or a full CPU-slot load. Used so two concurrent slots do not
/// both commit the same free RAM.
pub fn placement_sys_ram_need_gb(
    model: &CatalogModel,
    card: &VirtualCard,
    need_vision: bool,
    cpu_ram_headroom_gb: u32,
) -> u32 {
    placement_sys_ram_need_gb_for_rpc_peers(
        model,
        card,
        need_vision,
        cpu_ram_headroom_gb,
        0,
        0,
    )
}

/// Sys-RAM reserve when this card loads with `peer_count` layer-RPC peers.
///
/// llama.cpp layer-splits weights across local + peer GPUs by free VRAM. Sys-RAM
/// spill must track the **local** weight/KV share — not the full single-machine
/// model — or coordinators falsely refuse (lab: need 8 / have 7 with peers dialed).
///
/// `peer_vram_gb_total` is the sum of peer card VRAM when known (0 = estimate).
/// Unknown peers are treated as half this card each (floor 2 GB), which biases
/// toward a larger local share and a conservative RAM reserve.
pub fn placement_sys_ram_need_gb_for_rpc_peers(
    model: &CatalogModel,
    card: &VirtualCard,
    need_vision: bool,
    cpu_ram_headroom_gb: u32,
    peer_count: usize,
    peer_vram_gb_total: u32,
) -> u32 {
    if model.is_image_job() {
        return 0;
    }
    match card.strategy {
        PoolStrategy::CpuOnly => {
            weight_plus_kv_ram_need_gb(model, need_vision, cpu_ram_headroom_gb)
        }
        PoolStrategy::Metal => 0, // unified memory already counted as the card pool
        _ => {
            let local_vram = f64::from(card.total_vram_gb);
            let full_weights = gpu_weights_need_gb_for_job(model, need_vision);
            let full_kv = job_kv_gb(model, need_vision);
            let (weights, kv) = if peer_count == 0 || local_vram <= 0.0 {
                (full_weights, full_kv)
            } else {
                let peer_vram = if peer_vram_gb_total > 0 {
                    f64::from(peer_vram_gb_total)
                } else {
                    peer_count as f64 * (local_vram * 0.5).max(2.0)
                };
                let pool = (local_vram + peer_vram).max(local_vram);
                let local_frac = (local_vram / pool).clamp(0.05, 1.0);
                (full_weights * local_frac, full_kv * local_frac)
            };
            let spilled = (weights - local_vram).max(0.0);
            let leftover = (local_vram - weights).max(0.0);
            let kv_ram = if peer_count == 0 {
                if kv_fits_on_gpu(local_vram, model, need_vision) {
                    0.0
                } else {
                    full_kv
                }
            } else {
                (kv - leftover).max(0.0)
            };
            let need = spilled + kv_ram;
            if need <= 0.05 {
                return if peer_count > 0 {
                    // RPC staging / host maps still need a small concurrent reserve.
                    cpu_ram_headroom_gb.max(1)
                } else {
                    0
                };
            }
            gb_ceil(Some(need))
                .saturating_add(cpu_ram_headroom_gb)
                .max(1)
        }
    }
}

fn unified_pool_gb(card: &VirtualCard, ram_gb: u32) -> f64 {
    f64::from(card.total_vram_gb.max(ram_gb))
}

/// True when leftover VRAM can hold the catalog KV (llama.cpp offload_kqv=true).
pub fn kv_fits_on_gpu(available_gb: f64, model: &CatalogModel, need_vision: bool) -> bool {
    kv_fits_on_gpu_at(available_gb, model, need_vision, 0)
}

pub fn kv_fits_on_gpu_at(
    available_gb: f64,
    model: &CatalogModel,
    need_vision: bool,
    n_ctx_override: u32,
) -> bool {
    available_gb + 0.005 >= gpu_full_host_need_gb_at(model, need_vision, n_ctx_override)
}

/// Catalog (or job/lease) window + whether llama.cpp should keep KV on the GPU.
/// `n_ctx_override` (when > 0) is the job/lease window; otherwise catalog size.
/// Mid-cards that hold weights but not full-window KV get `offload_kqv=false`
/// so sticky sessions can widen without migrating to a flagship GPU.
pub fn llama_context_plan_for_n_ctx(
    model: &CatalogModel,
    card: &VirtualCard,
    need_vision: bool,
    n_ctx_override: u32,
) -> (u32, bool) {
    let catalog = job_n_ctx(model, need_vision).max(1);
    let n_ctx = if n_ctx_override > 0 {
        n_ctx_override.min(catalog).max(512)
    } else {
        catalog
    };
    let offload_kqv = match card.strategy {
        PoolStrategy::CpuOnly => false,
        // Unified memory: keep KV on the Metal pool (no discrete VRAM/RAM split).
        PoolStrategy::Metal => true,
        _ => kv_fits_on_gpu_for_n_ctx(f64::from(card.total_vram_gb), model, need_vision, n_ctx),
    };
    (n_ctx, offload_kqv)
}

/// True when leftover VRAM after weights+scratch can hold KV for `n_ctx`.
fn kv_fits_on_gpu_for_n_ctx(
    available_gb: f64,
    model: &CatalogModel,
    need_vision: bool,
    n_ctx: u32,
) -> bool {
    let weight = llama_weight_gb(model);
    let shape = llama_shape(model);
    let weights_on_gpu = gpu_weights_need_gb(weight, shape, n_ctx) + mmproj_gb(model, need_vision);
    let leftover = available_gb - weights_on_gpu;
    if leftover <= 0.05 {
        return false;
    }
    let kv = kv_gb(weight, shape, n_ctx.max(1));
    leftover + 0.005 >= kv
}

/// True when `available_gb` (live free, else advertised) can take weights + KV
/// without CPU offload. Float slop only: not a 50 MB "maybe it fits" gift.
/// `n_ctx_override` 0 = catalog maxContextTokens window.
pub fn vram_can_gpu_full_at(
    available_gb: f64,
    model: &CatalogModel,
    catalog_min_vram: u32,
    need_vision: bool,
    n_ctx_override: u32,
) -> bool {
    if catalog_min_vram > 0 && available_gb + 0.005 < f64::from(catalog_min_vram) {
        return false;
    }
    available_gb + 0.005 >= gpu_full_host_need_gb_at(model, need_vision, n_ctx_override)
}

/// GPU floor for VL image attachments: catalog `minVramGbVision`.
/// Diffusers picture SKUs use `hosting_min_vram_gb` (catalog `minVramGb`) via
/// `can_host_image_model` — they are not VL.
pub fn image_job_min_vram_gb(model: &CatalogModel) -> u32 {
    if !model_is_vision(model) {
        return hosting_min_vram_gb(model);
    }
    let vision = gb_ceil(model.min_vram_gb_vision);
    if vision > 0 {
        return vision;
    }
    // Missing vision floor: weights + mmproj + slack — never full-window hosting KV.
    let w = llama_weight_gb(model);
    let mm = mmproj_gb(model, true);
    let computed = gb_ceil(Some(w + mm + 0.35));
    if computed > 0 {
        return computed;
    }
    hosting_min_vram_gb(model)
}

pub fn can_serve_vision_on_card(model: &CatalogModel, card: &VirtualCard) -> bool {
    let need = image_job_min_vram_gb(model);
    if need == 0 {
        return true;
    }
    card.total_vram_gb >= need && !matches!(card.strategy, PoolStrategy::CpuOnly)
}

/// True if any independent slot or homogeneous TP group can run image jobs for this model.
#[cfg(test)]
pub fn can_serve_vision_on_machine(
    model: &CatalogModel,
    devices: &[ComputeDevice],
    _ram_gb: u32,
) -> bool {
    if !model_is_vision(model) {
        return true;
    }
    let Ok(plan) = build_compute_slots(devices) else {
        return build_virtual_card(devices)
            .map(|card| can_serve_vision_on_card(model, &card))
            .unwrap_or(false);
    };
    if plan
        .slots
        .iter()
        .any(|slot| can_serve_vision_on_card(model, &slot.card))
    {
        return true;
    }
    for phys in plan.tp_groups.values() {
        if let Ok(tp) = build_tp_card_for_group(devices, phys) {
            if can_serve_vision_on_card(model, &tp) {
                return true;
            }
        }
    }
    false
}

fn can_host_image_model(model: &CatalogModel, card: &VirtualCard) -> bool {
    if matches!(
        card.strategy,
        PoolStrategy::TensorParallel | PoolStrategy::CpuOnly
    ) {
        return false;
    }
    if !crate::image::image_card_eligible(card) {
        return false;
    }
    match card.strategy {
        PoolStrategy::Metal if !crate::image::metal_image_available() => return false,
        _ => {}
    }
    let min_vram = hosting_min_vram_gb(model);
    min_vram == 0 || card.total_vram_gb >= min_vram
}

/// Whether this machine can download and serve a catalog model on its virtual compute card.
/// Chat/VL: catalog n_ctx KV must fit in leftover VRAM **or** system RAM (counted, not assumed).
/// Image-gen: one GPU ≥ catalog minVram, no token KV.
/// `cpu_ram_headroom_gb` comes from the server (`ready.cpuRamHeadroomGb`).
pub fn can_host_model(
    model: &CatalogModel,
    card: &VirtualCard,
    ram_gb: u32,
    cpu_ram_headroom_gb: u32,
) -> bool {
    can_host_model_at(model, card, ram_gb, cpu_ram_headroom_gb, 0)
}

/// Like [`can_host_model`] but sizes KV to `n_ctx_override` when > 0.
pub fn can_host_model_at(
    model: &CatalogModel,
    card: &VirtualCard,
    ram_gb: u32,
    cpu_ram_headroom_gb: u32,
    n_ctx_override: u32,
) -> bool {
    if model.is_image_job() {
        return can_host_image_model(model, card);
    }
    let need_vision = false;
    let unified = matches!(card.strategy, PoolStrategy::Metal);
    if unified {
        let need = gpu_full_host_need_gb_at(model, need_vision, n_ctx_override);
        let min_ram = gb_ceil(model.min_ram_gb);
        return unified_pool_gb(card, ram_gb) + 0.005 >= need.max(f64::from(min_ram));
    }

    let vram = f64::from(card.total_vram_gb);
    if kv_fits_on_gpu_at(vram, model, need_vision, n_ctx_override)
        && ram_gb >= gb_ceil(model.min_ram_gb)
    {
        return true;
    }

    let has_accelerator = matches!(
        card.strategy,
        PoolStrategy::Single
            | PoolStrategy::TensorParallel
            | PoolStrategy::Vulkan
            | PoolStrategy::Metal
    );
    let weights_need = gpu_weights_need_gb_at(model, need_vision, n_ctx_override);
    if has_accelerator && vram + 0.005 >= weights_need {
        return ram_gb >= kv_ram_need_gb(model, need_vision, cpu_ram_headroom_gb);
    }

    // Layer offload: GPU keeps the majority of weights. 8B/9B on 4 GB + RAM
    // completes; 30B weights on 8 GB hangs the invoke timeout.
    if has_accelerator
        && layer_offload_fits(
            vram,
            weights_need,
            model,
            need_vision,
            ram_gb,
            cpu_ram_headroom_gb,
        )
    {
        return true;
    }
    if card.strategy == PoolStrategy::CpuOnly {
        return ram_gb >= weight_plus_kv_ram_need_gb(model, need_vision, cpu_ram_headroom_gb);
    }

    false
}

/// GPU must hold most of the catalog weight file for offload to be viable.
/// Keep aligned with scalattice-server
/// `backend/src/utilities/scalattice/inference/inferencePolicyConstants.ts`.
const LAYER_OFFLOAD_MIN_GPU_FRACTION: f64 = 0.65;

/// Live free VRAM that still lets this SKU place (layer-offload floor, or
/// image catalog min). Leftover usage above this is not occupancy.
pub fn occupancy_min_vram_gb(model: &CatalogModel) -> f64 {
    if model.is_image_job() {
        return f64::from(hosting_min_vram_gb(model)).max(1.0);
    }
    let weights = model
        .weight_size_gb
        .filter(|w| *w > 0.05)
        .unwrap_or_else(|| gpu_weights_need_gb_for_job(model, false));
    if weights <= 0.0 {
        return f64::from(hosting_min_vram_gb(model)).max(1.0);
    }
    (weights * LAYER_OFFLOAD_MIN_GPU_FRACTION).max(1.0)
}

fn layer_offload_fits(
    vram: f64,
    weights_need: f64,
    model: &CatalogModel,
    need_vision: bool,
    ram_gb: u32,
    cpu_ram_headroom_gb: u32,
) -> bool {
    if vram <= 0.0 || weights_need <= 0.0 {
        return false;
    }
    // Fraction uses catalog weight file size; spill RAM still uses runtime need.
    let weight_for_frac = model
        .weight_size_gb
        .filter(|w| *w > 0.05)
        .unwrap_or(weights_need);
    if vram + 0.005 < weight_for_frac * LAYER_OFFLOAD_MIN_GPU_FRACTION {
        return false;
    }
    let spilled = (weights_need - vram).max(0.0);
    let ram_need = gb_ceil(Some(spilled + job_kv_gb(model, need_vision)))
        .saturating_add(cpu_ram_headroom_gb)
        .max(gb_ceil(model.min_ram_gb));
    ram_gb >= ram_need
}

/// True if any independent accelerator / Metal / Vulkan / TP slot can host,
/// or the CPU slot may serve under the capability gate.
/// Layer-offload does not run across the pool: two 2 GB cards are not a 4 GB
/// offload target. CPU earning stays available on strong CPUs even when a
/// tiny GPU is also present — assessed per slot, not "GPU poisons CPU".
///
/// This uses the card size and installed RAM the agent reports. Whether a
/// model is enabled or downloaded is the server's decision.
#[cfg(test)]
pub fn can_host_on_machine(
    model: &CatalogModel,
    devices: &[ComputeDevice],
    ram_gb: u32,
    cpu_ram_headroom_gb: u32,
) -> bool {
    can_host_on_machine_ex(
        model,
        devices,
        ram_gb,
        cpu_ram_headroom_gb,
        crate::specs::cpu_logical_cores(),
    )
}

#[cfg(test)]
pub fn can_host_on_machine_ex(
    model: &CatalogModel,
    devices: &[ComputeDevice],
    ram_gb: u32,
    cpu_ram_headroom_gb: u32,
    cpu_logical_cores: u32,
) -> bool {
    let Ok(plan) = build_compute_slots(devices) else {
        return build_virtual_card(devices)
            .map(|card| can_host_model(model, &card, ram_gb, cpu_ram_headroom_gb))
            .unwrap_or(false);
    };
    if plan.slots.iter().any(|slot| {
        slot.kind != "cpu" && can_host_model(model, &slot.card, ram_gb, cpu_ram_headroom_gb)
    }) {
        return true;
    }
    if model.is_image_job() {
        // Diffusers never claims a llama.cpp TP group or the CPU as one GPU.
        return false;
    }
    for phys in plan.tp_groups.values() {
        if let Ok(tp) = build_tp_card_for_group(devices, phys) {
            let min_vram = hosting_min_vram_gb(model);
            if !vram_can_gpu_full_at(f64::from(tp.total_vram_gb), model, min_vram, false, 0) {
                continue;
            }
            if can_host_model(model, &tp, ram_gb, cpu_ram_headroom_gb) {
                return true;
            }
        }
    }
    plan.slots.iter().any(|slot| slot.kind == "cpu")
        && cpu_slot_may_serve(model, ram_gb, cpu_ram_headroom_gb, cpu_logical_cores)
}

/// Best card for weight download sizing: largest single slot, else homogeneous TP pool.
#[cfg(test)]
pub fn preferred_download_card(devices: &[ComputeDevice]) -> anyhow::Result<VirtualCard> {
    let plan = build_compute_slots(devices)?;
    let mut best = plan
        .slots
        .iter()
        .filter(|s| s.kind != "cpu")
        .max_by_key(|s| s.card.total_vram_gb)
        .map(|s| s.card.clone());
    for phys in plan.tp_groups.values() {
        if let Ok(tp) = build_tp_card_for_group(devices, phys) {
            let take = best
                .as_ref()
                .map(|card| tp.total_vram_gb > card.total_vram_gb)
                .unwrap_or(true);
            if take {
                best = Some(tp);
            }
        }
    }
    best.or_else(|| plan.slots.first().map(|s| s.card.clone()))
        .ok_or_else(|| anyhow::anyhow!("no compute slots"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute_pool::vulkan_runtime_supported;

    fn catalog(min_vram: f64, weight: f64, min_ram: f64) -> CatalogModel {
        CatalogModel {
            model_id: "qwen-3-8b".into(),
            display_name: "Qwen3 8B".into(),
            runtime_model: "Qwen/Qwen3-8B".into(),
            job_kind: String::new(),
            chat_template: String::new(),
            short_completion_cutoff: String::new(),
            controls: Vec::new(),
            usd_per_image: 0.0,
            image_max_n: 0,
            max_context_tokens: 4096,
            regions: vec![],
            weight_size_gb: Some(weight),
            min_vram_gb: Some(min_vram),
            min_vram_gb_vision: None,
            vision_model: false,
            text_sibling_model_id: None,
            min_ram_gb: Some(min_ram),
            kv_cache_gb: None,
            gpu_full_vram_gb: None,
            gpu_weights_vram_gb: None,
            mmproj_size_gb: None,
            vision_max_images: None,
            vision_max_image_side_px: None,
            vision_max_image_pixels: None,
            weights: None,
        lattice_pieces: Vec::new(),
        }
    }

    fn vl_catalog(min_vram: f64, vision_vram: f64, weight: f64, min_ram: f64) -> CatalogModel {
        CatalogModel {
            model_id: "qwen-3-vl-8b".into(),
            display_name: "Qwen3 VL 8B".into(),
            runtime_model: "Qwen/Qwen3-VL-8B".into(),
            job_kind: String::new(),
            chat_template: String::new(),
            short_completion_cutoff: String::new(),
            controls: Vec::new(),
            usd_per_image: 0.0,
            image_max_n: 0,
            max_context_tokens: 8192,
            regions: vec![],
            weight_size_gb: Some(weight),
            min_vram_gb: Some(min_vram),
            min_vram_gb_vision: Some(vision_vram),
            vision_model: true,
            text_sibling_model_id: Some("qwen-3-8b".into()),
            min_ram_gb: Some(min_ram),
            kv_cache_gb: None,
            gpu_full_vram_gb: None,
            gpu_weights_vram_gb: None,
            mmproj_size_gb: None,
            vision_max_images: None,
            vision_max_image_side_px: None,
            vision_max_image_pixels: None,
            weights: None,
        lattice_pieces: Vec::new(),
        }
    }

    #[test]
    fn gpu_full_need_uses_plan_not_catalog_floor() {
        let qwen = catalog(4.0, 4.68, 8.0);
        let need = gpu_full_host_need_gb_at(&qwen, false, 0);
        assert!(need > 6.0, "{need}");
        assert!(need < 8.0, "{need}");
        assert!(!vram_can_gpu_full_at(6.0, &qwen, 4, false, 0));
        assert!(vram_can_gpu_full_at(10.0, &qwen, 4, false, 0));
        let eight_gb_ok = catalog(8.0, 5.0, 8.0);
        assert!(vram_can_gpu_full_at(8.0, &eight_gb_ok, 8, false, 0));
    }

    #[test]
    fn warm_kv_offload_reserve_caps_full_window_catalog() {
        let mut m = catalog(4.0, 5.5, 8.0);
        m.max_context_tokens = 32768;
        m.kv_cache_gb = Some(5.0);
        assert_eq!(kv_offload_ram_gb(&m, false), 5);
        assert_eq!(
            warm_kv_offload_ram_need_gb(&m, false),
            WARM_KV_OFFLOAD_RAM_CAP_GB
        );
        m.kv_cache_gb = Some(1.2);
        assert_eq!(warm_kv_offload_ram_need_gb(&m, false), 2);
    }

    #[test]
    fn rpc_peer_sys_ram_tracks_local_share_not_fixed_clamp() {
        // Tight 4 GB card + ~5.3 GB weights: solo spills; one peer should cut sys-RAM need.
        let mut m = catalog(4.0, 5.3, 8.0);
        m.kv_cache_gb = Some(2.0);
        m.gpu_weights_vram_gb = Some(5.3);
        let tight = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "GTX".into(),
            vram_gb: Some(4),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        let solo = placement_sys_ram_need_gb(&m, &tight, false, 2);
        let with_peer = placement_sys_ram_need_gb_for_rpc_peers(&m, &tight, false, 2, 1, 8);
        assert!(
            solo >= 4,
            "solo spill on a 4 GB card should reserve real sys RAM, got {solo}"
        );
        assert!(
            with_peer < solo,
            "rpc local share must need less sys RAM than full-model solo ({with_peer} vs {solo})"
        );
        // Fat 8 GB coordinator + 4 GB peer: local share fits → headroom only (not a 2–4 clamp).
        let fat = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "RTX".into(),
            vram_gb: Some(8),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        let fat_rpc = placement_sys_ram_need_gb_for_rpc_peers(&m, &fat, false, 2, 1, 4);
        assert!(
            fat_rpc <= 3,
            "local shard that fits GPU should only reserve headroom, got {fat_rpc}"
        );
        let known_big_peer = placement_sys_ram_need_gb_for_rpc_peers(&m, &fat, false, 2, 1, 24);
        assert!(
            known_big_peer <= fat_rpc,
            "larger peer VRAM ⇒ smaller local share ⇒ less or equal RAM need"
        );
    }

    #[test]
    fn catalog_fit_numbers_override_local_plan() {
        let mut m = catalog(4.0, 4.68, 8.0);
        m.max_context_tokens = 32768;
        m.gpu_full_vram_gb = Some(10.0);
        m.gpu_weights_vram_gb = Some(5.5);
        m.kv_cache_gb = Some(4.5);
        assert!((gpu_full_host_need_gb_at(&m, false, 0) - 10.0).abs() < 0.01);
        assert!(!vram_can_gpu_full_at(8.0, &m, 4, false, 0));
        let card = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "RTX 4060".into(),
            vram_gb: Some(8),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(&m, &card, 16, 2));
        assert!(!can_host_model(&m, &card, 6, 2));
        let (n_ctx, offload_kqv) = llama_context_plan_for_n_ctx(&m, &card, false, 0);
        assert_eq!(n_ctx, 32768);
        assert!(!offload_kqv);
        // Smaller lease window may still keep KV on GPU when leftover VRAM fits.
        let (small_ctx, small_offload) = llama_context_plan_for_n_ctx(&m, &card, false, 2048);
        assert_eq!(small_ctx, 2048);
        // 8 GB card with ~5.5 GB weights: short windows often fit KV on GPU.
        let _ = small_offload;
    }

    #[test]
    fn vulkan_amd_can_host_with_enough_ram() {
        if !vulkan_runtime_supported() {
            return;
        }
        let card = build_virtual_card(&[ComputeDevice {
            id: "amd:0".into(),
            kind: "discrete".into(),
            name: "AMD Radeon".into(),
            vram_gb: Some(8),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(&catalog(4.0, 5.0, 8.0), &card, 32, 2));
    }

    #[test]
    fn tiny_vulkan_slot_does_not_host_coder_sized_weights() {
        let card = VirtualCard {
            devices: vec![],
            strategy: PoolStrategy::Vulkan,
            display_name: "1 GB Vulkan".into(),
            total_vram_gb: 1,
            tensor_split: vec![],
            cuda_device_ids: vec![],
            uses_vulkan: true,
            gpu_layer_budget: 0,
        };
        assert!(!can_host_model(&catalog(8.0, 17.0, 16.0), &card, 32, 2));
    }

    #[test]
    fn cpu_only_hosts_when_ram_allows() {
        let card = build_virtual_card(&[ComputeDevice {
            id: "cpu:0".into(),
            kind: "cpu".into(),
            name: "CPU".into(),
            vram_gb: None,
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(&catalog(4.0, 5.0, 8.0), &card, 16, 2));
        assert!(!can_host_model(&catalog(4.0, 5.0, 8.0), &card, 4, 2));
    }

    #[test]
    fn mixed_gpus_either_slot_can_host_small_model() {
        let devices = [
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "GTX 1650 SUPER".into(),
                vram_gb: Some(4),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
            ComputeDevice {
                id: "nvidia:1".into(),
                kind: "discrete".into(),
                name: "GTX 1050 Ti".into(),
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
        assert!(can_host_on_machine(
            &catalog(4.0, 1.2, 4.0),
            &devices,
            32,
            2
        ));
    }

    #[test]
    fn dual_2gb_tp_does_not_host_coder_via_ram_offload() {
        let devices = [
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "NVIDIA T400".into(),
                vram_gb: Some(2),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
            ComputeDevice {
                id: "nvidia:1".into(),
                kind: "discrete".into(),
                name: "NVIDIA T400".into(),
                vram_gb: Some(2),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
        ];
        let card = preferred_download_card(&devices).unwrap();
        assert_eq!(card.total_vram_gb, 4);
        assert!(!can_host_model(&catalog(12.0, 11.7, 16.0), &card, 16, 2));
        // 16 GB meets the catalog RAM floor on the CPU slot. 12 GB does not.
        // Pin cores so this does not depend on the builder host's nproc.
        assert!(can_host_on_machine_ex(
            &catalog(12.0, 11.7, 16.0),
            &devices,
            16,
            2,
            32,
        ));
        assert!(!can_host_on_machine_ex(
            &catalog(12.0, 11.7, 16.0),
            &devices,
            12,
            2,
            32,
        ));
        assert!(
            !can_host_on_machine_ex(&catalog(12.0, 11.7, 16.0), &devices, 16, 2, 8),
            "8 cores cannot earn on ~12 GB weights"
        );
    }

    #[test]
    fn dual_2gb_tp_does_not_host_eight_b_via_offload() {
        let devices = [
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "NVIDIA T400".into(),
                vram_gb: Some(2),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
            ComputeDevice {
                id: "nvidia:1".into(),
                kind: "discrete".into(),
                name: "NVIDIA T400".into(),
                vram_gb: Some(2),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
        ];
        let card = preferred_download_card(&devices).unwrap();
        assert_eq!(card.total_vram_gb, 4);
        let eight_b = catalog(12.1, 5.0, 8.0);
        // The virtual 4 GB pool looks big enough to spill layers. Placement
        // does not offload onto that pool; 16 GB RAM can still hold the model
        // on the CPU slot. 6 GB RAM cannot, so the weights are not installed.
        assert!(can_host_model(&eight_b, &card, 16, 2));
        assert!(can_host_on_machine_ex(&eight_b, &devices, 16, 2, 16));
        assert!(!can_host_on_machine_ex(&eight_b, &devices, 6, 2, 16));
        let mut cpu_off = devices.to_vec();
        cpu_off.push(ComputeDevice {
            id: "cpu:0".into(),
            kind: "cpu".into(),
            name: "CPU".into(),
            vram_gb: None,
            vram_used_gb: None,
            util_pct: None,
            enabled: false,
        });
        assert!(
            !can_host_on_machine_ex(&eight_b, &cpu_off, 16, 2, 16),
            "system RAM switch off must not install a CPU-only model"
        );
    }

    #[test]
    fn eight_gb_gpu_does_not_host_coder_sized_weights() {
        let devices = [
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "NVIDIA GeForce RTX 5050".into(),
                vram_gb: Some(8),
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
        let gpu = [ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "NVIDIA GeForce RTX 5050".into(),
            vram_gb: Some(8),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }];
        let card = build_virtual_card(&gpu).unwrap();
        let coder = catalog(22.5, 19.0, 24.0);
        assert!(!can_host_model(&coder, &card, 31, 2));
        // Consumer CPU (8 cores): RAM alone is not enough to *earn* on 30B — too slow.
        assert!(!can_host_on_machine_ex(&coder, &devices, 31, 2, 8));
        // Fat CPU (32+ cores) + 31 GB RAM may host on the CPU slot.
        assert!(can_host_on_machine_ex(&coder, &devices, 31, 2, 32));
        assert!(!can_host_on_machine_ex(&coder, &devices, 20, 2, 32));
    }

    #[test]
    fn four_gb_hosts_eight_b_when_ram_covers_spilled_layers() {
        let card = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "GTX 1650 SUPER".into(),
            vram_gb: Some(4),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        let eight_b = catalog(10.7, 5.0, 8.0);
        assert!(can_host_model(&eight_b, &card, 16, 2));
        assert!(!can_host_model(&eight_b, &card, 6, 2));
        let fourteen_b = catalog(13.2, 9.0, 12.0);
        assert!(!can_host_model(&fourteen_b, &card, 16, 2));
    }

    #[test]
    fn eight_gb_hosts_fourteen_b_offload_but_not_coder() {
        let card = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "RTX 5050".into(),
            vram_gb: Some(8),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(&catalog(13.2, 9.0, 12.0), &card, 31, 2));
        assert!(!can_host_model(&catalog(22.5, 19.0, 24.0), &card, 31, 2));
    }

    #[test]
    fn vl_text_can_offload_on_four_gb_images_need_vision_vram() {
        let card = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "GTX 1650 SUPER".into(),
            vram_gb: Some(4),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(
            &vl_catalog(8.0, 12.0, 4.7, 8.0),
            &card,
            32,
            2
        ));
        assert!(!can_serve_vision_on_card(
            &vl_catalog(8.0, 12.0, 4.7, 8.0),
            &card
        ));
        assert!(!can_serve_vision_on_machine(
            &vl_catalog(8.0, 12.0, 4.7, 8.0),
            &[ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "GTX 1650 SUPER".into(),
                vram_gb: Some(4),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            }],
            32
        ));
        let card8 = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "RTX 4060".into(),
            vram_gb: Some(8),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(
            &vl_catalog(8.0, 12.0, 4.7, 8.0),
            &card8,
            32,
            2
        ));
        assert!(!can_serve_vision_on_card(
            &vl_catalog(8.0, 12.0, 4.7, 8.0),
            &card8
        ));
        let card12 = build_virtual_card(&[ComputeDevice {
            id: "nvidia:0".into(),
            kind: "discrete".into(),
            name: "RTX 3060".into(),
            vram_gb: Some(12),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(
            &vl_catalog(8.0, 12.0, 4.7, 8.0),
            &card12,
            32,
            2
        ));
        assert!(can_serve_vision_on_card(
            &vl_catalog(8.0, 12.0, 4.7, 8.0),
            &card12
        ));
    }

    #[test]
    fn vision_vram_uses_catalog_then_weight_mmproj_floor() {
        assert_eq!(image_job_min_vram_gb(&vl_catalog(8.0, 12.0, 4.7, 8.0)), 12);
        let mut model = vl_catalog(8.0, 99.0, 4.7, 8.0);
        model.min_vram_gb_vision = None;
        model.mmproj_size_gb = Some(0.9);
        // weights 4.7 + mmproj 0.9 + slack 0.35 → ceil 6
        assert_eq!(image_job_min_vram_gb(&model), 6);
    }

    #[test]
    fn small_job_window_fits_8gb_vl_card() {
        let model = vl_catalog(8.0, 8.0, 6.0, 12.0);
        let need_catalog = gpu_full_host_need_gb_at(&model, true, 0);
        assert!(
            need_catalog > 8.0,
            "catalog window should exceed 8GB, got {need_catalog}"
        );
        let need_job = gpu_full_host_need_gb_at(&model, true, 512);
        assert!(
            need_job <= 8.0 + 0.05,
            "512-token VL job should fit 8GB, got {need_job}"
        );
        assert!(vram_can_gpu_full_at(8.0, &model, 8, true, 512));
    }

    #[test]
    fn occupancy_floor_tracks_offload_fraction_of_weights() {
        let mut model = catalog(24.0, 16.0, 16.0);
        model.gpu_weights_vram_gb = Some(16.0);
        let want = 16.0 * 0.65;
        assert!((occupancy_min_vram_gb(&model) - want).abs() < 0.01);
        assert_eq!(occupancy_min_vram_gb(&image_catalog(16.0)), 16.0);
    }

    fn image_catalog(min_vram: f64) -> CatalogModel {
        CatalogModel {
            model_id: "qwen-image".into(),
            display_name: "Qwen Image".into(),
            runtime_model: "Qwen/Qwen-Image".into(),
            job_kind: "image".into(),
            chat_template: String::new(),
            short_completion_cutoff: String::new(),
            controls: Vec::new(),
            usd_per_image: 0.03,
            image_max_n: 1,
            max_context_tokens: 0,
            regions: vec![],
            weight_size_gb: Some(40.0),
            min_vram_gb: Some(min_vram),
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
            weights: None,
        lattice_pieces: Vec::new(),
        }
    }

    #[test]
    fn amd_discrete_hosts_image_sku() {
        if !vulkan_runtime_supported() {
            return;
        }
        let card = build_virtual_card(&[ComputeDevice {
            id: "amd:0".into(),
            kind: "discrete".into(),
            name: "AMD Radeon RX 7900 XTX".into(),
            vram_gb: Some(24),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(&image_catalog(16.0), &card, 32, 2));
        assert!(!can_host_model(&image_catalog(48.0), &card, 32, 2));
    }

    #[test]
    fn cpu_does_not_host_image_sku() {
        let card = build_virtual_card(&[ComputeDevice {
            id: "cpu:0".into(),
            kind: "cpu".into(),
            name: "CPU".into(),
            vram_gb: None,
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(!can_host_model(&image_catalog(8.0), &card, 64, 2));
    }

    fn dual_3090s() -> [ComputeDevice; 3] {
        [
            ComputeDevice {
                id: "nvidia:0".into(),
                kind: "discrete".into(),
                name: "NVIDIA GeForce RTX 3090".into(),
                vram_gb: Some(24),
                vram_used_gb: None,
                util_pct: None,
                enabled: true,
            },
            ComputeDevice {
                id: "nvidia:1".into(),
                kind: "discrete".into(),
                name: "NVIDIA GeForce RTX 3090".into(),
                vram_gb: Some(24),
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
                enabled: false,
            },
        ]
    }

    #[test]
    fn dual_24gb_hosts_image_at_catalog_floor_not_gguf_inflate() {
        let devices = dual_3090s();
        // Catalog 24 GB floor: one 3090 is enough. GGUF-style 45.3 (weight+KV)
        // must not be treated as a single-GPU picture requirement via TP pooling.
        assert!(can_host_on_machine(&image_catalog(24.0), &devices, 63, 2));
        assert!(!can_host_on_machine(&image_catalog(45.3), &devices, 63, 2));
    }

    #[test]
    fn intel_arc_hosts_image_sku() {
        if !vulkan_runtime_supported() {
            return;
        }
        let card = build_virtual_card(&[ComputeDevice {
            id: "pci-intel:0".into(),
            kind: "discrete".into(),
            name: "Intel Arc B580".into(),
            vram_gb: Some(12),
            vram_used_gb: None,
            util_pct: None,
            enabled: true,
        }])
        .unwrap();
        assert!(can_host_model(&image_catalog(8.0), &card, 32, 2));
        assert!(!can_host_model(&image_catalog(24.0), &card, 32, 2));
    }
}
