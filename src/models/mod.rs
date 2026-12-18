mod capacity;
mod download;
mod gguf_arch;
mod gguf_check;
mod health;
mod storage;
mod sync;
mod verify;
mod vram_plan;

pub use capacity::{
    can_host_model, can_host_model_at, can_serve_vision_on_card, cpu_slot_may_serve,
    gpu_full_host_need_gb_at, hosting_min_vram_gb, image_job_min_vram_gb, kv_offload_ram_gb,
    llama_context_plan_for_n_ctx, occupancy_min_vram_gb, placement_sys_ram_need_gb,
    placement_sys_ram_need_gb_for_rpc_peers, vram_can_gpu_full_at, warm_kv_offload_ram_need_gb,
    DEFAULT_CPU_RAM_HEADROOM_GB,
};
pub use download::is_no_space_error;
pub use gguf_arch::gguf_shape;
pub use gguf_check::gguf_payload_in_bounds;
pub use health::{
    clear_preload_backoff, clear_weight_health, handle_weight_load_failure, is_purging_cache_key,
    should_skip_preload, spawn_delete_staged_dirs, stage_purge_model_weights,
    sweep_staged_purge_dirs,
};
pub use storage::{
    list_cached_runtime_models, list_model_disk_status, model_weights_ready, models_cache_disk_gb,
    models_dir, purge_failed_download, purge_incomplete_model_weights, resolve_mmproj,
    resolve_model_gguf, target_gguf_path, weight_filenames, ModelDiskStatus,
};
pub use sync::spawn_catalog_sync;
pub use vram_plan::{full_host_need_from_weight, full_host_need_gb};
