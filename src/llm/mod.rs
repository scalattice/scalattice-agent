mod embedded;
mod ggml_devices;
mod model_cache;
mod progress;
mod prompt;
mod rpc_cache_prime;
mod rpc_fabric;
mod shard_fabric;
mod split;
mod vision;

pub use rpc_cache_prime::{prune_rpc_cache_for_runtime, spawn_prime_runtime_model};
pub use rpc_fabric::{
    advertised_endpoint, attach_peers, ensure_listener, rpc_device_endpoints, rpc_device_indices,
    set_shard_coordinator, supports_rpc,
};
pub use shard_fabric::{
    any_slot_rpc_port, drain_outbox as drain_fabric_outbox, requeue_outbox as requeue_fabric_outbox, fabric_ready,
    fabric_transfer_busy, close_coordinator_peers, handle_router_message as handle_fabric_message,
    open_coordinator_peers, register_slot_rpc_port, peer_session_active, rpc_insecure_allowed,
    FabricPeer,
};

pub use embedded::{
    apply_metal_gpu_decode_unreliable_hint, generate_with_callback_cancellable, init_backend,
    GenerateConfig,
};
pub use model_cache::{evict_all, evict_all_for_path, list_gpu_resident_runtime_models, preload_model};
pub use progress::report as report_work_progress;
pub use progress::with_sink as with_work_progress;
pub use split::{split_lower, split_upper, SplitLowerConfig, SplitLowerOutput, SplitUpperConfig};
