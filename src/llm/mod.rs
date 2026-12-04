mod embedded;
mod ggml_devices;
mod model_cache;
mod progress;
mod prompt;
mod split;
mod vision;

pub use embedded::{
    apply_metal_gpu_decode_unreliable_hint, generate_with_callback_cancellable, init_backend,
    GenerateConfig,
};
pub use model_cache::{evict_all, evict_all_for_path, list_gpu_resident_runtime_models, preload_model};
pub use progress::report as report_work_progress;
pub use progress::with_sink as with_work_progress;
pub use split::{split_lower, split_upper, SplitLowerConfig, SplitLowerOutput, SplitUpperConfig};
