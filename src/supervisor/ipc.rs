use crate::compute_pool::VirtualCard;
use crate::protocol::{ChatMessage, InvokeTimings};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkerBootConfig {
    pub slot_id: String,
    pub card: VirtualCard,
    pub cuda_visible: Vec<u32>,
    /// Supervisor saw Metal GPU decode collapse/fail on this slot; skip GPU tiers.
    #[serde(default)]
    pub metal_gpu_decode_unreliable: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerRequest {
    Ping {
        id: String,
    },
    Warm {
        id: String,
        runtime_model: String,
    },
    Invoke {
        id: String,
        job_id: String,
        model_id: String,
        runtime_model: String,
        messages: Vec<ChatMessage>,
        max_tokens: u32,
        stream: bool,
        #[serde(default)]
        n_ctx: u32,
        #[serde(default)]
        offload_kqv: Option<bool>,
        #[serde(default)]
        chat_template: String,
        /// Catalog shortCompletionCutoff: auto|never|always.
        #[serde(default)]
        short_completion_cutoff: String,
        /// The model's controls, from the catalog.
        #[serde(default)]
        controls: Vec<crate::protocol::ControlSpec>,
        /// The request's choice for each control.
        #[serde(default)]
        selection: crate::protocol::ControlSelection,
        /// Coordinator shard serve: remote GGML-RPC endpoints to attach before load.
        #[serde(default)]
        lattice_rpc_peers: Vec<String>,
    },
    Evict {
        id: String,
    },
    /// Abort an in-flight invoke without killing the worker process.
    Cancel {
        id: String,
    },
    Health {
        id: String,
    },
    Shutdown {
        id: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerResponse {
    Pong {
        id: String,
        /// This slot's backend cannot run on the installed driver.
        #[serde(default)]
        incompatible: bool,
        /// Localhost GGML-RPC port for fabric termination (0 = none).
        #[serde(default)]
        rpc_port: u16,
    },
    Ok {
        id: String,
    },
    Delta {
        id: String,
        text: String,
    },
    Result {
        id: String,
        content: String,
        prompt_tokens: u32,
        completion_tokens: u32,
        timings: InvokeTimings,
        loaded_models: Vec<String>,
    },
    Health {
        id: String,
        ready: bool,
        loaded_models: Vec<String>,
        busy: bool,
    },
    Error {
        id: String,
        error: String,
    },
    /// Keepalive from a still-working invoke (load / decode). Not a token.
    Progress {
        id: String,
        phase: String,
        #[serde(default)]
        pct: Option<f32>,
    },
}
