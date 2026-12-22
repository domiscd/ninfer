//! Protocol-neutral `InferenceBackend` trait & types powering both real `ninfer_engine.dll`
//! execution (`CapiBackend`) and instant millisecond GPU-free `MockBackend` tests.

use crate::error::BackendError;
use crate::loader::CapiVtable;
use crate::raw;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Shared lock-free cancellation handle. Signals both Rust async tasks and an optional
/// C++ `NinferCancelToken` atomically.
#[derive(Clone)]
pub struct CancelHandle {
    flag: Arc<AtomicBool>,
    capi_token: Option<Arc<CapiCancelToken>>,
}

struct CapiCancelToken {
    vtable: &'static CapiVtable,
    ptr: *mut raw::NinferCancelToken,
}

unsafe impl Send for CapiCancelToken {}
unsafe impl Sync for CapiCancelToken {}

impl Drop for CapiCancelToken {
    fn drop(&mut self) {
        unsafe { (self.vtable.cancel_token_destroy)(self.ptr) };
    }
}

impl Default for CancelHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelHandle {
    pub fn new() -> Self {
        Self { flag: Arc::new(AtomicBool::new(false)), capi_token: None }
    }

    pub fn with_capi(vtable: &'static CapiVtable) -> Result<Self, BackendError> {
        let ptr = unsafe { (vtable.cancel_token_create)() };
        if ptr.is_null() {
            return Err(BackendError::OutOfMemory("failed to allocate NinferCancelToken".into()));
        }
        Ok(Self {
            flag: Arc::new(AtomicBool::new(false)),
            capi_token: Some(Arc::new(CapiCancelToken { vtable, ptr })),
        })
    }

    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
        if let Some(tok) = &self.capi_token {
            unsafe { (tok.vtable.cancel_token_cancel)(tok.ptr) };
        }
    }

    pub fn is_cancelled(&self) -> bool {
        if self.flag.load(Ordering::Acquire) {
            return true;
        }
        if let Some(tok) = &self.capi_token {
            return unsafe { (tok.vtable.cancel_token_is_cancelled)(tok.ptr) != 0 };
        }
        false
    }

    pub(crate) fn raw_ptr(&self) -> *const raw::NinferCancelToken {
        self.capi_token.as_ref().map_or(std::ptr::null(), |t| t.ptr as *const _)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FinishReason {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolCallStatus {
    InProgress,
    Complete,
    Incomplete,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    pub token: i32,
    pub logprob: f32,
    pub raw_logprob: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprobs {
    pub forced: bool,
    pub sampled: TokenLogprob,
    pub top: Vec<TokenLogprob>,
    pub candidates: Vec<TokenLogprob>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedToolCall {
    pub name: String,
    pub arguments_json: String,
    pub status: ToolCallStatus,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PromptSummary {
    pub prompt_tokens: u32,
    pub starts_in_reasoning: bool,
    pub thinking_enabled: bool,
    pub has_media: bool,
    pub reasoning_frontier: Option<u32>,
    pub continuation_frontier: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamMessage {
    Start { prompt: PromptSummary, reused_prompt_tokens: u32 },
    Progress { total_prompt_tokens: u32, reused_prompt_tokens: u32, processed_prompt_tokens: u32, elapsed_ns: u64 },
    Timing { generated_tokens: u32, prompt_elapsed_ns: u64, generation_elapsed_ns: u64 },
    ContentDelta(String),
    ReasoningDelta(String),
    ToolCallStart { index: u32, name: String },
    ToolArgsDelta { index: u32, text: String, parameter_complete: bool },
    ToolCallEnd { index: u32, status: ToolCallStatus },
    RawTokenIds(Vec<i32>),
}

#[derive(Debug, Clone, Default)]
pub struct RequestOptions {
    pub requested_output_tokens: u32,
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub thinking_budget: Option<u32>,
    pub allow_prefix_reuse: bool,
    pub allow_prefix_publication: bool,
    pub logprobs: bool,
    pub top_logprobs: u32,
    pub logprob_candidates: Vec<i32>,
    pub logprob_prompt_positions: Vec<u32>,
    pub output_raw: bool,
    pub streaming: bool,
    pub route_tag: u64,
}

#[derive(Debug, Clone)]
pub struct GenerationOutcome {
    pub prompt: PromptSummary,
    pub content: String,
    pub reasoning: String,
    pub generated_token_ids: Vec<i32>,
    pub tool_calls: Vec<GeneratedToolCall>,
    pub token_logprobs: Vec<TokenLogprobs>,
    pub prompt_logprobs: Vec<TokenLogprobs>,
    pub reasoning_tokens: u32,
    pub finish_reason: FinishReason,
    pub matched_stop_string: Option<String>,
    pub stats_json: serde_json::Value,
}

#[derive(Debug, Clone)]
pub enum PromptSpec {
    Tokens {
        tokens: Vec<i32>,
        allow_prefix_identity: bool,
        starts_in_reasoning: bool,
        thinking_enabled: bool,
        tool_jsons: Vec<String>,
        has_tool_history: bool,
        continuation_content: Option<String>,
    },
    ChatJson(serde_json::Value),
}

#[derive(Debug, Clone)]
pub struct PreparedPrompt {
    pub id: u64,
    pub summary: PromptSummary,
    pub tokens: Vec<i32>,
}

#[derive(Debug, Clone, Default)]
pub struct CausalScoreOptions {
    pub first_target: u32,
    pub reference_count: u32,
    pub reference_tokens: Vec<i32>,
    pub capture_hidden_rows: bool,
}

#[derive(Debug, Clone)]
pub struct CausalScores {
    pub target_logprobs: Vec<f32>,
    pub reference_logprobs: Vec<f32>,
    pub argmax_tokens: Vec<i32>,
    pub argmax_logprobs: Vec<f32>,
    pub hidden_size: u32,
    pub hidden_rows_bf16: Vec<u16>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateScoreMode {
    /// Indexed gather-GEMV fast path over ONLY candidate rows (System One Choice/Score/Noul, /v1/rerank).
    RelativeOnly,
    /// Full vocabulary logsumexp Z (for /v1/score outside_mass, raw_logprob, top_k, System One Box).
    FullVocab,
}

#[derive(Debug, Clone)]
pub struct CandidateBranchSpec {
    pub suffix_tokens: Vec<i32>,
    pub candidate_token_ids: Vec<i32>,
    pub prompt_positions: Vec<u32>,
    pub top_k: u32,
    pub route_tag: u32,
}

#[derive(Debug, Clone)]
pub struct CandidateScoreRequest {
    pub shared_prefix_tokens: Vec<i32>,
    pub branches: Vec<CandidateBranchSpec>,
    pub mode: CandidateScoreMode,
    pub publish_prefix: bool,
    pub read_only_cache: bool,
    pub max_parallel_branches: u32,
}

#[derive(Debug, Clone)]
pub struct CandidateBranchResult {
    pub prompt_tokens: u32,
    pub reused_prompt_tokens: u32,
    pub vision_tokens: u64,
    pub candidates: Vec<TokenLogprob>,
    pub top: Vec<TokenLogprob>,
    pub prompt_pos_sampled: Vec<TokenLogprob>,
}

#[derive(Debug, Clone)]
pub struct HiddenStatesOutput {
    pub seq_len: u32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub bf16_words: Vec<u16>,
    pub token_ids: Vec<i32>,
    pub token_types: Vec<u8>,
    pub prefill_seconds: f64,
    pub vision_seconds: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuiesceReport {
    pub drain_ns: u64,
    pub work_ns: u64,
    pub requests_held: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadCause {
    Startup,
    Request,
}

#[async_trait]
pub trait InferenceBackend: Send + Sync + 'static {
    fn is_available(&self) -> bool;
    fn vocab_size(&self) -> u32;
    fn hidden_size(&self) -> u32;
    fn num_layers(&self) -> u32;
    fn description_json(&self) -> Result<serde_json::Value, BackendError>;
    fn tokenize_text(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, BackendError>;
    fn token_bytes(&self, token_id: i32) -> Result<Vec<u8>, BackendError>;

    async fn warmup(&self) -> Result<(), BackendError>;
    fn request_stop(&self);

    async fn prepare_prompt(
        &self,
        spec: PromptSpec,
        cancel: CancelHandle,
    ) -> Result<PreparedPrompt, BackendError>;

    async fn generate(
        &self,
        prompt: PreparedPrompt,
        options: RequestOptions,
        stream_tx: Option<mpsc::Sender<StreamMessage>>,
        cancel: CancelHandle,
    ) -> Result<GenerationOutcome, BackendError>;

    async fn score_tokens(
        &self,
        tokens: &[i32],
        opts: CausalScoreOptions,
    ) -> Result<CausalScores, BackendError>;

    async fn score_candidates(
        &self,
        req: CandidateScoreRequest,
        cancel: CancelHandle,
    ) -> Result<Vec<CandidateBranchResult>, BackendError>;

    async fn export_hidden_states(
        &self,
        prompt: PreparedPrompt,
        layers: &[i32],
        route_tag: u64,
        cancel: CancelHandle,
    ) -> Result<HiddenStatesOutput, BackendError>;

    async fn snapshot_json(
        &self,
        include_requests: bool,
        non_blocking: bool,
    ) -> Result<Option<serde_json::Value>, BackendError>;

    async fn quiesce(&self, hold_ms: u64) -> Result<QuiesceReport, BackendError>;
}

#[async_trait]
pub trait BackendFactory: Send + Sync + 'static {
    type Backend: InferenceBackend;

    async fn load(&self, cause: LoadCause) -> Result<Arc<Self::Backend>, BackendError>;
    async fn post_unload_reclaim(&self) -> Result<(), BackendError>;
    async fn device_memory_json(&self) -> Result<serde_json::Value, BackendError>;
}
