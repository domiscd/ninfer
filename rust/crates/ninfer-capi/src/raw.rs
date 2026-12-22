//! Raw C11 ABI definitions matching `include/ninfer/capi.h` byte-for-byte.
//!
//! All structs use `#[repr(C)]` with explicit fixed-width POD fields and padding verified
//! against MSVC x64 C11 in `tests/capi_contract.rs`.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_void};

pub const NINFER_CAPI_ABI_MAJOR: u32 = 1;
pub const NINFER_CAPI_ABI_MINOR: u32 = 0;
pub const NINFER_CAPI_ABI_PATCH: u32 = 0;
pub const NINFER_CAPI_ABI_VERSION: u32 =
    (NINFER_CAPI_ABI_MAJOR << 16) | (NINFER_CAPI_ABI_MINOR << 8) | NINFER_CAPI_ABI_PATCH;

pub const NINFER_OPT_UNSET: u8 = 0xFF;
pub const NINFER_OPT_FALSE: u8 = 0;
pub const NINFER_OPT_TRUE: u8 = 1;

pub const NINFER_HIDDEN_TAP_FINAL_NORM: i32 = -1;
pub const NINFER_HIDDEN_TAP_EMBEDDING: i32 = -2;
pub const NINFER_MAX_HIDDEN_TAP_LAYERS: usize = 8;
pub const NINFER_MAX_TOP_LOGPROBS: u32 = 20;
pub const NINFER_MAX_LOGPROB_CANDS: usize = 1024;
pub const NINFER_MAX_PROMPT_READOUTS: usize = 256;
pub const NINFER_MAX_CAUSAL_REF_TOKENS: u32 = 32;

pub type NinferTokenId = i32;

/* Opaque handle marker types */
#[repr(C)]
pub struct NinferEngine {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NinferPrompt {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NinferRequest {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NinferCancelToken {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NinferGenerationResult {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NinferCausalScores {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NinferCandidateScores {
    _private: [u8; 0],
}

/* Status codes */
pub const NINFER_OK: i32 = 0;
pub const NINFER_ERR_INVALID_ARGUMENT: i32 = 1;
pub const NINFER_ERR_ABI_MISMATCH: i32 = 2;
pub const NINFER_ERR_REQUEST: i32 = 3;
pub const NINFER_ERR_OUT_OF_MEMORY: i32 = 4;
pub const NINFER_ERR_DESKTOP_RESERVE: i32 = 5;
pub const NINFER_ERR_CUDA: i32 = 6;
pub const NINFER_ERR_IO: i32 = 7;
pub const NINFER_ERR_BUFFER_TOO_SMALL: i32 = 8;
pub const NINFER_ERR_UNAVAILABLE: i32 = 9;
pub const NINFER_ERR_CANCELLED: i32 = 10;
pub const NINFER_ERR_INTERNAL: i32 = 11;
pub const NINFER_ERR_UNSUPPORTED: i32 = 12;

/* RequestErrorKind constants */
pub const NINFER_REQ_ERR_NONE: u32 = 0;
pub const NINFER_REQ_ERR_CONFLICTING_PROMPT_OPTIONS: u32 = 1;
pub const NINFER_REQ_ERR_UNSUPPORTED_PROMPT_CONTINUATION: u32 = 2;
pub const NINFER_REQ_ERR_UNSUPPORTED_OUTPUT_COMBINATION: u32 = 3;
pub const NINFER_REQ_ERR_INVALID_TOOL_CONSTRAINT: u32 = 4;
pub const NINFER_REQ_ERR_INVALID_TOOL_OUTPUT: u32 = 5;
pub const NINFER_REQ_ERR_INVALID_GRAMMAR: u32 = 6;
pub const NINFER_REQ_ERR_INVALID_CHOICE: u32 = 7;
pub const NINFER_REQ_ERR_INVALID_REGEX: u32 = 8;
pub const NINFER_REQ_ERR_INVALID_JSON_SCHEMA: u32 = 9;
pub const NINFER_REQ_ERR_UNSUPPORTED_JSON_SCHEMA: u32 = 10;
pub const NINFER_REQ_ERR_UNSATISFIABLE_JSON_SCHEMA: u32 = 11;
pub const NINFER_REQ_ERR_CONSTRAINT_DEAD_END: u32 = 12;
pub const NINFER_REQ_ERR_CONTEXT_LENGTH_EXCEEDED: u32 = 13;
pub const NINFER_REQ_ERR_THINKING_BUDGET_CAPACITY_INSUFF: u32 = 14;
pub const NINFER_REQ_ERR_MEDIA_BUDGET_EXCEEDED: u32 = 15;
pub const NINFER_REQ_ERR_INVALID_MEDIA: u32 = 16;
pub const NINFER_REQ_ERR_OVERLOADED: u32 = 17;
pub const NINFER_REQ_ERR_QUEUE_TIMEOUT: u32 = 18;
pub const NINFER_REQ_ERR_CANCELLED: u32 = 19;
pub const NINFER_REQ_ERR_UNAVAILABLE: u32 = 20;

/* Score candidate flags */
pub const NINFER_SCORE_CAND_READ_ONLY_CACHE: u32 = 1 << 0;
pub const NINFER_SCORE_CAND_PUBLISH_PREFIX: u32 = 1 << 1;
pub const NINFER_SCORE_CAND_RELATIVE_ONLY: u32 = 1 << 2;

/* Snapshot flags */
pub const NINFER_SNAPSHOT_INCLUDE_REQUESTS: u32 = 1 << 0;
pub const NINFER_SNAPSHOT_NON_BLOCKING: u32 = 1 << 1;

/* Sampling presence mask */
pub const NINFER_SAMP_HAS_TEMPERATURE: u32 = 1 << 0;
pub const NINFER_SAMP_HAS_TOP_K: u32 = 1 << 1;
pub const NINFER_SAMP_HAS_TOP_P: u32 = 1 << 2;
pub const NINFER_SAMP_HAS_MIN_P: u32 = 1 << 3;
pub const NINFER_SAMP_HAS_PRESENCE_PENALTY: u32 = 1 << 4;
pub const NINFER_SAMP_HAS_FREQUENCY_PENALTY: u32 = 1 << 5;
pub const NINFER_SAMP_HAS_REPETITION_PENALTY: u32 = 1 << 6;
pub const NINFER_SAMP_HAS_SEED: u32 = 1 << 7;

/* Stream event kinds */
pub const NINFER_EVENT_CONTENT_DELTA: u8 = 0;
pub const NINFER_EVENT_REASONING_DELTA: u8 = 1;
pub const NINFER_EVENT_TOOL_CALL_START: u8 = 2;
pub const NINFER_EVENT_TOOL_ARGS_DELTA: u8 = 3;
pub const NINFER_EVENT_TOOL_CALL_END: u8 = 4;
pub const NINFER_EVENT_TOKEN_IDS: u8 = 5;

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferBytesView {
    pub ptr: *const u8,
    pub len: usize,
}
impl Default for NinferBytesView {
    fn default() -> Self {
        Self { ptr: std::ptr::null(), len: 0 }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferStrView {
    pub ptr: *const c_char,
    pub len: usize,
}
impl Default for NinferStrView {
    fn default() -> Self {
        Self { ptr: std::ptr::null(), len: 0 }
    }
}
impl NinferStrView {
    pub fn from_str(s: &str) -> Self {
        Self { ptr: if s.is_empty() { std::ptr::null() } else { s.as_ptr() as *const c_char }, len: s.len() }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferOwnedBuffer {
    pub ptr: *mut u8,
    pub len: usize,
}
impl Default for NinferOwnedBuffer {
    fn default() -> Self {
        Self { ptr: std::ptr::null_mut(), len: 0 }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferError {
    pub status: i32,
    pub request_kind: u32,
    pub source: u32,
    pub http_status: u32,
    pub message: *mut c_char,
    pub pointer: *mut c_char,
}
impl Default for NinferError {
    fn default() -> Self {
        Self {
            status: NINFER_OK,
            request_kind: NINFER_REQ_ERR_NONE,
            source: 0,
            http_status: 0,
            message: std::ptr::null_mut(),
            pointer: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferStartupEvent {
    pub phase: u8,
    pub status: u8,
    pub progress_unit: u8,
    pub has_origin: u8,
    pub origin_rank: u32,
    pub origin_node: u32,
    pub attempt: u32,
    pub current: u64,
    pub total: u64,
    pub elapsed_ns: u64,
    pub invocation: u64,
}

pub type NinferStartupFn = Option<unsafe extern "C" fn(*const NinferStartupEvent, *mut c_void)>;
pub type NinferFatalErrorFn = Option<unsafe extern "C" fn(*const c_char, usize, *mut c_void)>;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferExpertRouteGeometry {
    pub text_layers: u16,
    pub mtp_layer: u16,
    pub experts: u16,
    pub top_k: u16,
    pub has_mtp_layer: u8,
    pub _pad: [u8; 7],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferExpertRouteColumn {
    pub request_tag: u64,
    pub position: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferExpertRouteRecord {
    pub kind: u8,
    pub _pad: u8,
    pub first_layer: u16,
    pub layer_count: u16,
    pub top_k: u16,
    pub columns: *const NinferExpertRouteColumn,
    pub column_count: usize,
    pub experts: *const u16,
    pub expert_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferExpertRouteCallbacks {
    pub on_started: Option<unsafe extern "C" fn(*const NinferExpertRouteGeometry, *mut c_void)>,
    pub on_record: Option<unsafe extern "C" fn(*const NinferExpertRouteRecord, *mut c_void)>,
    pub user_data: *mut c_void,
}
impl Default for NinferExpertRouteCallbacks {
    fn default() -> Self {
        Self { on_started: None, on_record: None, user_data: std::ptr::null_mut() }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferSpeculativeOptions {
    pub backend: u8,
    pub proposal_head: u8,
    pub length_policy: u8,
    pub _pad: u8,
    pub draft_tokens: u32,
    pub lookup_min_match: u32,
    pub _pad2: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferEngineOptions {
    pub struct_size: u32,
    pub purpose: u8,
    pub kv_cache: u8,
    pub swa_kv_cache: u8,
    pub linear_state_dtype: u8,
    pub device: i32,
    pub max_context: u32,
    pub max_concurrency: u32,
    pub max_pending_requests: u32,
    pub pending_timeout_ms: u32,
    pub prefill_chunk: u32,
    pub checkpoint_interval: u32,
    pub moe_cpu_workers: u32,
    pub media_preprocess_threads: u32,
    pub yarn_factor: f32,
    pub context_capacity_mode: u8,
    pub clamp_concurrency_to_pool: u8,
    pub enable_vision: u8,
    pub use_cuda_graph: u8,
    pub context_cache_enabled: u8,
    pub has_host_context_capacity: u8,
    pub gpu_timing: u8,
    pub enable_expert_route_observer: u8,
    pub ple_placement: u8,
    pub _pad_opts: [u8; 7],
    pub context_capacity_bytes: u64,
    pub host_context_capacity_bytes: u64,
    pub memory_headroom_bytes: u64,
    pub desktop_reserve_bytes: u64,
    pub grammar_cache_bytes: u64,
    pub media_cache_bytes: u64,
    pub media_live_bytes: u64,
    pub vision_memory_budget_bytes: u64,
    pub artifact_path: NinferStrView,
    pub chat_template_path: NinferStrView,
    pub context_cost_preset_path: NinferStrView,
    pub deployment_json: NinferStrView,
    pub moe_expert_priority_json: NinferStrView,
    pub speculative: NinferSpeculativeOptions,
    pub on_startup: NinferStartupFn,
    pub startup_user_data: *mut c_void,
    pub on_fatal_error: NinferFatalErrorFn,
    pub fatal_user_data: *mut c_void,
    pub expert_route: NinferExpertRouteCallbacks,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferQuiesceReport {
    pub drain_ns: u64,
    pub work_ns: u64,
    pub requests_held: u64,
}

pub type NinferQuiesceWorkFn = Option<unsafe extern "C" fn(*mut c_void, *mut NinferError) -> i32>;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferSamplingPreset {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferModelSamplingDefaults {
    pub thinking: NinferSamplingPreset,
    pub non_thinking: NinferSamplingPreset,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferPromptCapabilities {
    pub supported_efforts_mask: u32,
    pub default_effort: u8,
    pub _pad: [u8; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferMediaPart {
    pub kind: u8,
    pub image_resize_policy: u8,
    pub _pad: [u8; 6],
    pub bytes: NinferBytesView,
    pub media_type: NinferStrView,
    pub source_name: NinferStrView,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferMessagePart {
    pub kind: u8,
    pub _pad: [u8; 7],
    pub text: NinferStrView,
    pub media: NinferMediaPart,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferToolCallInput {
    pub id: NinferStrView,
    pub name: NinferStrView,
    pub arguments_json: NinferStrView,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferChatMessage {
    pub role: u8,
    pub tool_result_is_error: u8,
    pub _pad: [u8; 6],
    pub parts: *const NinferMessagePart,
    pub part_count: usize,
    pub reasoning_content: NinferStrView,
    pub tool_calls: *const NinferToolCallInput,
    pub tool_call_count: usize,
    pub tool_call_id: NinferStrView,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferPromptCacheMarker {
    pub after_message_count: u32,
    pub kind: u8,
    pub evidence: u8,
    pub location: u8,
    pub _pad: u8,
    pub leading_instruction_bytes: u32,
    pub after_tool_count: u32,
    pub after_message_part_count: u32,
    pub after_tool_call_count: u32,
    pub reasoning_bytes: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferContextCacheHints {
    pub session_key: NinferStrView,
    pub markers: *const NinferPromptCacheMarker,
    pub marker_count: usize,
    pub allow_engine_automatic_shared_prefixes: u8,
    pub update_session_index: u8,
    pub _pad: [u8; 6],
}
impl Default for NinferContextCacheHints {
    fn default() -> Self {
        Self {
            session_key: NinferStrView::default(),
            markers: std::ptr::null(),
            marker_count: 0,
            allow_engine_automatic_shared_prefixes: 1,
            update_session_index: 1,
            _pad: [0; 6],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferPromptOptions {
    pub struct_size: u32,
    pub continuation: u8,
    pub enable_thinking: u8,
    pub reasoning_effort: u8,
    pub preserve_thinking: u8,
    pub default_enable_thinking: u8,
    pub default_preserve_thinking: u8,
    pub add_vision_id: u8,
    pub _pad: u8,
    pub chat_template_kwargs_json: NinferStrView,
    pub tool_jsons: *const NinferStrView,
    pub tool_json_count: usize,
}
impl Default for NinferPromptOptions {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            continuation: 0,
            enable_thinking: NINFER_OPT_UNSET,
            reasoning_effort: 0xFF,
            preserve_thinking: NINFER_OPT_UNSET,
            default_enable_thinking: NINFER_OPT_UNSET,
            default_preserve_thinking: NINFER_OPT_UNSET,
            add_vision_id: 0,
            _pad: 0,
            chat_template_kwargs_json: NinferStrView::default(),
            tool_jsons: std::ptr::null(),
            tool_json_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferPromptInput {
    pub struct_size: u32,
    pub _pad: u32,
    pub messages: *const NinferChatMessage,
    pub message_count: usize,
    pub options: NinferPromptOptions,
    pub context_cache: NinferContextCacheHints,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferTokenCacheBoundary {
    pub token_offset: u32,
    pub kind: u8,
    pub evidence: u8,
    pub _pad: [u8; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferTokenPromptMeta {
    pub struct_size: u32,
    pub allow_prefix_identity: u8,
    pub starts_in_reasoning: u8,
    pub thinking_enabled: u8,
    pub enable_thinking: u8,
    pub has_tool_history: u8,
    pub has_reasoning_frontier: u8,
    pub has_continuation_frontier: u8,
    pub allow_engine_automatic_shared_prefixes: u8,
    pub update_session_index: u8,
    pub _pad: [u8; 3],
    pub reasoning_frontier: u32,
    pub continuation_frontier: u32,
    pub session_key: NinferStrView,
    pub continuation_content: NinferStrView,
    pub tool_jsons: *const NinferStrView,
    pub tool_json_count: usize,
    pub boundaries: *const NinferTokenCacheBoundary,
    pub boundary_count: usize,
}
impl Default for NinferTokenPromptMeta {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            allow_prefix_identity: 1,
            starts_in_reasoning: 0,
            thinking_enabled: 0,
            enable_thinking: NINFER_OPT_UNSET,
            has_tool_history: 0,
            has_reasoning_frontier: 0,
            has_continuation_frontier: 0,
            allow_engine_automatic_shared_prefixes: 1,
            update_session_index: 1,
            _pad: [0; 3],
            reasoning_frontier: 0,
            continuation_frontier: 0,
            session_key: NinferStrView::default(),
            continuation_content: NinferStrView::default(),
            tool_jsons: std::ptr::null(),
            tool_json_count: 0,
            boundaries: std::ptr::null(),
            boundary_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferPromptSegment {
    pub kind: u8,
    pub cache_kind: u8,
    pub cache_evidence: u8,
    pub _pad: [u8; 5],
    pub tokens: *const NinferTokenId,
    pub token_count: usize,
    pub media: NinferMediaPart,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferPromptSummary {
    pub prompt_tokens: u32,
    pub starts_in_reasoning: u8,
    pub thinking_enabled: u8,
    pub has_media: u8,
    pub has_reasoning_frontier: u8,
    pub has_continuation_frontier: u8,
    pub _pad: [u8; 3],
    pub reasoning_frontier: u32,
    pub continuation_frontier: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferPromptPrepStats {
    pub seconds: f64,
    pub media_preprocess_seconds: f64,
    pub media_preprocess_work_seconds: f64,
    pub tokenize_seconds: f64,
    pub media_items: u64,
    pub media_bytes: u64,
    pub raw_patches: u64,
    pub vision_tokens: u64,
    pub patch_bytes: u64,
    pub media_cache_hits: u64,
    pub media_cache_misses: u64,
    pub media_singleflight_waits: u64,
    pub built_patch_bytes: u64,
    pub reused_patch_bytes: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferSamplingOverrides {
    pub present_mask: u32,
    pub top_k: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferResolvedSampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub _pad: u32,
    pub seed: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferStopString {
    pub text: NinferStrView,
    pub channel: u8,
    pub include_in_output: u8,
    pub _pad: [u8; 6],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferOutputConstraint {
    pub kind: u8,
    pub _pad: [u8; 7],
    pub source: NinferStrView,
    pub choices: *const NinferStrView,
    pub choice_count: usize,
}
impl Default for NinferOutputConstraint {
    fn default() -> Self {
        Self {
            kind: 0,
            _pad: [0; 7],
            source: NinferStrView::default(),
            choices: std::ptr::null(),
            choice_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferToolChoice {
    pub mode: u8,
    pub parallel: u8,
    pub constraints: u8,
    pub has_allowed_names: u8,
    pub _pad: [u8; 4],
    pub allowed_names: *const NinferStrView,
    pub allowed_name_count: usize,
}
impl Default for NinferToolChoice {
    fn default() -> Self {
        Self {
            mode: 0,
            parallel: 1,
            constraints: 1,
            has_allowed_names: 0,
            _pad: [0; 4],
            allowed_names: std::ptr::null(),
            allowed_name_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferRequestOptions {
    pub struct_size: u32,
    pub requested_output_tokens: u32,
    pub thinking_budget: u32,
    pub tool_name_max_length: u32,
    pub top_logprobs: u32,
    pub has_thinking_budget: u8,
    pub allow_prefix_reuse: u8,
    pub allow_prefix_publication: u8,
    pub logprobs_enabled: u8,
    pub capture_reasoning_features: u8,
    pub capture_prompt_hidden_states: u8,
    pub output_raw: u8,
    pub preserve_special_tokens: u8,
    pub include_model_default_stops: u8,
    pub publish_stop_token: u8,
    pub consumer_mode: u8,
    pub obs_constraint_timings: u8,
    pub obs_live_timings: u8,
    pub obs_prompt_progress: u8,
    pub _pad: [u8; 2],
    pub obs_route_tag: u64,
    pub pending_timeout_ms: u64,
    pub sampling: NinferSamplingOverrides,
    pub constraint: NinferOutputConstraint,
    pub tool_choice: NinferToolChoice,
    pub logprob_candidates: *const NinferTokenId,
    pub logprob_candidate_count: usize,
    pub logprob_prompt_positions: *const u32,
    pub logprob_prompt_position_count: usize,
    pub hidden_states_layers: *const i32,
    pub hidden_states_layer_count: usize,
    pub stop_token_ids: *const NinferTokenId,
    pub stop_token_id_count: usize,
    pub stop_strings: *const NinferStopString,
    pub stop_string_count: usize,
}
impl Default for NinferRequestOptions {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            requested_output_tokens: 0,
            thinking_budget: 0,
            tool_name_max_length: 128,
            top_logprobs: 0,
            has_thinking_budget: 0,
            allow_prefix_reuse: 1,
            allow_prefix_publication: 1,
            logprobs_enabled: 0,
            capture_reasoning_features: 0,
            capture_prompt_hidden_states: 0,
            output_raw: 0,
            preserve_special_tokens: 0,
            include_model_default_stops: 1,
            publish_stop_token: 0,
            consumer_mode: 0,
            obs_constraint_timings: 0,
            obs_live_timings: 0,
            obs_prompt_progress: 0,
            _pad: [0; 2],
            obs_route_tag: 0,
            pending_timeout_ms: 0,
            sampling: NinferSamplingOverrides::default(),
            constraint: NinferOutputConstraint::default(),
            tool_choice: NinferToolChoice::default(),
            logprob_candidates: std::ptr::null(),
            logprob_candidate_count: 0,
            logprob_prompt_positions: std::ptr::null(),
            logprob_prompt_position_count: 0,
            hidden_states_layers: std::ptr::null(),
            hidden_states_layer_count: 0,
            stop_token_ids: std::ptr::null(),
            stop_token_id_count: 0,
            stop_strings: std::ptr::null(),
            stop_string_count: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferGenerationStart {
    pub prompt: NinferPromptSummary,
    pub reused_prompt_tokens: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferPromptProgress {
    pub total_prompt_tokens: u32,
    pub reused_prompt_tokens: u32,
    pub processed_prompt_tokens: u32,
    pub _pad: u32,
    pub elapsed_ns: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferTimingObs {
    pub generated_tokens: u32,
    pub _pad: u32,
    pub prompt_elapsed_ns: u64,
    pub generation_elapsed_ns: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferStreamEvent {
    pub kind: u8,
    pub tool_status: u8,
    pub parameter_complete: u8,
    pub _pad: u8,
    pub tool_index: u32,
    pub text: NinferStrView,
    pub token_ids: *const NinferTokenId,
    pub token_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferFirstTokenObs {
    pub prepare_seconds: f64,
    pub elapsed_since_submit_seconds: f64,
    pub queue_wait_seconds: f64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferSchedulingObs {
    pub transition: u8,
    pub route: u8,
    pub phase: u8,
    pub _pad: [u8; 5],
    pub engine_request_id: u64,
    pub steady_ns: u64,
    pub elapsed_ns: u64,
    pub preemption_index: u64,
    pub global_prefill_tokens: u64,
    pub global_decode_tokens: u64,
    pub global_replayed_tokens: u64,
    pub request_prefill_tokens: u64,
    pub request_decode_tokens: u64,
    pub request_replayed_tokens: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferObservationCallbacks {
    pub on_first_token: Option<unsafe extern "C" fn(*const NinferFirstTokenObs, *mut c_void)>,
    pub on_scheduling: Option<unsafe extern "C" fn(*const NinferSchedulingObs, *mut c_void)>,
    pub user_data: *mut c_void,
}
impl Default for NinferObservationCallbacks {
    fn default() -> Self {
        Self { on_first_token: None, on_scheduling: None, user_data: std::ptr::null_mut() }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferStreamCallbacks {
    pub on_start: Option<unsafe extern "C" fn(*const NinferGenerationStart, *mut c_void) -> i32>,
    pub on_progress: Option<unsafe extern "C" fn(*const NinferPromptProgress, *mut c_void) -> i32>,
    pub on_timing: Option<unsafe extern "C" fn(*const NinferTimingObs, *mut c_void) -> i32>,
    pub on_event: Option<unsafe extern "C" fn(*const NinferStreamEvent, *mut c_void) -> i32>,
    pub user_data: *mut c_void,
}
impl Default for NinferStreamCallbacks {
    fn default() -> Self {
        Self {
            on_start: None,
            on_progress: None,
            on_timing: None,
            on_event: None,
            user_data: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferTokenLogprob {
    pub token: NinferTokenId,
    pub logprob: f32,
    pub raw_logprob: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferTokenLogprobsView {
    pub forced: u8,
    pub _pad: [u8; 3],
    pub sampled: NinferTokenLogprob,
    pub top: *const NinferTokenLogprob,
    pub top_count: usize,
    pub candidates: *const NinferTokenLogprob,
    pub candidate_count: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferGeneratedToolCallView {
    pub name: NinferStrView,
    pub arguments_json: NinferStrView,
    pub status: u8,
    pub _pad: [u8; 7],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferGenerationResultView {
    pub prompt: NinferPromptSummary,
    pub finish_reason: u8,
    pub has_matched_stop_string: u8,
    pub tool_marker_seen: u8,
    pub tool_fallback_reason: u8,
    pub reasoning_tokens: u32,
    pub tool_structured_call_count: u32,
    pub tool_schema_mismatch_args: u32,
    pub content: NinferStrView,
    pub reasoning: NinferStrView,
    pub matched_stop_string: NinferStrView,
    pub generated_token_ids: *const NinferTokenId,
    pub generated_token_count: usize,
    pub tool_calls: *const NinferGeneratedToolCallView,
    pub tool_call_count: usize,
    pub token_logprobs: *const NinferTokenLogprobsView,
    pub token_logprobs_count: usize,
    pub prompt_logprobs: *const NinferTokenLogprobsView,
    pub prompt_logprobs_count: usize,
    pub reasoning_features: *const f32,
    pub reasoning_feature_count: usize,
    pub prompt_hidden_size: u32,
    pub _pad: u32,
    pub prompt_hidden_rows: *const u16,
    pub prompt_hidden_row_words: usize,
    pub prompt_token_types: *const u8,
    pub prompt_token_type_count: usize,
    pub prompt_token_ids: *const NinferTokenId,
    pub prompt_token_id_count: usize,
    pub stats_json: NinferStrView,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferCausalScoreOptions {
    pub struct_size: u32,
    pub first_target: u32,
    pub reference_count: u32,
    pub capture_hidden_rows: u8,
    pub _pad: [u8; 3],
    pub reference_tokens: *const NinferTokenId,
    pub reference_token_len: usize,
    pub caller_hidden_out: *mut u16,
    pub caller_hidden_capacity_words: usize,
}
impl Default for NinferCausalScoreOptions {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            first_target: 1,
            reference_count: 0,
            capture_hidden_rows: 0,
            _pad: [0; 3],
            reference_tokens: std::ptr::null(),
            reference_token_len: 0,
            caller_hidden_out: std::ptr::null_mut(),
            caller_hidden_capacity_words: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferCausalScoresView {
    pub target_logprobs: *const f32,
    pub target_count: usize,
    pub reference_logprobs: *const f32,
    pub reference_logprob_count: usize,
    pub argmax_tokens: *const NinferTokenId,
    pub argmax_logprobs: *const f32,
    pub argmax_count: usize,
    pub hidden_size: u32,
    pub _pad: u32,
    pub hidden_rows: *const u16,
    pub hidden_row_words: usize,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferCandidateBranch {
    pub suffix_tokens: *const NinferTokenId,
    pub suffix_token_count: usize,
    pub suffix_segments: *const NinferPromptSegment,
    pub suffix_segment_count: usize,
    pub candidate_token_ids: *const NinferTokenId,
    pub candidate_count: usize,
    pub prompt_positions: *const u32,
    pub prompt_position_count: usize,
    pub top_k: u32,
    pub route_tag: u32,
    pub constraint: NinferOutputConstraint,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferCandidateScoreRequest {
    pub struct_size: u32,
    pub flags: u32,
    pub shared_prefix_segments: *const NinferPromptSegment,
    pub shared_prefix_segment_count: usize,
    pub shared_prefix_tokens: *const NinferTokenId,
    pub shared_prefix_token_count: usize,
    pub branches: *const NinferCandidateBranch,
    pub branch_count: usize,
    pub max_parallel_branches: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferCandidateBranchResultView {
    pub status: i32,
    pub prompt_tokens: u32,
    pub reused_prompt_tokens: u32,
    pub _pad: u32,
    pub vision_tokens: u64,
    pub candidates: *const NinferTokenLogprob,
    pub candidate_count: usize,
    pub top: *const NinferTokenLogprob,
    pub top_count: usize,
    pub prompt_pos_sampled: *const NinferTokenLogprob,
    pub prompt_pos_count: usize,
    pub error_message: NinferStrView,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NinferHiddenStatesRequest {
    pub struct_size: u32,
    pub layer_count: u32,
    pub layers: [i32; NINFER_MAX_HIDDEN_TAP_LAYERS],
    pub route_tag: u64,
    pub out_bf16_buf: *mut u16,
    pub out_bf16_capacity_words: usize,
    pub out_token_ids: *mut NinferTokenId,
    pub out_token_types: *mut u8,
    pub out_token_capacity: usize,
}
impl Default for NinferHiddenStatesRequest {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            layer_count: 0,
            layers: [NINFER_HIDDEN_TAP_FINAL_NORM; NINFER_MAX_HIDDEN_TAP_LAYERS],
            route_tag: 0,
            out_bf16_buf: std::ptr::null_mut(),
            out_bf16_capacity_words: 0,
            out_token_ids: std::ptr::null_mut(),
            out_token_types: std::ptr::null_mut(),
            out_token_capacity: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct NinferHiddenStatesMeta {
    pub seq_len: u32,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub _pad: u32,
    pub required_bf16_words: usize,
    pub prefill_seconds: f64,
    pub vision_seconds: f64,
}
