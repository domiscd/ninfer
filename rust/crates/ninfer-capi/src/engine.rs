//! Safe RAII wrappers & `CapiBackend` implementing `InferenceBackend` over `ninfer_engine.dll`.
//!
//! All blocking FFI calls execute inside `tokio::task::spawn_blocking`, and every `extern "C"`
//! callback trampoline wraps its body in `std::panic::catch_unwind` to prevent cross-FFI unwind UB.

use crate::backend::*;
use crate::error::BackendError;
use crate::loader::CapiVtable;
use crate::pinned::PinnedHostBuf;
use crate::raw;
use async_trait::async_trait;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use tokio::sync::mpsc;

pub struct EngineHandle {
    vtable: &'static CapiVtable,
    ptr: *mut raw::NinferEngine,
    device: i32,
}

unsafe impl Send for EngineHandle {}
unsafe impl Sync for EngineHandle {}

impl EngineHandle {
    pub fn create(
        vtable: &'static CapiVtable,
        artifact_path: &str,
        device: i32,
        max_context: u32,
        max_concurrency: u32,
    ) -> Result<Self, BackendError> {
        let mut opts = unsafe { std::mem::zeroed::<raw::NinferEngineOptions>() };
        unsafe { (vtable.engine_options_default)(&mut opts) };
        opts.device = device;
        opts.max_context = max_context;
        opts.max_concurrency = max_concurrency;
        opts.artifact_path = raw::NinferStrView::from_str(artifact_path);

        let mut engine_ptr: *mut raw::NinferEngine = std::ptr::null_mut();
        let mut err = raw::NinferError::default();
        let status = unsafe { (vtable.engine_create)(&opts, &mut engine_ptr, &mut err) };
        if status != raw::NINFER_OK {
            return Err(unsafe { vtable.take_error(status, &mut err) });
        }
        Ok(Self { vtable, ptr: engine_ptr, device })
    }

    pub fn vtable(&self) -> &'static CapiVtable {
        self.vtable
    }

    pub fn raw_ptr(&self) -> *mut raw::NinferEngine {
        self.ptr
    }

    pub fn device(&self) -> i32 {
        self.device
    }
}

impl Drop for EngineHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.vtable.engine_destroy)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

struct StreamTrampolineCtx {
    tx: mpsc::Sender<StreamMessage>,
    cancel: CancelHandle,
}

unsafe extern "C" fn trampoline_on_start(
    start: *const raw::NinferGenerationStart,
    user_data: *mut c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(user_data as *const StreamTrampolineCtx);
        if ctx.cancel.is_cancelled() {
            return 1;
        }
        let s = &*start;
        let msg = StreamMessage::Start {
            prompt: prompt_summary_from_raw(&s.prompt),
            reused_prompt_tokens: s.reused_prompt_tokens,
        };
        if ctx.tx.blocking_send(msg).is_err() {
            ctx.cancel.cancel();
            1
        } else {
            0
        }
    }))
    .unwrap_or(1)
}

unsafe extern "C" fn trampoline_on_progress(
    prog: *const raw::NinferPromptProgress,
    user_data: *mut c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(user_data as *const StreamTrampolineCtx);
        if ctx.cancel.is_cancelled() {
            return 1;
        }
        let p = &*prog;
        let msg = StreamMessage::Progress {
            total_prompt_tokens: p.total_prompt_tokens,
            reused_prompt_tokens: p.reused_prompt_tokens,
            processed_prompt_tokens: p.processed_prompt_tokens,
            elapsed_ns: p.elapsed_ns,
        };
        if ctx.tx.blocking_send(msg).is_err() {
            ctx.cancel.cancel();
            1
        } else {
            0
        }
    }))
    .unwrap_or(1)
}

unsafe extern "C" fn trampoline_on_timing(
    timing: *const raw::NinferTimingObs,
    user_data: *mut c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(user_data as *const StreamTrampolineCtx);
        if ctx.cancel.is_cancelled() {
            return 1;
        }
        let t = &*timing;
        let msg = StreamMessage::Timing {
            generated_tokens: t.generated_tokens,
            prompt_elapsed_ns: t.prompt_elapsed_ns,
            generation_elapsed_ns: t.generation_elapsed_ns,
        };
        if ctx.tx.blocking_send(msg).is_err() {
            ctx.cancel.cancel();
            1
        } else {
            0
        }
    }))
    .unwrap_or(1)
}

unsafe extern "C" fn trampoline_on_event(
    ev: *const raw::NinferStreamEvent,
    user_data: *mut c_void,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        let ctx = &*(user_data as *const StreamTrampolineCtx);
        if ctx.cancel.is_cancelled() {
            return 1;
        }
        let e = &*ev;
        let text = if e.text.ptr.is_null() || e.text.len == 0 {
            String::new()
        } else {
            let bytes = std::slice::from_raw_parts(e.text.ptr as *const u8, e.text.len);
            String::from_utf8_lossy(bytes).into_owned()
        };
        let msg = match e.kind {
            raw::NINFER_EVENT_CONTENT_DELTA => StreamMessage::ContentDelta(text),
            raw::NINFER_EVENT_REASONING_DELTA => StreamMessage::ReasoningDelta(text),
            raw::NINFER_EVENT_TOOL_CALL_START => {
                StreamMessage::ToolCallStart { index: e.tool_index, name: text }
            }
            raw::NINFER_EVENT_TOOL_ARGS_DELTA => StreamMessage::ToolArgsDelta {
                index: e.tool_index,
                text,
                parameter_complete: e.parameter_complete != 0,
            },
            raw::NINFER_EVENT_TOOL_CALL_END => StreamMessage::ToolCallEnd {
                index: e.tool_index,
                status: match e.tool_status {
                    0 => ToolCallStatus::InProgress,
                    1 => ToolCallStatus::Complete,
                    _ => ToolCallStatus::Incomplete,
                },
            },
            raw::NINFER_EVENT_TOKEN_IDS => {
                let ids = if e.token_ids.is_null() || e.token_count == 0 {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(e.token_ids, e.token_count).to_vec()
                };
                StreamMessage::RawTokenIds(ids)
            }
            _ => return 0,
        };
        if ctx.tx.blocking_send(msg).is_err() {
            ctx.cancel.cancel();
            1
        } else {
            0
        }
    }))
    .unwrap_or(1)
}

fn prompt_summary_from_raw(s: &raw::NinferPromptSummary) -> PromptSummary {
    PromptSummary {
        prompt_tokens: s.prompt_tokens,
        starts_in_reasoning: s.starts_in_reasoning != 0,
        thinking_enabled: s.thinking_enabled != 0,
        has_media: s.has_media != 0,
        reasoning_frontier: (s.has_reasoning_frontier != 0).then_some(s.reasoning_frontier),
        continuation_frontier: (s.has_continuation_frontier != 0).then_some(s.continuation_frontier),
    }
}

struct RawPromptGuard {
    vtable: &'static CapiVtable,
    ptr: *mut raw::NinferPrompt,
}

impl RawPromptGuard {
    fn new(vtable: &'static CapiVtable, ptr: *mut raw::NinferPrompt) -> Self {
        Self { vtable, ptr }
    }

    fn as_ptr(&self) -> *mut raw::NinferPrompt {
        self.ptr
    }

    fn disarm(&mut self) {
        self.ptr = std::ptr::null_mut();
    }
}

impl Drop for RawPromptGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.vtable.prompt_destroy)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

fn read_str_view(sv: raw::NinferStrView) -> String {
    if sv.ptr.is_null() || sv.len == 0 {
        String::new()
    } else {
        let b = unsafe { std::slice::from_raw_parts(sv.ptr as *const u8, sv.len) };
        String::from_utf8_lossy(b).into_owned()
    }
}

fn tool_call_status_from_raw(status: u8) -> ToolCallStatus {
    match status {
        0 => ToolCallStatus::InProgress,
        1 => ToolCallStatus::Complete,
        _ => ToolCallStatus::Incomplete,
    }
}

fn token_logprob_from_raw(lp: &raw::NinferTokenLogprob) -> TokenLogprob {
    TokenLogprob { token: lp.token, logprob: lp.logprob, raw_logprob: lp.raw_logprob }
}

unsafe fn read_tool_calls(
    ptr: *const raw::NinferGeneratedToolCallView,
    count: usize,
) -> Vec<GeneratedToolCall> {
    if ptr.is_null() || count == 0 {
        return Vec::new();
    }
    std::slice::from_raw_parts(ptr, count)
        .iter()
        .map(|tc| GeneratedToolCall {
            name: read_str_view(tc.name),
            arguments_json: read_str_view(tc.arguments_json),
            status: tool_call_status_from_raw(tc.status),
        })
        .collect()
}

unsafe fn read_token_logprobs(
    ptr: *const raw::NinferTokenLogprobsView,
    count: usize,
) -> Vec<TokenLogprobs> {
    if ptr.is_null() || count == 0 {
        return Vec::new();
    }
    std::slice::from_raw_parts(ptr, count)
        .iter()
        .map(|v| {
            let top = if v.top.is_null() || v.top_count == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(v.top, v.top_count)
                    .iter()
                    .map(token_logprob_from_raw)
                    .collect()
            };
            let candidates = if v.candidates.is_null() || v.candidate_count == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(v.candidates, v.candidate_count)
                    .iter()
                    .map(token_logprob_from_raw)
                    .collect()
            };
            TokenLogprobs {
                forced: v.forced != 0,
                sampled: token_logprob_from_raw(&v.sampled),
                top,
                candidates,
            }
        })
        .collect()
}

pub struct CapiBackend {
    engine: Arc<EngineHandle>,
}

impl CapiBackend {
    pub fn new(engine: EngineHandle) -> Self {
        Self { engine: Arc::new(engine) }
    }

    pub fn pinned_buf<T: Copy>(&self, len: usize) -> Result<PinnedHostBuf<T>, BackendError> {
        PinnedHostBuf::alloc(self.engine.vtable(), len)
    }
}

#[async_trait]
impl InferenceBackend for CapiBackend {
    fn is_available(&self) -> bool {
        unsafe { (self.engine.vtable().engine_is_available)(self.engine.raw_ptr()) != 0 }
    }

    fn vocab_size(&self) -> u32 {
        unsafe { (self.engine.vtable().engine_vocab_size)(self.engine.raw_ptr()) }
    }

    fn hidden_size(&self) -> u32 {
        unsafe { (self.engine.vtable().engine_hidden_size)(self.engine.raw_ptr()) }
    }

    fn num_layers(&self) -> u32 {
        unsafe { (self.engine.vtable().engine_num_layers)(self.engine.raw_ptr()) }
    }

    fn description_json(&self) -> Result<serde_json::Value, BackendError> {
        let vt = self.engine.vtable();
        let mut buf = raw::NinferOwnedBuffer::default();
        let mut err = raw::NinferError::default();
        let status = unsafe { (vt.engine_description_json)(self.engine.raw_ptr(), &mut buf, &mut err) };
        if status != raw::NINFER_OK {
            return Err(unsafe { vt.take_error(status, &mut err) });
        }
        let s = unsafe { vt.take_owned_string(&mut buf) }.unwrap_or_default();
        serde_json::from_str(&s).map_err(|e| BackendError::Internal(e.to_string()))
    }

    fn tokenize_text(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, BackendError> {
        let vt = self.engine.vtable();
        let sv = raw::NinferStrView::from_str(text);
        let mut out = vec![0i32; text.len().max(16)];
        let mut count = 0usize;
        let mut err = raw::NinferError::default();
        let mut status = unsafe {
            (vt.engine_tokenize_text)(
                self.engine.raw_ptr(),
                sv,
                u8::from(allow_special),
                out.as_mut_ptr(),
                out.len(),
                &mut count,
                &mut err,
            )
        };
        if status == raw::NINFER_ERR_BUFFER_TOO_SMALL {
            unsafe { (vt.error_clear)(&mut err) };
            out.resize(count, 0);
            status = unsafe {
                (vt.engine_tokenize_text)(
                    self.engine.raw_ptr(),
                    sv,
                    u8::from(allow_special),
                    out.as_mut_ptr(),
                    out.len(),
                    &mut count,
                    &mut err,
                )
            };
        }
        if status != raw::NINFER_OK {
            return Err(unsafe { vt.take_error(status, &mut err) });
        }
        out.truncate(count);
        Ok(out)
    }

    fn token_bytes(&self, token_id: i32) -> Result<Vec<u8>, BackendError> {
        let vt = self.engine.vtable();
        let mut out = vec![0u8; 64];
        let mut len = 0usize;
        let mut err = raw::NinferError::default();
        let mut status = unsafe {
            (vt.engine_token_bytes)(
                self.engine.raw_ptr(),
                token_id,
                out.as_mut_ptr(),
                out.len(),
                &mut len,
                &mut err,
            )
        };
        if status == raw::NINFER_ERR_BUFFER_TOO_SMALL {
            unsafe { (vt.error_clear)(&mut err) };
            out.resize(len, 0);
            status = unsafe {
                (vt.engine_token_bytes)(
                    self.engine.raw_ptr(),
                    token_id,
                    out.as_mut_ptr(),
                    out.len(),
                    &mut len,
                    &mut err,
                )
            };
        }
        if status != raw::NINFER_OK {
            return Err(unsafe { vt.take_error(status, &mut err) });
        }
        out.truncate(len);
        Ok(out)
    }

    async fn warmup(&self) -> Result<(), BackendError> {
        let eng = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || {
            let vt = eng.vtable();
            let mut err = raw::NinferError::default();
            let st = unsafe { (vt.engine_warmup)(eng.raw_ptr(), &mut err) };
            if st != raw::NINFER_OK {
                return Err(unsafe { vt.take_error(st, &mut err) });
            }
            Ok(())
        })
        .await
        .map_err(|e| BackendError::Internal(e.to_string()))?
    }

    fn request_stop(&self) {
        unsafe { (self.engine.vtable().engine_request_stop)(self.engine.raw_ptr()) };
    }

    async fn prepare_prompt(
        &self,
        spec: PromptSpec,
        _cancel: CancelHandle,
    ) -> Result<PreparedPrompt, BackendError> {
        match spec {
            PromptSpec::Tokens { tokens, starts_in_reasoning, thinking_enabled, .. } => {
                Ok(PreparedPrompt {
                    id: 0,
                    summary: PromptSummary {
                        prompt_tokens: tokens.len() as u32,
                        starts_in_reasoning,
                        thinking_enabled,
                        ..Default::default()
                    },
                    tokens,
                })
            }
            PromptSpec::ChatJson(_) => Err(BackendError::Unsupported(
                "ChatJson direct prepare wired in Phase 2 ninfer-serve".into(),
            )),
        }
    }

    async fn generate(
        &self,
        prompt: PreparedPrompt,
        options: RequestOptions,
        stream_tx: Option<mpsc::Sender<StreamMessage>>,
        cancel: CancelHandle,
    ) -> Result<GenerationOutcome, BackendError> {
        let eng = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || {
            let vt = eng.vtable();
            let mut err = raw::NinferError::default();
            let mut raw_prompt: *mut raw::NinferPrompt = std::ptr::null_mut();
            let st = unsafe {
                (vt.prompt_prepare_tokens)(
                    eng.raw_ptr(),
                    prompt.tokens.as_ptr(),
                    prompt.tokens.len(),
                    std::ptr::null(),
                    &mut raw_prompt,
                    &mut err,
                )
            };
            if st != raw::NINFER_OK {
                return Err(unsafe { vt.take_error(st, &mut err) });
            }
            let mut prompt_guard = RawPromptGuard::new(vt, raw_prompt);

            let mut ropts = raw::NinferRequestOptions::default();
            unsafe { (vt.request_options_default)(&mut ropts) };
            ropts.requested_output_tokens = options.requested_output_tokens;
            ropts.allow_prefix_reuse = u8::from(options.allow_prefix_reuse);
            ropts.allow_prefix_publication = u8::from(options.allow_prefix_publication);
            ropts.logprobs_enabled = u8::from(options.logprobs);
            ropts.top_logprobs = options.top_logprobs;
            if !options.logprob_candidates.is_empty() {
                ropts.logprob_candidates = options.logprob_candidates.as_ptr();
                ropts.logprob_candidate_count = options.logprob_candidates.len();
            }
            if !options.logprob_prompt_positions.is_empty() {
                ropts.logprob_prompt_positions = options.logprob_prompt_positions.as_ptr();
                ropts.logprob_prompt_position_count = options.logprob_prompt_positions.len();
            }
            ropts.output_raw = u8::from(options.output_raw);
            ropts.consumer_mode = if stream_tx.is_some() { 1 } else { 0 };
            ropts.obs_route_tag = options.route_tag;
            if let Some(t) = options.temperature {
                ropts.sampling.present_mask |= raw::NINFER_SAMP_HAS_TEMPERATURE;
                ropts.sampling.temperature = t;
            }
            if let Some(k) = options.top_k {
                ropts.sampling.present_mask |= raw::NINFER_SAMP_HAS_TOP_K;
                ropts.sampling.top_k = k;
            }
            if let Some(p) = options.top_p {
                ropts.sampling.present_mask |= raw::NINFER_SAMP_HAS_TOP_P;
                ropts.sampling.top_p = p;
            }
            if let Some(b) = options.thinking_budget {
                ropts.has_thinking_budget = 1;
                ropts.thinking_budget = b;
            }

            let mut raw_req: *mut raw::NinferRequest = std::ptr::null_mut();
            let st = unsafe {
                (vt.engine_submit)(
                    eng.raw_ptr(),
                    prompt_guard.as_ptr(),
                    &ropts,
                    std::ptr::null(),
                    &mut raw_req,
                    &mut err,
                )
            };
            if st != raw::NINFER_OK {
                return Err(unsafe { vt.take_error(st, &mut err) });
            }
            // C API consumes and destroys raw_prompt iff engine_submit returns NINFER_OK.
            prompt_guard.disarm();

            let mut raw_res: *mut raw::NinferGenerationResult = std::ptr::null_mut();
            let wait_st = if let Some(tx) = stream_tx {
                let mut ctx = StreamTrampolineCtx { tx, cancel: cancel.clone() };
                let cb = raw::NinferStreamCallbacks {
                    on_start: Some(trampoline_on_start),
                    on_progress: Some(trampoline_on_progress),
                    on_timing: Some(trampoline_on_timing),
                    on_event: Some(trampoline_on_event),
                    user_data: &mut ctx as *mut StreamTrampolineCtx as *mut c_void,
                };
                unsafe { (vt.request_wait)(raw_req, &cb, cancel.raw_ptr(), &mut raw_res, &mut err) }
            } else {
                unsafe {
                    (vt.request_wait)(
                        raw_req,
                        std::ptr::null(),
                        cancel.raw_ptr(),
                        &mut raw_res,
                        &mut err,
                    )
                }
            };
            unsafe { (vt.request_destroy)(raw_req) };
            if wait_st != raw::NINFER_OK {
                return Err(unsafe { vt.take_error(wait_st, &mut err) });
            }

            let mut view = unsafe { std::mem::zeroed::<raw::NinferGenerationResultView>() };
            unsafe { (vt.generation_result_view)(raw_res, &mut view) };
            let outcome = GenerationOutcome {
                prompt: prompt_summary_from_raw(&view.prompt),
                content: read_str_view(view.content),
                reasoning: read_str_view(view.reasoning),
                generated_token_ids: if view.generated_token_ids.is_null()
                    || view.generated_token_count == 0
                {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            view.generated_token_ids,
                            view.generated_token_count,
                        )
                        .to_vec()
                    }
                },
                tool_calls: unsafe { read_tool_calls(view.tool_calls, view.tool_call_count) },
                token_logprobs: unsafe {
                    read_token_logprobs(view.token_logprobs, view.token_logprobs_count)
                },
                prompt_logprobs: unsafe {
                    read_token_logprobs(view.prompt_logprobs, view.prompt_logprobs_count)
                },
                reasoning_tokens: view.reasoning_tokens,
                finish_reason: match view.finish_reason {
                    1 => FinishReason::OutputLimit,
                    2 => FinishReason::ContextCapacity,
                    3 => FinishReason::StopToken,
                    4 => FinishReason::StopString,
                    5 => FinishReason::Cancelled,
                    _ => FinishReason::None,
                },
                matched_stop_string: (view.has_matched_stop_string != 0)
                    .then(|| read_str_view(view.matched_stop_string)),
                stats_json: serde_json::from_str(&read_str_view(view.stats_json))
                    .unwrap_or(serde_json::Value::Null),
            };
            unsafe { (vt.generation_result_destroy)(raw_res) };
            Ok(outcome)
        })
        .await
        .map_err(|e| BackendError::Internal(e.to_string()))?
    }

    async fn score_tokens(
        &self,
        tokens: &[i32],
        opts: CausalScoreOptions,
    ) -> Result<CausalScores, BackendError> {
        let eng = Arc::clone(&self.engine);
        let tok_vec = tokens.to_vec();
        tokio::task::spawn_blocking(move || {
            let vt = eng.vtable();
            let c_opts = raw::NinferCausalScoreOptions {
                struct_size: std::mem::size_of::<raw::NinferCausalScoreOptions>() as u32,
                first_target: opts.first_target,
                reference_count: opts.reference_count,
                capture_hidden_rows: u8::from(opts.capture_hidden_rows),
                _pad: [0; 3],
                reference_tokens: if opts.reference_tokens.is_empty() {
                    std::ptr::null()
                } else {
                    opts.reference_tokens.as_ptr()
                },
                reference_token_len: opts.reference_tokens.len(),
                caller_hidden_out: std::ptr::null_mut(),
                caller_hidden_capacity_words: 0,
            };
            let mut raw_scores: *mut raw::NinferCausalScores = std::ptr::null_mut();
            let mut err = raw::NinferError::default();
            let st = unsafe {
                (vt.engine_score_tokens)(
                    eng.raw_ptr(),
                    tok_vec.as_ptr(),
                    tok_vec.len(),
                    &c_opts,
                    &mut raw_scores,
                    &mut err,
                )
            };
            if st != raw::NINFER_OK {
                return Err(unsafe { vt.take_error(st, &mut err) });
            }
            let mut view = unsafe { std::mem::zeroed::<raw::NinferCausalScoresView>() };
            unsafe { (vt.causal_scores_view)(raw_scores, &mut view) };
            let out = CausalScores {
                target_logprobs: if view.target_logprobs.is_null() {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(view.target_logprobs, view.target_count).to_vec() }
                },
                reference_logprobs: if view.reference_logprobs.is_null() {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(view.reference_logprobs, view.reference_logprob_count)
                            .to_vec()
                    }
                },
                argmax_tokens: if view.argmax_tokens.is_null() {
                    Vec::new()
                } else {
                    unsafe { std::slice::from_raw_parts(view.argmax_tokens, view.argmax_count).to_vec() }
                },
                argmax_logprobs: if view.argmax_logprobs.is_null() {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(view.argmax_logprobs, view.argmax_count).to_vec()
                    }
                },
                hidden_size: view.hidden_size,
                hidden_rows_bf16: if view.hidden_rows.is_null() {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(view.hidden_rows, view.hidden_row_words).to_vec()
                    }
                },
            };
            unsafe { (vt.causal_scores_destroy)(raw_scores) };
            Ok(out)
        })
        .await
        .map_err(|e| BackendError::Internal(e.to_string()))?
    }

    async fn score_candidates(
        &self,
        _req: CandidateScoreRequest,
        _cancel: CancelHandle,
    ) -> Result<Vec<CandidateBranchResult>, BackendError> {
        Err(BackendError::Unsupported(
            "ninfer_engine_score_candidates awaits Phase 3 batched gather-GEMV hook".into(),
        ))
    }

    async fn export_hidden_states(
        &self,
        prompt: PreparedPrompt,
        layers: &[i32],
        route_tag: u64,
        cancel: CancelHandle,
    ) -> Result<HiddenStatesOutput, BackendError> {
        let eng = Arc::clone(&self.engine);
        let layers_vec = layers.to_vec();
        tokio::task::spawn_blocking(move || {
            let vt = eng.vtable();
            let reported_h = unsafe { (vt.engine_hidden_size)(eng.raw_ptr()) } as usize;
            let initial_h = if reported_h > 0 { reported_h } else { 4096 };
            let n_layers = layers_vec.len().max(1);
            let mut bf16 =
                vec![0u16; prompt.tokens.len().saturating_mul(n_layers).saturating_mul(initial_h)];
            let mut tok_ids = vec![0i32; prompt.tokens.len()];
            let mut tok_types = vec![0u8; prompt.tokens.len()];

            for attempt in 0..2 {
                let mut err = raw::NinferError::default();
                let mut raw_prompt: *mut raw::NinferPrompt = std::ptr::null_mut();
                let st = unsafe {
                    (vt.prompt_prepare_tokens)(
                        eng.raw_ptr(),
                        prompt.tokens.as_ptr(),
                        prompt.tokens.len(),
                        std::ptr::null(),
                        &mut raw_prompt,
                        &mut err,
                    )
                };
                if st != raw::NINFER_OK {
                    return Err(unsafe { vt.take_error(st, &mut err) });
                }
                let mut prompt_guard = RawPromptGuard::new(vt, raw_prompt);

                let mut req = raw::NinferHiddenStatesRequest::default();
                req.layer_count = layers_vec.len() as u32;
                for (i, &l) in layers_vec.iter().take(raw::NINFER_MAX_HIDDEN_TAP_LAYERS).enumerate()
                {
                    req.layers[i] = l;
                }
                req.route_tag = route_tag;
                req.out_bf16_buf = bf16.as_mut_ptr();
                req.out_bf16_capacity_words = bf16.len();
                req.out_token_ids = tok_ids.as_mut_ptr();
                req.out_token_types = tok_types.as_mut_ptr();
                req.out_token_capacity = tok_ids.len();

                let mut meta = raw::NinferHiddenStatesMeta::default();
                let st = unsafe {
                    (vt.engine_export_hidden_states)(
                        eng.raw_ptr(),
                        prompt_guard.as_ptr(),
                        &req,
                        cancel.raw_ptr(),
                        &mut meta,
                        &mut err,
                    )
                };
                if st == raw::NINFER_OK {
                    // C API consumes and destroys raw_prompt iff export_hidden_states returns NINFER_OK.
                    prompt_guard.disarm();
                    bf16.truncate(meta.required_bf16_words);
                    tok_ids.truncate(meta.seq_len as usize);
                    tok_types.truncate(meta.seq_len as usize);
                    return Ok(HiddenStatesOutput {
                        seq_len: meta.seq_len,
                        num_layers: meta.num_layers,
                        hidden_size: meta.hidden_size,
                        bf16_words: bf16,
                        token_ids: tok_ids,
                        token_types: tok_types,
                        prefill_seconds: meta.prefill_seconds,
                        vision_seconds: meta.vision_seconds,
                    });
                }
                if st == raw::NINFER_ERR_BUFFER_TOO_SMALL
                    && attempt == 0
                    && meta.required_bf16_words > bf16.len()
                {
                    unsafe { (vt.error_clear)(&mut err) };
                    // Dropping prompt_guard destroys the unconsumed raw_prompt cleanly before retry.
                    drop(prompt_guard);
                    bf16.resize(meta.required_bf16_words, 0);
                    continue;
                }
                // On any non-OK return, prompt_guard drops and destroys raw_prompt (zero leak/UAF).
                return Err(unsafe { vt.take_error(st, &mut err) });
            }
            unreachable!("export_hidden_states retry loop always returns on attempt 0 or 1")
        })
        .await
        .map_err(|e| BackendError::Internal(e.to_string()))?
    }

    async fn snapshot_json(
        &self,
        include_requests: bool,
        non_blocking: bool,
    ) -> Result<Option<serde_json::Value>, BackendError> {
        let eng = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || {
            let vt = eng.vtable();
            let mut flags = 0u32;
            if include_requests {
                flags |= raw::NINFER_SNAPSHOT_INCLUDE_REQUESTS;
            }
            if non_blocking {
                flags |= raw::NINFER_SNAPSHOT_NON_BLOCKING;
            }
            let mut buf = raw::NinferOwnedBuffer::default();
            let mut err = raw::NinferError::default();
            let st = unsafe { (vt.engine_snapshot_json)(eng.raw_ptr(), flags, &mut buf, &mut err) };
            if st != raw::NINFER_OK {
                return Err(unsafe { vt.take_error(st, &mut err) });
            }
            match unsafe { vt.take_owned_string(&mut buf) } {
                None => Ok(None),
                Some(s) => serde_json::from_str(&s)
                    .map(Some)
                    .map_err(|e| BackendError::Internal(e.to_string())),
            }
        })
        .await
        .map_err(|e| BackendError::Internal(e.to_string()))?
    }

    async fn quiesce(&self, hold_ms: u64) -> Result<QuiesceReport, BackendError> {
        let eng = Arc::clone(&self.engine);
        tokio::task::spawn_blocking(move || {
            unsafe extern "C" fn sleep_work(ud: *mut c_void, _err: *mut raw::NinferError) -> i32 {
                let ms = ud as usize as u64;
                if ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(ms));
                }
                raw::NINFER_OK
            }
            let vt = eng.vtable();
            let mut rep = raw::NinferQuiesceReport::default();
            let mut err = raw::NinferError::default();
            let st = unsafe {
                (vt.engine_quiesce)(
                    eng.raw_ptr(),
                    Some(sleep_work),
                    hold_ms as usize as *mut c_void,
                    &mut rep,
                    &mut err,
                )
            };
            if st != raw::NINFER_OK {
                return Err(unsafe { vt.take_error(st, &mut err) });
            }
            Ok(QuiesceReport {
                drain_ns: rep.drain_ns,
                work_ns: rep.work_ns,
                requests_held: rep.requests_held,
            })
        })
        .await
        .map_err(|e| BackendError::Internal(e.to_string()))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    struct FakeEngineState {
        prompts_created: AtomicUsize,
        prompts_destroyed: AtomicUsize,
        prompts_consumed: AtomicUsize,
        force_hidden_error: AtomicUsize,
        submitted_candidates: Mutex<Vec<i32>>,
        submitted_prompt_positions: Mutex<Vec<u32>>,
        true_hidden_size: u32,
    }

    struct FakePrompt {
        engine: *const FakeEngineState,
        tokens: Vec<i32>,
    }

    struct FakeResult {
        tool_name: String,
        tool_args: String,
        tool_views: Vec<raw::NinferGeneratedToolCallView>,
        top_buf: Vec<raw::NinferTokenLogprob>,
        cand_buf: Vec<raw::NinferTokenLogprob>,
        token_lp_views: Vec<raw::NinferTokenLogprobsView>,
        prompt_lp_views: Vec<raw::NinferTokenLogprobsView>,
        gen_tokens: Vec<i32>,
    }

    unsafe extern "C" fn stub_abi_version() -> u32 {
        raw::NINFER_CAPI_ABI_VERSION
    }
    unsafe extern "C" fn stub_error_clear(err: *mut raw::NinferError) {
        if !err.is_null() {
            *err = raw::NinferError::default();
        }
    }
    unsafe extern "C" fn stub_buffer_free(_: *mut raw::NinferOwnedBuffer) {}
    unsafe extern "C" fn stub_pinned_alloc(_: usize, _: *mut *mut c_void, _: *mut raw::NinferError) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_pinned_free(_: *mut c_void) {}
    unsafe extern "C" fn stub_cancel_create() -> *mut raw::NinferCancelToken {
        std::ptr::null_mut()
    }
    unsafe extern "C" fn stub_cancel_cancel(_: *mut raw::NinferCancelToken) {}
    unsafe extern "C" fn stub_cancel_is(_: *const raw::NinferCancelToken) -> u8 {
        0
    }
    unsafe extern "C" fn stub_cancel_destroy(_: *mut raw::NinferCancelToken) {}
    unsafe extern "C" fn stub_engine_opts_default(o: *mut raw::NinferEngineOptions) {
        *o = std::mem::zeroed();
        (*o).struct_size = std::mem::size_of::<raw::NinferEngineOptions>() as u32;
    }
    unsafe extern "C" fn stub_engine_create(
        _: *const raw::NinferEngineOptions,
        _: *mut *mut raw::NinferEngine,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_engine_warmup(_: *mut raw::NinferEngine, _: *mut raw::NinferError) -> i32 {
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_engine_avail(_: *const raw::NinferEngine) -> u8 {
        1
    }
    unsafe extern "C" fn stub_engine_stop(_: *mut raw::NinferEngine) {}
    unsafe extern "C" fn stub_engine_destroy(eng: *mut raw::NinferEngine) {
        if !eng.is_null() {
            drop(Box::from_raw(eng as *mut FakeEngineState));
        }
    }
    unsafe extern "C" fn stub_reclaim(_: i32, _: *mut raw::NinferError) -> i32 {
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_quiesce(
        _: *mut raw::NinferEngine,
        _: raw::NinferQuiesceWorkFn,
        _: *mut c_void,
        _: *mut raw::NinferQuiesceReport,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_set_floor(_: u64) {}
    unsafe extern "C" fn stub_get_floor() -> u64 {
        0
    }
    unsafe extern "C" fn stub_dev_mem(_: i32, _: *mut raw::NinferOwnedBuffer, _: *mut raw::NinferError) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_zero_u32(_: *const raw::NinferEngine) -> u32 {
        0
    }
    unsafe extern "C" fn stub_samp_defaults(
        _: *const raw::NinferEngine,
        _: *mut raw::NinferModelSamplingDefaults,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_prompt_caps(
        _: *const raw::NinferEngine,
        _: *mut raw::NinferPromptCapabilities,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_owned_buf(
        _: *const raw::NinferEngine,
        _: *mut raw::NinferOwnedBuffer,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_tokenize(
        _: *const raw::NinferEngine,
        _: raw::NinferStrView,
        _: u8,
        _: *mut i32,
        _: usize,
        _: *mut usize,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_token_bytes(
        _: *const raw::NinferEngine,
        _: i32,
        _: *mut u8,
        _: usize,
        _: *mut usize,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_prepare_chat(
        _: *const raw::NinferEngine,
        _: *const raw::NinferPromptInput,
        _: u64,
        _: *const raw::NinferCancelToken,
        _: *mut *mut raw::NinferPrompt,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_prepare_tokens(
        eng: *const raw::NinferEngine,
        tokens: *const i32,
        count: usize,
        _: *const raw::NinferTokenPromptMeta,
        out_prompt: *mut *mut raw::NinferPrompt,
        _: *mut raw::NinferError,
    ) -> i32 {
        let st = &*(eng as *const FakeEngineState);
        st.prompts_created.fetch_add(1, Ordering::SeqCst);
        let slice = if tokens.is_null() || count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(tokens, count)
        };
        let p = Box::new(FakePrompt { engine: st as *const FakeEngineState, tokens: slice.to_vec() });
        *out_prompt = Box::into_raw(p) as *mut raw::NinferPrompt;
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_prepare_segments(
        _: *const raw::NinferEngine,
        _: *const raw::NinferPromptSegment,
        _: usize,
        _: *const raw::NinferTokenPromptMeta,
        _: u64,
        _: *const raw::NinferCancelToken,
        _: *mut *mut raw::NinferPrompt,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_count_tokens(
        _: *const raw::NinferEngine,
        _: *const raw::NinferPromptInput,
        _: u64,
        _: *const raw::NinferCancelToken,
        _: *mut u32,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_prompt_summary(_: *const raw::NinferPrompt, _: *mut raw::NinferPromptSummary) {}
    unsafe extern "C" fn stub_prompt_stats(_: *const raw::NinferPrompt, _: *mut raw::NinferPromptPrepStats) {}
    unsafe extern "C" fn stub_prompt_destroy(prompt: *mut raw::NinferPrompt) {
        if !prompt.is_null() {
            let p = Box::from_raw(prompt as *mut FakePrompt);
            (*p.engine).prompts_destroyed.fetch_add(1, Ordering::SeqCst);
        }
    }
    unsafe extern "C" fn stub_req_opts_default(o: *mut raw::NinferRequestOptions) {
        *o = raw::NinferRequestOptions::default();
    }
    unsafe extern "C" fn stub_submit(
        eng: *mut raw::NinferEngine,
        prompt: *mut raw::NinferPrompt,
        opts: *const raw::NinferRequestOptions,
        _: *const raw::NinferObservationCallbacks,
        out_req: *mut *mut raw::NinferRequest,
        _: *mut raw::NinferError,
    ) -> i32 {
        let st = &*(eng as *const FakeEngineState);
        let o = &*opts;
        if !o.logprob_candidates.is_null() && o.logprob_candidate_count > 0 {
            *st.submitted_candidates.lock().unwrap() =
                std::slice::from_raw_parts(o.logprob_candidates, o.logprob_candidate_count).to_vec();
        }
        if !o.logprob_prompt_positions.is_null() && o.logprob_prompt_position_count > 0 {
            *st.submitted_prompt_positions.lock().unwrap() =
                std::slice::from_raw_parts(o.logprob_prompt_positions, o.logprob_prompt_position_count)
                    .to_vec();
        }
        // Consume & destroy prompt on NINFER_OK.
        drop(Box::from_raw(prompt as *mut FakePrompt));
        st.prompts_consumed.fetch_add(1, Ordering::SeqCst);
        *out_req = Box::into_raw(Box::new(1u8)) as *mut raw::NinferRequest;
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_req_id(_: *const raw::NinferRequest) -> u64 {
        1
    }
    unsafe extern "C" fn stub_req_sampling(_: *const raw::NinferRequest, _: *mut raw::NinferResolvedSampling) {}
    unsafe extern "C" fn stub_req_admit(
        _: *mut raw::NinferRequest,
        _: *const raw::NinferCancelToken,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_req_wait(
        _: *mut raw::NinferRequest,
        _: *const raw::NinferStreamCallbacks,
        _: *const raw::NinferCancelToken,
        out_res: *mut *mut raw::NinferGenerationResult,
        _: *mut raw::NinferError,
    ) -> i32 {
        let mut res = Box::new(FakeResult {
            tool_name: "get_weather".to_string(),
            tool_args: r#"{"city":"Paris"}"#.to_string(),
            tool_views: Vec::new(),
            top_buf: vec![raw::NinferTokenLogprob { token: 42, logprob: -0.1, raw_logprob: -0.15 }],
            cand_buf: vec![raw::NinferTokenLogprob { token: 99, logprob: -1.2, raw_logprob: -1.25 }],
            token_lp_views: Vec::new(),
            prompt_lp_views: Vec::new(),
            gen_tokens: vec![42],
        });
        let tool_view = raw::NinferGeneratedToolCallView {
            name: raw::NinferStrView::from_str(&res.tool_name),
            arguments_json: raw::NinferStrView::from_str(&res.tool_args),
            status: 1,
            _pad: [0; 7],
        };
        res.tool_views.push(tool_view);
        let lp_view = raw::NinferTokenLogprobsView {
            forced: 0,
            _pad: [0; 3],
            sampled: raw::NinferTokenLogprob { token: 42, logprob: -0.1, raw_logprob: -0.15 },
            top: res.top_buf.as_ptr(),
            top_count: res.top_buf.len(),
            candidates: res.cand_buf.as_ptr(),
            candidate_count: res.cand_buf.len(),
        };
        res.token_lp_views.push(lp_view);
        let prompt_lp = raw::NinferTokenLogprobsView {
            forced: 1,
            _pad: [0; 3],
            sampled: raw::NinferTokenLogprob { token: 7, logprob: -0.5, raw_logprob: -0.5 },
            top: std::ptr::null(),
            top_count: 0,
            candidates: std::ptr::null(),
            candidate_count: 0,
        };
        res.prompt_lp_views.push(prompt_lp);
        *out_res = Box::into_raw(res) as *mut raw::NinferGenerationResult;
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_req_destroy(req: *mut raw::NinferRequest) {
        if !req.is_null() {
            drop(Box::from_raw(req as *mut u8));
        }
    }
    unsafe extern "C" fn stub_res_view(
        res: *const raw::NinferGenerationResult,
        out: *mut raw::NinferGenerationResultView,
    ) {
        let r = &*(res as *const FakeResult);
        *out = std::mem::zeroed();
        (*out).finish_reason = 3;
        (*out).generated_token_ids = r.gen_tokens.as_ptr();
        (*out).generated_token_count = r.gen_tokens.len();
        (*out).tool_calls = r.tool_views.as_ptr();
        (*out).tool_call_count = r.tool_views.len();
        (*out).token_logprobs = r.token_lp_views.as_ptr();
        (*out).token_logprobs_count = r.token_lp_views.len();
        (*out).prompt_logprobs = r.prompt_lp_views.as_ptr();
        (*out).prompt_logprobs_count = r.prompt_lp_views.len();
    }
    unsafe extern "C" fn stub_res_destroy(res: *mut raw::NinferGenerationResult) {
        if !res.is_null() {
            drop(Box::from_raw(res as *mut FakeResult));
        }
    }
    unsafe extern "C" fn stub_score_tokens(
        _: *mut raw::NinferEngine,
        _: *const i32,
        _: usize,
        _: *const raw::NinferCausalScoreOptions,
        _: *mut *mut raw::NinferCausalScores,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_causal_view(_: *const raw::NinferCausalScores, _: *mut raw::NinferCausalScoresView) {}
    unsafe extern "C" fn stub_causal_destroy(_: *mut raw::NinferCausalScores) {}
    unsafe extern "C" fn stub_score_cands(
        _: *mut raw::NinferEngine,
        _: *const raw::NinferCandidateScoreRequest,
        _: *const raw::NinferCancelToken,
        _: *mut *mut raw::NinferCandidateScores,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_cands_count(_: *const raw::NinferCandidateScores) -> usize {
        0
    }
    unsafe extern "C" fn stub_cands_branch(
        _: *const raw::NinferCandidateScores,
        _: usize,
        _: *mut raw::NinferCandidateBranchResultView,
    ) {
    }
    unsafe extern "C" fn stub_cands_destroy(_: *mut raw::NinferCandidateScores) {}
    unsafe extern "C" fn stub_export_hidden(
        eng: *mut raw::NinferEngine,
        prompt: *mut raw::NinferPrompt,
        req: *const raw::NinferHiddenStatesRequest,
        _: *const raw::NinferCancelToken,
        out_meta: *mut raw::NinferHiddenStatesMeta,
        err: *mut raw::NinferError,
    ) -> i32 {
        let st = &*(eng as *const FakeEngineState);
        if st.force_hidden_error.load(Ordering::SeqCst) != 0 {
            (*err).status = raw::NINFER_ERR_CANCELLED;
            (*err).http_status = 499;
            // Prompt NOT consumed on error — caller must destroy.
            return raw::NINFER_ERR_CANCELLED;
        }
        let p = &*(prompt as *const FakePrompt);
        let r = &*req;
        let seq_len = p.tokens.len() as u32;
        let n_layers = r.layer_count.max(1);
        let h = st.true_hidden_size;
        let needed = (seq_len as usize) * (n_layers as usize) * (h as usize);
        (*out_meta).seq_len = seq_len;
        (*out_meta).num_layers = n_layers;
        (*out_meta).hidden_size = h;
        (*out_meta).required_bf16_words = needed;
        if needed > r.out_bf16_capacity_words {
            (*err).status = raw::NINFER_ERR_BUFFER_TOO_SMALL;
            (*err).http_status = 400;
            // Prompt NOT consumed on BUFFER_TOO_SMALL — caller must destroy.
            return raw::NINFER_ERR_BUFFER_TOO_SMALL;
        }
        let out_slice = std::slice::from_raw_parts_mut(r.out_bf16_buf, needed);
        for (i, slot) in out_slice.iter_mut().enumerate() {
            *slot = (i & 0xFFFF) as u16;
        }
        if !r.out_token_ids.is_null() && r.out_token_capacity >= p.tokens.len() {
            std::ptr::copy_nonoverlapping(p.tokens.as_ptr(), r.out_token_ids, p.tokens.len());
        }
        // Consume & destroy prompt ONLY on NINFER_OK.
        drop(Box::from_raw(prompt as *mut FakePrompt));
        st.prompts_consumed.fetch_add(1, Ordering::SeqCst);
        raw::NINFER_OK
    }
    unsafe extern "C" fn stub_snapshot(
        _: *const raw::NinferEngine,
        _: u32,
        _: *mut raw::NinferOwnedBuffer,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_begin_meas(
        _: *mut raw::NinferEngine,
        _: u8,
        _: *mut raw::NinferOwnedBuffer,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_end_meas(
        _: *mut raw::NinferEngine,
        _: *mut raw::NinferOwnedBuffer,
        _: *mut raw::NinferError,
    ) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }
    unsafe extern "C" fn stub_reset_peaks(_: *mut raw::NinferEngine, _: *mut raw::NinferError) -> i32 {
        raw::NINFER_ERR_UNSUPPORTED
    }

    static FAKE_VTABLE: CapiVtable = CapiVtable {
        abi_version: stub_abi_version,
        error_clear: stub_error_clear,
        buffer_free: stub_buffer_free,
        pinned_alloc: stub_pinned_alloc,
        pinned_free: stub_pinned_free,
        cancel_token_create: stub_cancel_create,
        cancel_token_cancel: stub_cancel_cancel,
        cancel_token_is_cancelled: stub_cancel_is,
        cancel_token_destroy: stub_cancel_destroy,
        engine_options_default: stub_engine_opts_default,
        engine_create: stub_engine_create,
        engine_warmup: stub_engine_warmup,
        engine_is_available: stub_engine_avail,
        engine_request_stop: stub_engine_stop,
        engine_destroy: stub_engine_destroy,
        runtime_reclaim_device_cache: stub_reclaim,
        engine_quiesce: stub_quiesce,
        set_desktop_reserve_floor: stub_set_floor,
        get_desktop_reserve_floor: stub_get_floor,
        device_memory_json: stub_dev_mem,
        engine_vocab_size: stub_zero_u32,
        engine_hidden_size: stub_zero_u32, // Simulate Phase 0 hidden_size() == 0
        engine_num_layers: stub_zero_u32,
        engine_sampling_defaults: stub_samp_defaults,
        engine_prompt_capabilities: stub_prompt_caps,
        engine_chat_template_source: stub_owned_buf,
        engine_description_json: stub_owned_buf,
        engine_startup_report_json: stub_owned_buf,
        engine_options_json: stub_owned_buf,
        engine_tokenize_text: stub_tokenize,
        engine_token_bytes: stub_token_bytes,
        prompt_prepare_chat: stub_prepare_chat,
        prompt_prepare_tokens: stub_prepare_tokens,
        prompt_prepare_segments: stub_prepare_segments,
        engine_count_tokens: stub_count_tokens,
        prompt_summary: stub_prompt_summary,
        prompt_prep_stats: stub_prompt_stats,
        prompt_destroy: stub_prompt_destroy,
        request_options_default: stub_req_opts_default,
        engine_submit: stub_submit,
        request_id: stub_req_id,
        request_resolved_sampling: stub_req_sampling,
        request_wait_for_admission: stub_req_admit,
        request_wait: stub_req_wait,
        request_destroy: stub_req_destroy,
        generation_result_view: stub_res_view,
        generation_result_destroy: stub_res_destroy,
        engine_score_tokens: stub_score_tokens,
        causal_scores_view: stub_causal_view,
        causal_scores_destroy: stub_causal_destroy,
        engine_score_candidates: stub_score_cands,
        candidate_scores_count: stub_cands_count,
        candidate_scores_branch: stub_cands_branch,
        candidate_scores_destroy: stub_cands_destroy,
        engine_export_hidden_states: stub_export_hidden,
        engine_snapshot_json: stub_snapshot,
        engine_begin_measurement: stub_begin_meas,
        engine_end_measurement: stub_end_meas,
        engine_reset_measurement_peaks: stub_reset_peaks,
    };

    fn make_fake_backend(true_hidden_size: u32) -> (CapiBackend, *const FakeEngineState) {
        let state = Box::new(FakeEngineState {
            prompts_created: AtomicUsize::new(0),
            prompts_destroyed: AtomicUsize::new(0),
            prompts_consumed: AtomicUsize::new(0),
            force_hidden_error: AtomicUsize::new(0),
            submitted_candidates: Mutex::new(Vec::new()),
            submitted_prompt_positions: Mutex::new(Vec::new()),
            true_hidden_size,
        });
        let raw_ptr = Box::into_raw(state);
        let handle = EngineHandle {
            vtable: &FAKE_VTABLE,
            ptr: raw_ptr as *mut raw::NinferEngine,
            device: 0,
        };
        (CapiBackend::new(handle), raw_ptr as *const FakeEngineState)
    }

    #[tokio::test]
    async fn capi_backend_generate_forwards_logprobs_and_populates_views() {
        let (backend, state_ptr) = make_fake_backend(5120);
        let prompt = PreparedPrompt {
            id: 1,
            summary: PromptSummary { prompt_tokens: 3, ..Default::default() },
            tokens: vec![1, 2, 3],
        };
        let opts = RequestOptions {
            requested_output_tokens: 8,
            logprobs: true,
            top_logprobs: 1,
            logprob_candidates: vec![99, 100],
            logprob_prompt_positions: vec![0, 2],
            ..Default::default()
        };
        let out = backend.generate(prompt, opts, None, CancelHandle::new()).await.unwrap();

        let state = unsafe { &*state_ptr };
        assert_eq!(*state.submitted_candidates.lock().unwrap(), vec![99, 100]);
        assert_eq!(*state.submitted_prompt_positions.lock().unwrap(), vec![0, 2]);
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].name, "get_weather");
        assert_eq!(out.tool_calls[0].arguments_json, r#"{"city":"Paris"}"#);
        assert_eq!(out.tool_calls[0].status, ToolCallStatus::Complete);
        assert_eq!(out.token_logprobs.len(), 1);
        assert_eq!(out.token_logprobs[0].sampled.token, 42);
        assert_eq!(out.token_logprobs[0].top.len(), 1);
        assert_eq!(out.token_logprobs[0].candidates.len(), 1);
        assert_eq!(out.token_logprobs[0].candidates[0].token, 99);
        assert_eq!(out.prompt_logprobs.len(), 1);
        assert!(out.prompt_logprobs[0].forced);
        assert_eq!(out.prompt_logprobs[0].sampled.token, 7);
        assert_eq!(state.prompts_created.load(Ordering::SeqCst), 1);
        assert_eq!(state.prompts_consumed.load(Ordering::SeqCst), 1);
        assert_eq!(state.prompts_destroyed.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn capi_backend_export_hidden_states_retries_h5120_and_frees_on_error() {
        let (backend, state_ptr) = make_fake_backend(5120);
        let prompt = PreparedPrompt {
            id: 1,
            summary: PromptSummary { prompt_tokens: 4, ..Default::default() },
            tokens: vec![10, 20, 30, 40],
        };
        // hidden_size() returns 0 (Phase 0), so attempt 0 allocates 4*2*4096 = 32768 words,
        // receives BUFFER_TOO_SMALL (required = 4*2*5120 = 40960), destroys attempt 0's prompt,
        // resizes to 40960, and succeeds on attempt 1.
        let out = backend
            .export_hidden_states(prompt.clone(), &[0, -1], 7, CancelHandle::new())
            .await
            .unwrap();
        assert_eq!(out.seq_len, 4);
        assert_eq!(out.num_layers, 2);
        assert_eq!(out.hidden_size, 5120);
        assert_eq!(out.bf16_words.len(), 4 * 2 * 5120);
        assert_eq!(out.token_ids, vec![10, 20, 30, 40]);

        let state = unsafe { &*state_ptr };
        assert_eq!(state.prompts_created.load(Ordering::SeqCst), 2);
        assert_eq!(state.prompts_destroyed.load(Ordering::SeqCst), 1);
        assert_eq!(state.prompts_consumed.load(Ordering::SeqCst), 1);

        // Non-retryable error must destroy prompt without leak.
        state.force_hidden_error.store(1, Ordering::SeqCst);
        let err = backend
            .export_hidden_states(prompt, &[-1], 0, CancelHandle::new())
            .await
            .unwrap_err();
        assert!(matches!(err, BackendError::Cancelled(_)));
        assert_eq!(state.prompts_created.load(Ordering::SeqCst), 3);
        assert_eq!(state.prompts_destroyed.load(Ordering::SeqCst), 2);
        assert_eq!(state.prompts_consumed.load(Ordering::SeqCst), 1);
    }
}
