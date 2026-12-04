//! Dynamic loader for `ninfer_engine.dll` (Windows) / `libninfer_engine.so` (Linux).
//!
//! Safety invariants:
//! - On Windows, loads with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`
//!   so co-located CUDA / LGPL FFmpeg / hwloc / jpeg DLLs resolve without `ERROR_MOD_NOT_FOUND`.
//! - Pins the loaded module for the entire process lifetime (`Box::leak`) — NEVER calls
//!   `FreeLibrary` on a CUDA DLL during idle unload (avoids `__cudaUnregisterFatBinary` corruption).
//! - Verifies `ninfer_capi_abi_version()` major equality & `>= minor` before exposing symbols.

use crate::error::BackendError;
use crate::raw::*;
use libloading::Library;
use std::ffi::c_void;
use std::path::Path;

macro_rules! load_sym {
    ($lib:expr, $name:literal, $ty:ty) => {{
        let sym: libloading::Symbol<'static, $ty> = $lib
            .get(concat!($name, "\0").as_bytes())
            .map_err(|e| BackendError::LibraryLoad(format!("missing symbol {}: {e}", $name)))?;
        *sym
    }};
}

#[derive(Clone)]
pub struct CapiVtable {
    pub abi_version: unsafe extern "C" fn() -> u32,
    pub error_clear: unsafe extern "C" fn(*mut NinferError),
    pub buffer_free: unsafe extern "C" fn(*mut NinferOwnedBuffer),
    pub pinned_alloc: unsafe extern "C" fn(usize, *mut *mut c_void, *mut NinferError) -> i32,
    pub pinned_free: unsafe extern "C" fn(*mut c_void),
    pub cancel_token_create: unsafe extern "C" fn() -> *mut NinferCancelToken,
    pub cancel_token_cancel: unsafe extern "C" fn(*mut NinferCancelToken),
    pub cancel_token_is_cancelled: unsafe extern "C" fn(*const NinferCancelToken) -> u8,
    pub cancel_token_destroy: unsafe extern "C" fn(*mut NinferCancelToken),

    pub engine_options_default: unsafe extern "C" fn(*mut NinferEngineOptions),
    pub engine_create:
        unsafe extern "C" fn(*const NinferEngineOptions, *mut *mut NinferEngine, *mut NinferError) -> i32,
    pub engine_warmup: unsafe extern "C" fn(*mut NinferEngine, *mut NinferError) -> i32,
    pub engine_is_available: unsafe extern "C" fn(*const NinferEngine) -> u8,
    pub engine_request_stop: unsafe extern "C" fn(*mut NinferEngine),
    pub engine_destroy: unsafe extern "C" fn(*mut NinferEngine),
    pub runtime_reclaim_device_cache: unsafe extern "C" fn(i32, *mut NinferError) -> i32,
    pub engine_quiesce: unsafe extern "C" fn(
        *mut NinferEngine,
        NinferQuiesceWorkFn,
        *mut c_void,
        *mut NinferQuiesceReport,
        *mut NinferError,
    ) -> i32,
    pub set_desktop_reserve_floor: unsafe extern "C" fn(u64),
    pub get_desktop_reserve_floor: unsafe extern "C" fn() -> u64,
    pub device_memory_json:
        unsafe extern "C" fn(i32, *mut NinferOwnedBuffer, *mut NinferError) -> i32,

    pub engine_vocab_size: unsafe extern "C" fn(*const NinferEngine) -> u32,
    pub engine_hidden_size: unsafe extern "C" fn(*const NinferEngine) -> u32,
    pub engine_num_layers: unsafe extern "C" fn(*const NinferEngine) -> u32,
    pub engine_sampling_defaults: unsafe extern "C" fn(
        *const NinferEngine,
        *mut NinferModelSamplingDefaults,
        *mut NinferError,
    ) -> i32,
    pub engine_prompt_capabilities: unsafe extern "C" fn(
        *const NinferEngine,
        *mut NinferPromptCapabilities,
        *mut NinferError,
    ) -> i32,
    pub engine_chat_template_source:
        unsafe extern "C" fn(*const NinferEngine, *mut NinferOwnedBuffer, *mut NinferError) -> i32,
    pub engine_description_json:
        unsafe extern "C" fn(*const NinferEngine, *mut NinferOwnedBuffer, *mut NinferError) -> i32,
    pub engine_startup_report_json:
        unsafe extern "C" fn(*const NinferEngine, *mut NinferOwnedBuffer, *mut NinferError) -> i32,
    pub engine_options_json:
        unsafe extern "C" fn(*const NinferEngine, *mut NinferOwnedBuffer, *mut NinferError) -> i32,
    pub engine_tokenize_text: unsafe extern "C" fn(
        *const NinferEngine,
        NinferStrView,
        u8,
        *mut NinferTokenId,
        usize,
        *mut usize,
        *mut NinferError,
    ) -> i32,
    pub engine_token_bytes: unsafe extern "C" fn(
        *const NinferEngine,
        NinferTokenId,
        *mut u8,
        usize,
        *mut usize,
        *mut NinferError,
    ) -> i32,

    pub prompt_prepare_chat: unsafe extern "C" fn(
        *const NinferEngine,
        *const NinferPromptInput,
        u64,
        *const NinferCancelToken,
        *mut *mut NinferPrompt,
        *mut NinferError,
    ) -> i32,
    pub prompt_prepare_tokens: unsafe extern "C" fn(
        *const NinferEngine,
        *const NinferTokenId,
        usize,
        *const NinferTokenPromptMeta,
        *mut *mut NinferPrompt,
        *mut NinferError,
    ) -> i32,
    pub prompt_prepare_segments: unsafe extern "C" fn(
        *const NinferEngine,
        *const NinferPromptSegment,
        usize,
        *const NinferTokenPromptMeta,
        u64,
        *const NinferCancelToken,
        *mut *mut NinferPrompt,
        *mut NinferError,
    ) -> i32,
    pub engine_count_tokens: unsafe extern "C" fn(
        *const NinferEngine,
        *const NinferPromptInput,
        u64,
        *const NinferCancelToken,
        *mut u32,
        *mut NinferError,
    ) -> i32,
    pub prompt_summary: unsafe extern "C" fn(*const NinferPrompt, *mut NinferPromptSummary),
    pub prompt_prep_stats: unsafe extern "C" fn(*const NinferPrompt, *mut NinferPromptPrepStats),
    pub prompt_destroy: unsafe extern "C" fn(*mut NinferPrompt),

    pub request_options_default: unsafe extern "C" fn(*mut NinferRequestOptions),
    pub engine_submit: unsafe extern "C" fn(
        *mut NinferEngine,
        *mut NinferPrompt,
        *const NinferRequestOptions,
        *const NinferObservationCallbacks,
        *mut *mut NinferRequest,
        *mut NinferError,
    ) -> i32,
    pub request_id: unsafe extern "C" fn(*const NinferRequest) -> u64,
    pub request_resolved_sampling:
        unsafe extern "C" fn(*const NinferRequest, *mut NinferResolvedSampling),
    pub request_wait_for_admission:
        unsafe extern "C" fn(*mut NinferRequest, *const NinferCancelToken, *mut NinferError) -> i32,
    pub request_wait: unsafe extern "C" fn(
        *mut NinferRequest,
        *const NinferStreamCallbacks,
        *const NinferCancelToken,
        *mut *mut NinferGenerationResult,
        *mut NinferError,
    ) -> i32,
    pub request_destroy: unsafe extern "C" fn(*mut NinferRequest),
    pub generation_result_view:
        unsafe extern "C" fn(*const NinferGenerationResult, *mut NinferGenerationResultView),
    pub generation_result_destroy: unsafe extern "C" fn(*mut NinferGenerationResult),

    pub engine_score_tokens: unsafe extern "C" fn(
        *mut NinferEngine,
        *const NinferTokenId,
        usize,
        *const NinferCausalScoreOptions,
        *mut *mut NinferCausalScores,
        *mut NinferError,
    ) -> i32,
    pub causal_scores_view:
        unsafe extern "C" fn(*const NinferCausalScores, *mut NinferCausalScoresView),
    pub causal_scores_destroy: unsafe extern "C" fn(*mut NinferCausalScores),

    pub engine_score_candidates: unsafe extern "C" fn(
        *mut NinferEngine,
        *const NinferCandidateScoreRequest,
        *const NinferCancelToken,
        *mut *mut NinferCandidateScores,
        *mut NinferError,
    ) -> i32,
    pub candidate_scores_count: unsafe extern "C" fn(*const NinferCandidateScores) -> usize,
    pub candidate_scores_branch: unsafe extern "C" fn(
        *const NinferCandidateScores,
        usize,
        *mut NinferCandidateBranchResultView,
    ),
    pub candidate_scores_destroy: unsafe extern "C" fn(*mut NinferCandidateScores),

    pub engine_export_hidden_states: unsafe extern "C" fn(
        *mut NinferEngine,
        *mut NinferPrompt,
        *const NinferHiddenStatesRequest,
        *const NinferCancelToken,
        *mut NinferHiddenStatesMeta,
        *mut NinferError,
    ) -> i32,

    pub engine_snapshot_json:
        unsafe extern "C" fn(*const NinferEngine, u32, *mut NinferOwnedBuffer, *mut NinferError) -> i32,
    pub engine_begin_measurement:
        unsafe extern "C" fn(*mut NinferEngine, u8, *mut NinferOwnedBuffer, *mut NinferError) -> i32,
    pub engine_end_measurement:
        unsafe extern "C" fn(*mut NinferEngine, *mut NinferOwnedBuffer, *mut NinferError) -> i32,
    pub engine_reset_measurement_peaks: unsafe extern "C" fn(*mut NinferEngine, *mut NinferError) -> i32,
}

unsafe impl Send for CapiVtable {}
unsafe impl Sync for CapiVtable {}

impl CapiVtable {
    /// Dynamically loads and pins `ninfer_engine.dll` / `libninfer_engine.so` once for the
    /// lifetime of the process, verifying ABI compatibility.
    pub fn load(path: impl AsRef<Path>) -> Result<&'static Self, BackendError> {
        let path = path.as_ref();
        let lib: &'static Library = unsafe {
            #[cfg(windows)]
            let raw_lib = {
                // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR (0x0200) | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS (0x1000)
                const FLAGS: u32 = 0x0000_0200 | 0x0000_1000;
                libloading::os::windows::Library::load_with_flags(path, FLAGS)
                    .map(Library::from)
                    .map_err(|e| {
                        BackendError::LibraryLoad(format!("failed to load {}: {e}", path.display()))
                    })?
            };
            #[cfg(not(windows))]
            let raw_lib = Library::new(path).map_err(|e| {
                BackendError::LibraryLoad(format!("failed to load {}: {e}", path.display()))
            })?;

            // Pin the module handle for process lifetime so FreeLibrary never tears down
            // CUDA fatbin registrations during idle unload/reload cycles.
            Box::leak(Box::new(raw_lib))
        };

        unsafe {
            let abi_version = load_sym!(lib, "ninfer_capi_abi_version", unsafe extern "C" fn() -> u32);
            let actual = abi_version();
            let actual_major = (actual >> 16) & 0xFF;
            let actual_minor = (actual >> 8) & 0xFF;
            if actual_major != NINFER_CAPI_ABI_MAJOR || actual_minor < NINFER_CAPI_ABI_MINOR {
                return Err(BackendError::AbiMismatch {
                    expected_major: NINFER_CAPI_ABI_MAJOR,
                    actual,
                });
            }

            let vtable = Self {
                abi_version,
                error_clear: load_sym!(lib, "ninfer_error_clear", _),
                buffer_free: load_sym!(lib, "ninfer_buffer_free", _),
                pinned_alloc: load_sym!(lib, "ninfer_pinned_alloc", _),
                pinned_free: load_sym!(lib, "ninfer_pinned_free", _),
                cancel_token_create: load_sym!(lib, "ninfer_cancel_token_create", _),
                cancel_token_cancel: load_sym!(lib, "ninfer_cancel_token_cancel", _),
                cancel_token_is_cancelled: load_sym!(lib, "ninfer_cancel_token_is_cancelled", _),
                cancel_token_destroy: load_sym!(lib, "ninfer_cancel_token_destroy", _),
                engine_options_default: load_sym!(lib, "ninfer_engine_options_default", _),
                engine_create: load_sym!(lib, "ninfer_engine_create", _),
                engine_warmup: load_sym!(lib, "ninfer_engine_warmup", _),
                engine_is_available: load_sym!(lib, "ninfer_engine_is_available", _),
                engine_request_stop: load_sym!(lib, "ninfer_engine_request_stop", _),
                engine_destroy: load_sym!(lib, "ninfer_engine_destroy", _),
                runtime_reclaim_device_cache: load_sym!(lib, "ninfer_runtime_reclaim_device_cache", _),
                engine_quiesce: load_sym!(lib, "ninfer_engine_quiesce", _),
                set_desktop_reserve_floor: load_sym!(lib, "ninfer_set_desktop_reserve_floor", _),
                get_desktop_reserve_floor: load_sym!(lib, "ninfer_get_desktop_reserve_floor", _),
                device_memory_json: load_sym!(lib, "ninfer_device_memory_json", _),
                engine_vocab_size: load_sym!(lib, "ninfer_engine_vocab_size", _),
                engine_hidden_size: load_sym!(lib, "ninfer_engine_hidden_size", _),
                engine_num_layers: load_sym!(lib, "ninfer_engine_num_layers", _),
                engine_sampling_defaults: load_sym!(lib, "ninfer_engine_sampling_defaults", _),
                engine_prompt_capabilities: load_sym!(lib, "ninfer_engine_prompt_capabilities", _),
                engine_chat_template_source: load_sym!(lib, "ninfer_engine_chat_template_source", _),
                engine_description_json: load_sym!(lib, "ninfer_engine_description_json", _),
                engine_startup_report_json: load_sym!(lib, "ninfer_engine_startup_report_json", _),
                engine_options_json: load_sym!(lib, "ninfer_engine_options_json", _),
                engine_tokenize_text: load_sym!(lib, "ninfer_engine_tokenize_text", _),
                engine_token_bytes: load_sym!(lib, "ninfer_engine_token_bytes", _),
                prompt_prepare_chat: load_sym!(lib, "ninfer_prompt_prepare_chat", _),
                prompt_prepare_tokens: load_sym!(lib, "ninfer_prompt_prepare_tokens", _),
                prompt_prepare_segments: load_sym!(lib, "ninfer_prompt_prepare_segments", _),
                engine_count_tokens: load_sym!(lib, "ninfer_engine_count_tokens", _),
                prompt_summary: load_sym!(lib, "ninfer_prompt_summary", _),
                prompt_prep_stats: load_sym!(lib, "ninfer_prompt_prep_stats", _),
                prompt_destroy: load_sym!(lib, "ninfer_prompt_destroy", _),
                request_options_default: load_sym!(lib, "ninfer_request_options_default", _),
                engine_submit: load_sym!(lib, "ninfer_engine_submit", _),
                request_id: load_sym!(lib, "ninfer_request_id", _),
                request_resolved_sampling: load_sym!(lib, "ninfer_request_resolved_sampling", _),
                request_wait_for_admission: load_sym!(lib, "ninfer_request_wait_for_admission", _),
                request_wait: load_sym!(lib, "ninfer_request_wait", _),
                request_destroy: load_sym!(lib, "ninfer_request_destroy", _),
                generation_result_view: load_sym!(lib, "ninfer_generation_result_view", _),
                generation_result_destroy: load_sym!(lib, "ninfer_generation_result_destroy", _),
                engine_score_tokens: load_sym!(lib, "ninfer_engine_score_tokens", _),
                causal_scores_view: load_sym!(lib, "ninfer_causal_scores_view", _),
                causal_scores_destroy: load_sym!(lib, "ninfer_causal_scores_destroy", _),
                engine_score_candidates: load_sym!(lib, "ninfer_engine_score_candidates", _),
                candidate_scores_count: load_sym!(lib, "ninfer_candidate_scores_count", _),
                candidate_scores_branch: load_sym!(lib, "ninfer_candidate_scores_branch", _),
                candidate_scores_destroy: load_sym!(lib, "ninfer_candidate_scores_destroy", _),
                engine_export_hidden_states: load_sym!(lib, "ninfer_engine_export_hidden_states", _),
                engine_snapshot_json: load_sym!(lib, "ninfer_engine_snapshot_json", _),
                engine_begin_measurement: load_sym!(lib, "ninfer_engine_begin_measurement", _),
                engine_end_measurement: load_sym!(lib, "ninfer_engine_end_measurement", _),
                engine_reset_measurement_peaks: load_sym!(lib, "ninfer_engine_reset_measurement_peaks", _),
            };
            Ok(Box::leak(Box::new(vtable)))
        }
    }

    pub unsafe fn take_error(&self, status: i32, err: &mut NinferError) -> BackendError {
        let converted = BackendError::from_c_error(status, err);
        (self.error_clear)(err);
        converted
    }

    pub unsafe fn take_owned_string(&self, buf: &mut NinferOwnedBuffer) -> Option<String> {
        if buf.ptr.is_null() {
            return None;
        }
        let slice = std::slice::from_raw_parts(buf.ptr, buf.len);
        let out = String::from_utf8_lossy(slice).into_owned();
        (self.buffer_free)(buf);
        Some(out)
    }
}
