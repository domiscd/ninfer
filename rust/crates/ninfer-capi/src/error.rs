use crate::raw;
use std::ffi::CStr;
use thiserror::Error;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RequestErrorKind {
    None,
    ConflictingPromptOptions,
    UnsupportedPromptContinuation,
    UnsupportedOutputCombination,
    InvalidToolConstraint,
    InvalidToolOutput,
    InvalidGrammar,
    InvalidChoice,
    InvalidRegex,
    InvalidJsonSchema,
    UnsupportedJsonSchema,
    UnsatisfiableJsonSchema,
    ConstraintDeadEnd,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
}

impl RequestErrorKind {
    pub fn from_raw(code: u32) -> Self {
        match code {
            raw::NINFER_REQ_ERR_CONFLICTING_PROMPT_OPTIONS => Self::ConflictingPromptOptions,
            raw::NINFER_REQ_ERR_UNSUPPORTED_PROMPT_CONTINUATION => Self::UnsupportedPromptContinuation,
            raw::NINFER_REQ_ERR_UNSUPPORTED_OUTPUT_COMBINATION => Self::UnsupportedOutputCombination,
            raw::NINFER_REQ_ERR_INVALID_TOOL_CONSTRAINT => Self::InvalidToolConstraint,
            raw::NINFER_REQ_ERR_INVALID_TOOL_OUTPUT => Self::InvalidToolOutput,
            raw::NINFER_REQ_ERR_INVALID_GRAMMAR => Self::InvalidGrammar,
            raw::NINFER_REQ_ERR_INVALID_CHOICE => Self::InvalidChoice,
            raw::NINFER_REQ_ERR_INVALID_REGEX => Self::InvalidRegex,
            raw::NINFER_REQ_ERR_INVALID_JSON_SCHEMA => Self::InvalidJsonSchema,
            raw::NINFER_REQ_ERR_UNSUPPORTED_JSON_SCHEMA => Self::UnsupportedJsonSchema,
            raw::NINFER_REQ_ERR_UNSATISFIABLE_JSON_SCHEMA => Self::UnsatisfiableJsonSchema,
            raw::NINFER_REQ_ERR_CONSTRAINT_DEAD_END => Self::ConstraintDeadEnd,
            raw::NINFER_REQ_ERR_CONTEXT_LENGTH_EXCEEDED => Self::ContextLengthExceeded,
            raw::NINFER_REQ_ERR_THINKING_BUDGET_CAPACITY_INSUFF => Self::ThinkingBudgetCapacityInsufficient,
            raw::NINFER_REQ_ERR_MEDIA_BUDGET_EXCEEDED => Self::MediaBudgetExceeded,
            raw::NINFER_REQ_ERR_INVALID_MEDIA => Self::InvalidMedia,
            raw::NINFER_REQ_ERR_OVERLOADED => Self::Overloaded,
            raw::NINFER_REQ_ERR_QUEUE_TIMEOUT => Self::QueueTimeout,
            raw::NINFER_REQ_ERR_CANCELLED => Self::Cancelled,
            raw::NINFER_REQ_ERR_UNAVAILABLE => Self::Unavailable,
            _ => Self::None,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ErrorSource {
    OutputConstraint,
    Tools,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum BackendError {
    #[error("DLL load error: {0}")]
    LibraryLoad(String),
    #[error("ABI version mismatch: expected major {expected_major}, got {actual:#x}")]
    AbiMismatch { expected_major: u32, actual: u32 },
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("request error ({kind:?}, HTTP {http_status}): {message}")]
    Request {
        kind: RequestErrorKind,
        error_source: ErrorSource,
        http_status: u16,
        message: String,
        pointer: Option<String>,
    },
    #[error("out of memory: {0}")]
    OutOfMemory(String),
    #[error("desktop reserve breached: {0}")]
    DesktopReserve(String),
    #[error("CUDA error: {0}")]
    Cuda(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("buffer too small (required: {required}): {message}")]
    BufferTooSmall { required: usize, message: String },
    #[error("engine unavailable: {0}")]
    Unavailable(String),
    #[error("cancelled: {0}")]
    Cancelled(String),
    #[error("unsupported: {0}")]
    Unsupported(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl BackendError {
    pub fn http_status(&self) -> u16 {
        match self {
            Self::InvalidArgument(_) => 400,
            Self::Request { http_status, .. } => *http_status,
            Self::OutOfMemory(_) | Self::DesktopReserve(_) | Self::Unavailable(_) => 503,
            Self::Cancelled(_) => 499,
            Self::Unsupported(_) => 501,
            _ => 500,
        }
    }

    /// Converts a populated `NinferError` into a `BackendError` without freeing `err`
    /// (caller must call `ninfer_error_clear` via the loaded DLL vtable).
    pub unsafe fn from_c_error(status: i32, err: &raw::NinferError) -> Self {
        let message = if err.message.is_null() {
            String::new()
        } else {
            CStr::from_ptr(err.message).to_string_lossy().into_owned()
        };
        let pointer = if err.pointer.is_null() {
            None
        } else {
            let s = CStr::from_ptr(err.pointer).to_string_lossy().into_owned();
            if s.is_empty() { None } else { Some(s) }
        };
        match status {
            raw::NINFER_ERR_INVALID_ARGUMENT => Self::InvalidArgument(message),
            raw::NINFER_ERR_ABI_MISMATCH => Self::AbiMismatch {
                expected_major: raw::NINFER_CAPI_ABI_MAJOR,
                actual: 0,
            },
            raw::NINFER_ERR_REQUEST => Self::Request {
                kind: RequestErrorKind::from_raw(err.request_kind),
                error_source: if err.source == 1 {
                    ErrorSource::Tools
                } else {
                    ErrorSource::OutputConstraint
                },
                http_status: if err.http_status > 0 { err.http_status as u16 } else { 400 },
                message,
                pointer,
            },
            raw::NINFER_ERR_OUT_OF_MEMORY => Self::OutOfMemory(message),
            raw::NINFER_ERR_DESKTOP_RESERVE => Self::DesktopReserve(message),
            raw::NINFER_ERR_CUDA => Self::Cuda(message),
            raw::NINFER_ERR_IO => Self::Io(message),
            raw::NINFER_ERR_BUFFER_TOO_SMALL => Self::BufferTooSmall { required: 0, message },
            raw::NINFER_ERR_UNAVAILABLE => Self::Unavailable(message),
            raw::NINFER_ERR_CANCELLED => Self::Cancelled(message),
            raw::NINFER_ERR_UNSUPPORTED => Self::Unsupported(message),
            _ => Self::Internal(message),
        }
    }
}
