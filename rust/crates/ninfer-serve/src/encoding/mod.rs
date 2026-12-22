pub mod qwen4;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// One contiguous chunk of a rendered conversation (1:1 with `encoding_qwen4.EncodeSegment`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatProtocol {
    Qwen4Native,
    LegacyCppJinja,
}

impl ChatProtocol {
    pub fn from_description(desc: &serde_json::Value) -> Self {
        if desc.get("chat_protocol").and_then(|v| v.as_str()) == Some("encoding_qwen4") {
            return Self::Qwen4Native;
        }
        if desc.get("architecture").and_then(|v| v.as_str())
            == Some("Qwen4MoeForConditionalGeneration")
        {
            return Self::Qwen4Native;
        }
        Self::LegacyCppJinja
    }
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum EncodingError {
    #[error("conflicting thinking settings: enable_thinking={enable_thinking:?}, reasoning_effort={reasoning_effort:?}")]
    ConflictingThinkingSettings {
        enable_thinking: Option<bool>,
        reasoning_effort: Option<String>,
    },
    #[error("unsupported reasoning_effort value: {0:?}")]
    UnsupportedReasoningEffort(String),
    #[error("unsupported message role: {0:?}")]
    UnsupportedRole(String),
    #[error("unsupported content part type: {0:?}")]
    UnsupportedContentPart(String),
    #[error("unsupported tool spec: {0}")]
    UnsupportedToolSpec(String),
    #[error("invalid tool arguments: {0}")]
    InvalidToolArguments(String),
    #[error("incomplete assistant block: {0}")]
    IncompleteAssistantBlock(String),
    #[error("invalid tool-call markup: {0}")]
    InvalidToolCallMarkup(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
}

impl EncodingError {
    /// Suggested HTTP status code matching `fork/workstation` OpenAI/Anthropic error mapping.
    pub fn http_status(&self) -> u16 {
        match self {
            Self::Tokenizer(_) => 500,
            _ => 400,
        }
    }
}

/// Minimal tokenizer contract matching `encoding_qwen4.TokenizerProtocol`.
pub trait SegmentTokenizer {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, EncodingError>;
    fn decode(&self, token_ids: &[i32]) -> Result<String, EncodingError>;
}

/// Bridges any `ninfer_capi::InferenceBackend` (real `ninfer_engine.dll` or `MockBackend`)
/// into `SegmentTokenizer` for `Qwen4ChatEncoder::to_tokens` / `parse_assistant_response_ids`.
pub struct BackendSegmentTokenizer<'a, B: ninfer_capi::InferenceBackend + ?Sized>(pub &'a B);

impl<B: ninfer_capi::InferenceBackend + ?Sized> SegmentTokenizer for BackendSegmentTokenizer<'_, B> {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, EncodingError> {
        self.0
            .tokenize_text(text, allow_special)
            .map_err(|e| EncodingError::Tokenizer(e.to_string()))
    }

    fn decode(&self, token_ids: &[i32]) -> Result<String, EncodingError> {
        let mut bytes = Vec::new();
        for &id in token_ids {
            bytes.extend(
                self.0
                    .token_bytes(id)
                    .map_err(|e| EncodingError::Tokenizer(e.to_string()))?,
            );
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}
