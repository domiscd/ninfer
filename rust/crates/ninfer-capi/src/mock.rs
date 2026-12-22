//! Deterministic GPU-free `MockBackend` + `MockBackendFactory` for millisecond `cargo test`.

use crate::backend::*;
use crate::error::BackendError;
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct ScriptedStreamItem {
    pub message: StreamMessage,
    pub delay_ms: u64,
}

#[derive(Debug, Clone)]
pub struct MockConfig {
    pub architecture: String,
    pub model_name: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub num_layers: u32,
    pub scripted_stream: Vec<ScriptedStreamItem>,
    pub scripted_content: String,
    pub scripted_reasoning: String,
    pub scripted_tool_calls: Vec<GeneratedToolCall>,
    pub fail_next_generate: Option<BackendError>,
    pub token_map: HashMap<String, i32>,
}

impl Default for MockConfig {
    fn default() -> Self {
        let mut token_map = HashMap::new();
        token_map.insert("Yes".into(), 9454);
        token_map.insert("No".into(), 2753);
        token_map.insert("A".into(), 32);
        token_map.insert("B".into(), 33);
        token_map.insert("C".into(), 34);
        token_map.insert("D".into(), 35);
        Self {
            architecture: "Qwen4MoeForConditionalGeneration".into(),
            model_name: "qwen4-35b-a3b-mock".into(),
            vocab_size: 248_320,
            hidden_size: 2048,
            num_layers: 40,
            scripted_stream: vec![
                ScriptedStreamItem {
                    message: StreamMessage::ReasoningDelta("thinking...".into()),
                    delay_ms: 0,
                },
                ScriptedStreamItem {
                    message: StreamMessage::ContentDelta("hello ".into()),
                    delay_ms: 0,
                },
                ScriptedStreamItem {
                    message: StreamMessage::ContentDelta("world".into()),
                    delay_ms: 0,
                },
            ],
            scripted_content: "hello world".into(),
            scripted_reasoning: "thinking...".into(),
            scripted_tool_calls: Vec::new(),
            fail_next_generate: None,
            token_map,
        }
    }
}

pub struct MockBackend {
    cfg: Mutex<MockConfig>,
    available: AtomicBool,
    next_prompt_id: AtomicU64,
    pub last_candidate_mode: Mutex<Option<CandidateScoreMode>>,
    pub generated_calls: AtomicU64,
}

impl MockBackend {
    pub fn new(cfg: MockConfig) -> Self {
        Self {
            cfg: Mutex::new(cfg),
            available: AtomicBool::new(true),
            next_prompt_id: AtomicU64::new(1),
            last_candidate_mode: Mutex::new(None),
            generated_calls: AtomicU64::new(0),
        }
    }

    pub fn set_next_error(&self, err: Option<BackendError>) {
        self.cfg.lock().unwrap().fail_next_generate = err;
    }

    pub fn set_stream(&self, items: Vec<ScriptedStreamItem>) {
        self.cfg.lock().unwrap().scripted_stream = items;
    }
}

#[async_trait]
impl InferenceBackend for MockBackend {
    fn is_available(&self) -> bool {
        self.available.load(Ordering::Acquire)
    }

    fn vocab_size(&self) -> u32 {
        self.cfg.lock().unwrap().vocab_size
    }

    fn hidden_size(&self) -> u32 {
        self.cfg.lock().unwrap().hidden_size
    }

    fn num_layers(&self) -> u32 {
        self.cfg.lock().unwrap().num_layers
    }

    fn description_json(&self) -> Result<serde_json::Value, BackendError> {
        let cfg = self.cfg.lock().unwrap();
        Ok(serde_json::json!({
            "architecture": cfg.architecture,
            "model_name": cfg.model_name,
            "chat_protocol": "encoding_qwen4",
            "vocab_size": cfg.vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_layers": cfg.num_layers,
        }))
    }

    fn tokenize_text(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, BackendError> {
        let cfg = self.cfg.lock().unwrap();
        if let Some(&id) = cfg.token_map.get(text) {
            return Ok(vec![id]);
        }
        // Deterministic UTF-8 byte fallback; distinguishes allow_special=true on "<think>".
        if allow_special && text == "<think>" {
            return Ok(vec![248_068]);
        }
        if allow_special && text == "</think>" {
            return Ok(vec![248_069]);
        }
        Ok(text.bytes().map(|b| 1000 + b as i32).collect())
    }

    fn token_bytes(&self, token_id: i32) -> Result<Vec<u8>, BackendError> {
        let cfg = self.cfg.lock().unwrap();
        for (k, &v) in &cfg.token_map {
            if v == token_id {
                return Ok(k.as_bytes().to_vec());
            }
        }
        if (1000..1256).contains(&token_id) {
            return Ok(vec![(token_id - 1000) as u8]);
        }
        Ok(format!("<tok:{token_id}>").into_bytes())
    }

    async fn warmup(&self) -> Result<(), BackendError> {
        Ok(())
    }

    fn request_stop(&self) {
        self.available.store(false, Ordering::Release);
    }

    async fn prepare_prompt(
        &self,
        spec: PromptSpec,
        cancel: CancelHandle,
    ) -> Result<PreparedPrompt, BackendError> {
        if cancel.is_cancelled() {
            return Err(BackendError::Cancelled("cancelled during prepare".into()));
        }
        let id = self.next_prompt_id.fetch_add(1, Ordering::Relaxed);
        match spec {
            PromptSpec::Tokens { tokens, starts_in_reasoning, thinking_enabled, .. } => {
                Ok(PreparedPrompt {
                    id,
                    summary: PromptSummary {
                        prompt_tokens: tokens.len() as u32,
                        starts_in_reasoning,
                        thinking_enabled,
                        ..Default::default()
                    },
                    tokens,
                })
            }
            PromptSpec::ChatJson(v) => {
                let text = v.to_string();
                let tokens = self.tokenize_text(&text, false)?;
                Ok(PreparedPrompt {
                    id,
                    summary: PromptSummary {
                        prompt_tokens: tokens.len() as u32,
                        ..Default::default()
                    },
                    tokens,
                })
            }
        }
    }

    async fn generate(
        &self,
        prompt: PreparedPrompt,
        _options: RequestOptions,
        stream_tx: Option<mpsc::Sender<StreamMessage>>,
        cancel: CancelHandle,
    ) -> Result<GenerationOutcome, BackendError> {
        self.generated_calls.fetch_add(1, Ordering::Relaxed);
        let (err_opt, items, content, reasoning, tool_calls) = {
            let mut cfg = self.cfg.lock().unwrap();
            (
                cfg.fail_next_generate.take(),
                cfg.scripted_stream.clone(),
                cfg.scripted_content.clone(),
                cfg.scripted_reasoning.clone(),
                cfg.scripted_tool_calls.clone(),
            )
        };
        if let Some(err) = err_opt {
            return Err(err);
        }
        if cancel.is_cancelled() {
            return Ok(GenerationOutcome {
                prompt: prompt.summary,
                content: String::new(),
                reasoning: String::new(),
                generated_token_ids: Vec::new(),
                tool_calls: Vec::new(),
                token_logprobs: Vec::new(),
                prompt_logprobs: Vec::new(),
                reasoning_tokens: 0,
                finish_reason: FinishReason::Cancelled,
                matched_stop_string: None,
                stats_json: serde_json::json!({"cancelled": true}),
            });
        }

        if let Some(tx) = stream_tx {
            let _ = tx
                .send(StreamMessage::Start {
                    prompt: prompt.summary.clone(),
                    reused_prompt_tokens: 0,
                })
                .await;
            let mut streamed_content = String::new();
            let mut streamed_reasoning = String::new();
            for item in items {
                if item.delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(item.delay_ms)).await;
                }
                if cancel.is_cancelled() {
                    return Ok(GenerationOutcome {
                        prompt: prompt.summary,
                        content: streamed_content,
                        reasoning: streamed_reasoning,
                        generated_token_ids: vec![1, 2],
                        tool_calls: Vec::new(),
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        reasoning_tokens: 1,
                        finish_reason: FinishReason::Cancelled,
                        matched_stop_string: None,
                        stats_json: serde_json::json!({"cancelled_mid_stream": true}),
                    });
                }
                match &item.message {
                    StreamMessage::ContentDelta(s) => streamed_content.push_str(s),
                    StreamMessage::ReasoningDelta(s) => streamed_reasoning.push_str(s),
                    _ => {}
                }
                if tx.send(item.message).await.is_err() {
                    cancel.cancel();
                    return Ok(GenerationOutcome {
                        prompt: prompt.summary,
                        content: streamed_content,
                        reasoning: streamed_reasoning,
                        generated_token_ids: Vec::new(),
                        tool_calls: Vec::new(),
                        token_logprobs: Vec::new(),
                        prompt_logprobs: Vec::new(),
                        reasoning_tokens: 0,
                        finish_reason: FinishReason::Cancelled,
                        matched_stop_string: None,
                        stats_json: serde_json::json!({"receiver_dropped": true}),
                    });
                }
            }
        }

        Ok(GenerationOutcome {
            prompt: prompt.summary,
            content,
            reasoning,
            generated_token_ids: vec![101, 102, 248_046],
            tool_calls,
            token_logprobs: Vec::new(),
            prompt_logprobs: Vec::new(),
            reasoning_tokens: 3,
            finish_reason: FinishReason::StopToken,
            matched_stop_string: None,
            stats_json: serde_json::json!({"mock": true}),
        })
    }

    async fn score_tokens(
        &self,
        tokens: &[i32],
        opts: CausalScoreOptions,
    ) -> Result<CausalScores, BackendError> {
        if tokens.len() < 2 || opts.first_target as usize >= tokens.len() {
            return Err(BackendError::InvalidArgument("invalid score_tokens range".into()));
        }
        let n = tokens.len() - opts.first_target as usize;
        let hidden_size = self.hidden_size();
        let target_logprobs = (0..n).map(|i| -0.5 - (i as f32) * 0.01).collect();
        let reference_logprobs = (0..n * opts.reference_count as usize)
            .map(|i| -1.0 - (i as f32) * 0.05)
            .collect();
        let argmax_tokens = if opts.reference_count > 0 {
            tokens[opts.first_target as usize..].to_vec()
        } else {
            Vec::new()
        };
        let argmax_logprobs = if opts.reference_count > 0 {
            vec![-0.25; n]
        } else {
            Vec::new()
        };
        let hidden_rows_bf16 = if opts.capture_hidden_rows {
            vec![0x3F80u16; n * hidden_size as usize] // BF16 1.0
        } else {
            Vec::new()
        };
        Ok(CausalScores {
            target_logprobs,
            reference_logprobs,
            argmax_tokens,
            argmax_logprobs,
            hidden_size: if opts.capture_hidden_rows { hidden_size } else { 0 },
            hidden_rows_bf16,
        })
    }

    async fn score_candidates(
        &self,
        req: CandidateScoreRequest,
        cancel: CancelHandle,
    ) -> Result<Vec<CandidateBranchResult>, BackendError> {
        if cancel.is_cancelled() {
            return Err(BackendError::Cancelled("cancelled score_candidates".into()));
        }
        *self.last_candidate_mode.lock().unwrap() = Some(req.mode);
        let prefix_len = req.shared_prefix_tokens.len() as u32;
        let mut results = Vec::with_capacity(req.branches.len());
        for (idx, b) in req.branches.iter().enumerate() {
            if req.mode == CandidateScoreMode::RelativeOnly && b.top_k > 0 {
                return Err(BackendError::InvalidArgument(
                    "top_k requires FullVocab mode, not RelativeOnly".into(),
                ));
            }
            let raw_scores: Vec<f32> = b
                .candidate_token_ids
                .iter()
                .enumerate()
                .map(|(k, _)| -0.2 * (k as f32 + 1.0))
                .collect();
            let max_s = raw_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = raw_scores.iter().map(|s| (s - max_s).exp()).sum();
            let log_z = max_s + sum_exp.ln();
            let candidates = b
                .candidate_token_ids
                .iter()
                .zip(raw_scores.iter())
                .map(|(&tok, &raw)| TokenLogprob {
                    token: tok,
                    logprob: raw - log_z,
                    raw_logprob: if req.mode == CandidateScoreMode::FullVocab {
                        raw - 2.0
                    } else {
                        raw
                    },
                })
                .collect();
            results.push(CandidateBranchResult {
                prompt_tokens: prefix_len + b.suffix_tokens.len() as u32,
                reused_prompt_tokens: if idx == 0 { 0 } else { prefix_len },
                vision_tokens: 0,
                candidates,
                top: if b.top_k > 0 {
                    (0..b.top_k)
                        .map(|k| TokenLogprob { token: k as i32, logprob: -0.5, raw_logprob: -0.5 })
                        .collect()
                } else {
                    Vec::new()
                },
                prompt_pos_sampled: b
                    .prompt_positions
                    .iter()
                    .map(|&p| TokenLogprob { token: p as i32, logprob: -0.3, raw_logprob: -0.3 })
                    .collect(),
            });
        }
        Ok(results)
    }

    async fn export_hidden_states(
        &self,
        prompt: PreparedPrompt,
        layers: &[i32],
        _route_tag: u64,
        cancel: CancelHandle,
    ) -> Result<HiddenStatesOutput, BackendError> {
        if cancel.is_cancelled() {
            return Err(BackendError::Cancelled("cancelled hidden states".into()));
        }
        if layers.len() > crate::raw::NINFER_MAX_HIDDEN_TAP_LAYERS {
            return Err(BackendError::InvalidArgument("too many hidden state layers".into()));
        }
        let seq_len = prompt.tokens.len() as u32;
        let num_layers = layers.len().max(1) as u32;
        let hidden_size = self.hidden_size();
        let total_words = (seq_len as usize) * (num_layers as usize) * (hidden_size as usize);
        Ok(HiddenStatesOutput {
            seq_len,
            num_layers,
            hidden_size,
            bf16_words: vec![0x3F80u16; total_words],
            token_ids: prompt.tokens,
            token_types: vec![0u8; seq_len as usize],
            prefill_seconds: 0.004,
            vision_seconds: 0.0,
        })
    }

    async fn snapshot_json(
        &self,
        include_requests: bool,
        _non_blocking: bool,
    ) -> Result<Option<serde_json::Value>, BackendError> {
        Ok(Some(serde_json::json!({
            "status": "ready",
            "include_requests": include_requests,
            "generated_calls": self.generated_calls.load(Ordering::Relaxed),
        })))
    }

    async fn quiesce(&self, _hold_ms: u64) -> Result<QuiesceReport, BackendError> {
        Ok(QuiesceReport { drain_ns: 1000, work_ns: 5000, requests_held: 0 })
    }
}

pub struct MockBackendFactory {
    pub cfg: MockConfig,
    pub load_delay_ms: u64,
    pub fail_loads: AtomicBool,
    pub load_count: AtomicU64,
    pub reclaim_count: AtomicU64,
}

impl MockBackendFactory {
    pub fn new(cfg: MockConfig) -> Self {
        Self {
            cfg,
            load_delay_ms: 0,
            fail_loads: AtomicBool::new(false),
            load_count: AtomicU64::new(0),
            reclaim_count: AtomicU64::new(0),
        }
    }
}

#[async_trait]
impl BackendFactory for MockBackendFactory {
    type Backend = MockBackend;

    async fn load(&self, _cause: LoadCause) -> Result<Arc<MockBackend>, BackendError> {
        if self.load_delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.load_delay_ms)).await;
        }
        self.load_count.fetch_add(1, Ordering::SeqCst);
        if self.fail_loads.load(Ordering::Acquire) {
            return Err(BackendError::OutOfMemory("simulated VRAM OOM".into()));
        }
        Ok(Arc::new(MockBackend::new(self.cfg.clone())))
    }

    async fn post_unload_reclaim(&self) -> Result<(), BackendError> {
        self.reclaim_count.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn device_memory_json(&self) -> Result<serde_json::Value, BackendError> {
        Ok(serde_json::json!({
            "source": "nvml",
            "total_bytes": 96u64 << 30,
            "free_bytes": 42u64 << 30,
        }))
    }
}
