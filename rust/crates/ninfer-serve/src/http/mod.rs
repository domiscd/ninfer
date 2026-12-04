//! HTTP routes for the four scoring endpoints. Handlers validate the published
//! request shape, render the C++ question text, and call `InferenceBackend`.

mod prompts;

use crate::encoding::qwen4::{Qwen4ChatEncoder, Qwen4EncodeOptions};
use crate::encoding::{BackendSegmentTokenizer, SegmentTokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use ninfer_capi::{
    BackendError, CancelHandle, CandidateBranchSpec, CandidateScoreMode, CandidateScoreRequest,
    InferenceBackend,
};
use prompts::{
    choice_confidence, choice_label, choice_prompt, evaluation_state, expected_score, noul_prompt,
    probabilities, relevance, rerank_options, score_confidence, score_prompt, single_printable_ascii,
    softmax_temperature,
    RERANK_WEIGHTS,
};
use serde_json::{json, Map, Value};
use std::sync::Arc;

const MAX_QUESTIONS: usize = 256;
const MAX_SYSTEMONE_QUESTIONS: usize = 8192;
const MAX_HIDDEN_LAYERS: usize = 8;
const MAX_HIDDEN_CELLS: usize = 262_144;

#[derive(Clone)]
pub struct ServeConfig {
    pub model_id: String,
    pub aliases: Vec<String>,
    pub rerank_model_id: String,
    pub max_documents: usize,
    pub rerank_weights: [f64; 4],
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            model_id: "qwen4-35b-a3b".into(),
            aliases: Vec::new(),
            rerank_model_id: "ninfer-choice-rerank-v1".into(),
            max_documents: MAX_QUESTIONS,
            rerank_weights: RERANK_WEIGHTS,
        }
    }
}

pub struct ServeState<B: InferenceBackend> {
    pub backend: Arc<B>,
    pub config: Arc<ServeConfig>,
}

impl<B: InferenceBackend> Clone for ServeState<B> {
    fn clone(&self) -> Self {
        Self { backend: Arc::clone(&self.backend), config: Arc::clone(&self.config) }
    }
}

pub fn router<B>(state: ServeState<B>) -> Router
where
    B: InferenceBackend + 'static,
{
    Router::new()
        .route("/v1/rerank", post(rerank::<B>))
        .route("/v1/score", post(score::<B>))
        .route("/v1/hidden_states", post(hidden_states::<B>))
        .route("/v1/systemone", post(systemone::<B>))
        .route("/systemone", post(systemone::<B>))
        .with_state(state)
}

async fn rerank<B: InferenceBackend>(State(state): State<ServeState<B>>, body: Bytes) -> Response {
    let payload = match object_body(&body) {
        Ok(value) => value,
        Err(response) => return response,
    };
    if let Err(response) = check_rerank_model(&state.config, &payload) {
        return response;
    }
    let query = match required_string(&payload, "query") {
        Ok(query) if !query.is_empty() => query,
        _ => return openai(StatusCode::BAD_REQUEST, "query must be a nonempty string", "query", ""),
    };
    let documents = match rerank_documents(&payload, state.config.max_documents) {
        Ok(documents) => documents,
        Err(response) => return response,
    };
    let top_n = match top_n(&payload, documents.len()) {
        Ok(top_n) => top_n,
        Err(response) => return response,
    };
    let return_documents = match optional_bool(&payload, "return_documents", true) {
        Ok(value) => value,
        Err(response) => return response,
    };

    let options = rerank_options();
    let labels: Vec<String> = options.iter().map(|option| option.label.clone()).collect();
    let mut branches = Vec::with_capacity(documents.len());
    let mut prefixes = Vec::with_capacity(documents.len());
    for document in &documents {
        let messages = vec![
            json!({"role": "system", "content": evaluation_state(query)}),
            json!({"role": "user", "content": choice_prompt(&prompts::rerank_instructions(document), &options)}),
        ];
        let tokens = match render_tokens(state.backend.as_ref(), &messages) {
            Ok(tokens) => tokens,
            Err(response) => return response,
        };
        prefixes.push(tokens);
    }
    let shared = prefixes.first().cloned().unwrap_or_default();
    for (index, tokens) in prefixes.iter().enumerate() {
        let suffix = if index == 0 || tokens.starts_with(&shared) {
            tokens[shared.len().min(tokens.len())..].to_vec()
        } else {
            tokens.clone()
        };
        let prefix_for_branch = if suffix.as_slice() == tokens.as_slice() && index != 0 {
            Vec::new()
        } else if index == 0 {
            tokens.clone()
        } else {
            shared.clone()
        };
        let candidate_ids = match label_ids(state.backend.as_ref(), &labels) {
            Ok(ids) => ids,
            Err(response) => return response,
        };
        branches.push((prefix_for_branch, CandidateBranchSpec {
            suffix_tokens: if index == 0 { Vec::new() } else { suffix },
            candidate_token_ids: candidate_ids,
            prompt_positions: Vec::new(),
            top_k: 0,
            route_tag: index as u32,
        }));
    }
    // One shared prefix when every document prompt extends the first. Rerank publishes nothing.
    let same_prefix = branches.iter().all(|(prefix, _)| prefix == &shared);
    let request_branches = if same_prefix {
        branches.into_iter().map(|(_, branch)| branch).collect()
    } else {
        branches
            .into_iter()
            .map(|(prefix, mut branch)| {
                branch.suffix_tokens.splice(0..0, prefix);
                branch
            })
            .collect()
    };
    let scored = match state
        .backend
        .score_candidates(
            CandidateScoreRequest {
                shared_prefix_tokens: if same_prefix { shared } else { Vec::new() },
                branches: request_branches,
                mode: CandidateScoreMode::RelativeOnly,
                publish_prefix: false,
                read_only_cache: true,
                max_parallel_branches: 1,
            },
            CancelHandle::new(),
        )
        .await
    {
        Ok(scored) => scored,
        Err(error) => return backend_error(error),
    };
    if scored.len() != documents.len() {
        return openai(StatusCode::INTERNAL_SERVER_ERROR, "rerank branch count mismatch", "", "internal_error");
    }
    let mut hits: Vec<(usize, f64)> = scored
        .iter()
        .enumerate()
        .map(|(index, branch)| {
            let logprobs: Vec<f64> = branch.candidates.iter().map(|item| item.logprob as f64).collect();
            (index, relevance(&probabilities(&logprobs), state.config.rerank_weights))
        })
        .collect();
    hits.sort_by(|left, right| {
        right.1.partial_cmp(&left.1).unwrap_or(std::cmp::Ordering::Equal).then(left.0.cmp(&right.0))
    });
    hits.truncate(top_n);
    let mut billed = 0_i64;
    for (index, branch) in scored.iter().enumerate() {
        let fresh = if index == 0 {
            branch.prompt_tokens as i64
        } else {
            branch.prompt_tokens as i64 - branch.reused_prompt_tokens as i64
        };
        billed += fresh.max(0);
    }
    let results = hits
        .into_iter()
        .map(|(index, score)| {
            let mut result = json!({
                "index": index,
                "relevance_score": score,
            });
            if return_documents {
                result["document"] = json!({"text": documents[index]});
            }
            result
        })
        .collect::<Vec<_>>();
    Json(json!({
        "model": state.config.rerank_model_id,
        "results": results,
        "usage": {"total_tokens": billed},
    }))
    .into_response()
}

async fn score<B: InferenceBackend>(State(state): State<ServeState<B>>, body: Bytes) -> Response {
    let payload = match object_body(&body) {
        Ok(value) => value,
        Err(response) => return response,
    };
    if let Err(response) = check_served_model(&state.config, &payload, true) {
        return response;
    }
    let messages = match payload.get("messages").and_then(Value::as_array) {
        Some(messages) if !messages.is_empty() => messages.clone(),
        _ => return openai(StatusCode::BAD_REQUEST, "messages must be a nonempty array", "messages", ""),
    };
    let questions = match payload.get("questions").and_then(Value::as_array) {
        Some(questions) if (1..=MAX_QUESTIONS).contains(&questions.len()) => questions.clone(),
        _ => return openai(StatusCode::BAD_REQUEST, "questions must contain 1 to 256 items", "questions", ""),
    };
    let default_candidates = payload.get("candidates").cloned();
    let top_logprobs = match optional_u32(&payload, "top_logprobs", 0) {
        Ok(value) => value,
        Err(response) => return response,
    };
    let (prefix, _) = match render_messages(state.backend.as_ref(), &messages, false) {
        Ok(rendered) => rendered,
        Err(response) => return response,
    };
    let mut branches = Vec::new();
    let mut prepared = Vec::with_capacity(questions.len());
    for (index, question) in questions.iter().enumerate() {
        let param = format!("questions[{index}]");
        let Some(question) = question.as_object() else {
            return openai(StatusCode::BAD_REQUEST, "question must be an object", &param, "");
        };
        let content = match question.get("content").and_then(Value::as_str) {
            Some(content) if !content.is_empty() => content,
            _ => return openai(StatusCode::BAD_REQUEST, "each question needs a nonempty string content", &param, ""),
        };
        let raw_candidates = question.get("candidates").cloned().or(default_candidates.clone());
        let Some(raw_candidates) = raw_candidates.and_then(|value| value.as_array().cloned()) else {
            return openai(StatusCode::BAD_REQUEST, "candidates must be an array", &format!("{param}.candidates"), "");
        };
        if raw_candidates.is_empty() {
            return openai(StatusCode::BAD_REQUEST, "candidates must be nonempty", &format!("{param}.candidates"), "");
        }
        let mut parsed = Vec::with_capacity(raw_candidates.len());
        for (candidate_index, candidate) in raw_candidates.iter().enumerate() {
            match parse_candidate(candidate) {
                Ok(candidate) => parsed.push(candidate),
                Err(message) => {
                    return openai(StatusCode::BAD_REQUEST, &message, &format!("{param}.candidates[{candidate_index}]"), "")
                }
            }
        }
        let mut text_form = false;
        for candidate in &parsed {
            if let ScoreCandidate::Text(text) = candidate {
                let tokens = match state.backend.tokenize_text(text, false) {
                    Ok(tokens) => tokens,
                    Err(error) => return backend_error(error),
                };
                if tokens.len() != 1 {
                    text_form = true;
                }
            }
        }
        let id = question.get("id").and_then(Value::as_str).unwrap_or("").to_string();
        let mut question_messages = messages.clone();
        question_messages.push(json!({"role": "user", "content": content}));
        let branch_start = branches.len();
        if !text_form {
            let (full, _) = match render_messages(state.backend.as_ref(), &question_messages, true) {
                Ok(rendered) => rendered,
                Err(response) => return response,
            };
            let Some(suffix) = suffix_after(&prefix, &full) else {
                return openai(StatusCode::BAD_REQUEST, "question prompt does not extend the shared prefix", &param, "invalid_prompt");
            };
            let mut ids = Vec::with_capacity(parsed.len());
            let mut texts = Vec::with_capacity(parsed.len());
            for candidate in &parsed {
                match candidate {
                    ScoreCandidate::Token(id) => {
                        ids.push(*id);
                        texts.push(token_text(state.backend.as_ref(), *id));
                    }
                    ScoreCandidate::Text(text) => {
                        let tokens = match state.backend.tokenize_text(text, false) {
                            Ok(tokens) => tokens,
                            Err(error) => return backend_error(error),
                        };
                        let Some(id) = tokens.first().copied().filter(|_| tokens.len() == 1) else {
                            return openai(StatusCode::BAD_REQUEST, "candidate is not one token", &format!("{param}.candidates"), "");
                        };
                        ids.push(id);
                        texts.push(text.clone());
                    }
                }
            }
            branches.push(CandidateBranchSpec {
                suffix_tokens: suffix,
                candidate_token_ids: ids,
                prompt_positions: Vec::new(),
                top_k: top_logprobs,
                route_tag: index as u32,
            });
            prepared.push(PreparedScore { id, text_form: false, texts, branch_start, branch_count: 1, positions: Vec::new() });
        } else {
            if question.get("response_format").is_some() {
                return openai(StatusCode::BAD_REQUEST, "response_format does not apply to text candidates", &param, "");
            }
            if parsed.iter().any(|candidate| matches!(candidate, ScoreCandidate::Token(_))) {
                return openai(
                    StatusCode::BAD_REQUEST,
                    "a token id cannot be mixed with text candidates that span several tokens",
                    &format!("{param}.candidates"),
                    "",
                );
            }
            let mut texts = Vec::with_capacity(parsed.len());
            let mut positions_per_option = Vec::with_capacity(parsed.len());
            for candidate in &parsed {
                let ScoreCandidate::Text(text) = candidate else { continue };
                let mut continued = question_messages.clone();
                continued.push(json!({"role": "assistant", "content": text}));
                let (full, positions) = match render_messages(state.backend.as_ref(), &continued, false) {
                    Ok(rendered) => rendered,
                    Err(response) => return response,
                };
                if positions.is_empty() {
                    return openai(StatusCode::BAD_REQUEST, "candidate cannot be scored as a continuation", &format!("{param}.candidates"), "invalid_logprob_candidate");
                }
                let Some(suffix) = suffix_after(&prefix, &full) else {
                    return openai(StatusCode::BAD_REQUEST, "candidate prompt does not extend the shared prefix", &param, "invalid_logprob_candidate");
                };
                branches.push(CandidateBranchSpec {
                    suffix_tokens: suffix,
                    candidate_token_ids: Vec::new(),
                    prompt_positions: positions.clone(),
                    top_k: 0,
                    route_tag: index as u32,
                });
                texts.push(text.clone());
                positions_per_option.push(positions);
            }
            prepared.push(PreparedScore {
                id,
                text_form: true,
                texts,
                branch_start,
                branch_count: parsed.len(),
                positions: positions_per_option,
            });
        }
    }
    let scored = match state
        .backend
        .score_candidates(
            CandidateScoreRequest {
                shared_prefix_tokens: prefix,
                branches,
                mode: CandidateScoreMode::FullVocab,
                publish_prefix: true,
                read_only_cache: false,
                max_parallel_branches: 1,
            },
            CancelHandle::new(),
        )
        .await
    {
        Ok(scored) => scored,
        Err(error) => return backend_error(error),
    };
    let mut results = Vec::with_capacity(prepared.len());
    let mut prompt_tokens = 0_i64;
    let mut cached_tokens = 0_i64;
    let mut completion_tokens = 0_i64;
    for (index, question) in prepared.iter().enumerate() {
        let slice = &scored[question.branch_start..question.branch_start + question.branch_count];
        for branch in slice {
            prompt_tokens += branch.prompt_tokens as i64;
            cached_tokens += branch.reused_prompt_tokens as i64;
        }
        if !question.text_form {
            let branch = &slice[0];
            completion_tokens += 1;
            let probs = probabilities(&branch.candidates.iter().map(|item| item.logprob as f64).collect::<Vec<_>>());
            let (entropy, margin) = distribution(&probs);
            let outside: f64 = (1.0 - branch.candidates.iter().map(|item| (item.raw_logprob as f64).exp()).sum::<f64>()).clamp(0.0, 1.0);
            let candidate_logprobs = branch
                .candidates
                .iter()
                .zip(&question.texts)
                .map(|(item, text)| {
                    let bytes = state.backend.token_bytes(item.token).unwrap_or_else(|_| text.as_bytes().to_vec());
                    json!({
                        "token": text,
                        "token_id": item.token,
                        "logprob": item.logprob,
                        "raw_logprob": item.raw_logprob,
                        "bytes": bytes,
                    })
                })
                .collect::<Vec<_>>();
            let (token, token_id) = candidate_logprobs
                .iter()
                .max_by(|a, b| {
                    a["logprob"].as_f64().unwrap_or(f64::NEG_INFINITY)
                        .partial_cmp(&b["logprob"].as_f64().unwrap_or(f64::NEG_INFINITY))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|item| (item["token"].as_str().unwrap_or("").to_string(), item["token_id"].as_i64().unwrap_or(0)))
                .unwrap_or_default();
            results.push(json!({
                "id": question.id,
                "index": index,
                "form": "token",
                "token": token,
                "token_id": token_id,
                "candidate_logprobs": candidate_logprobs,
                "top_logprobs": branch.top.iter().map(|item| json!({
                    "token_id": item.token,
                    "logprob": item.logprob,
                    "raw_logprob": item.raw_logprob,
                })).collect::<Vec<_>>(),
                "outside_mass": outside,
                "entropy": entropy,
                "margin": margin,
                "cached_tokens": branch.reused_prompt_tokens,
            }));
        } else {
            let mut sums = Vec::with_capacity(slice.len());
            let mut candidates = Vec::with_capacity(slice.len());
            let mut question_cached = 0_u32;
            for (option, branch) in slice.iter().enumerate() {
                let samples = &branch.prompt_pos_sampled;
                let positions = &question.positions[option];
                if samples.is_empty() || samples.len() != positions.len() {
                    return openai(StatusCode::INTERNAL_SERVER_ERROR, "a candidate produced no scored positions", "", "internal_error");
                }
                let mut sum = 0.0_f64;
                let mut tokens = Vec::with_capacity(samples.len());
                for (sample, position) in samples.iter().zip(positions) {
                    sum += sample.logprob as f64;
                    let text = token_text(state.backend.as_ref(), sample.token);
                    tokens.push(json!({
                        "token": text,
                        "token_id": sample.token,
                        "logprob": sample.logprob,
                        "position": position,
                    }));
                }
                completion_tokens += samples.len() as i64;
                sums.push(sum);
                question_cached = question_cached.max(branch.reused_prompt_tokens);
                candidates.push(json!({
                    "token": question.texts[option],
                    "raw_logprob": sum,
                    "tokens": tokens,
                }));
            }
            let maximum = sums.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = sums.iter().map(|sum| (sum - maximum).exp()).sum();
            let normaliser = maximum + total.ln();
            let mut best = 0_usize;
            let mut logprobs = Vec::with_capacity(sums.len());
            for (option, sum) in sums.iter().enumerate() {
                let logprob = sum - normaliser;
                candidates[option]["logprob"] = json!(logprob);
                logprobs.push(logprob);
                if *sum > sums[best] {
                    best = option;
                }
            }
            let probs = probabilities(&logprobs);
            let (entropy, margin) = distribution(&probs);
            results.push(json!({
                "id": question.id,
                "index": index,
                "form": "text",
                "token": question.texts[best],
                "candidate_logprobs": candidates,
                "entropy": entropy,
                "margin": margin,
                "cached_tokens": question_cached,
            }));
        }
    }
    Json(json!({
        "object": "score",
        "model": state.config.model_id,
        "results": results,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
        },
    }))
    .into_response()
}

async fn hidden_states<B: InferenceBackend>(State(state): State<ServeState<B>>, body: Bytes) -> Response {
    let payload = match object_body(&body) {
        Ok(value) => value,
        Err(response) => return response,
    };
    if let Err(response) = check_served_model(&state.config, &payload, false) {
        return response;
    }
    let messages = match payload.get("messages").and_then(Value::as_array) {
        Some(messages) if !messages.is_empty() => messages.clone(),
        _ => return openai(StatusCode::BAD_REQUEST, "messages must be a nonempty array", "messages", ""),
    };
    let layers = match hidden_layers(&payload) {
        Ok(layers) => layers,
        Err(response) => return response,
    };
    let tokens = match render_tokens(state.backend.as_ref(), &messages) {
        Ok(tokens) => tokens,
        Err(response) => return response,
    };
    if tokens.len().saturating_mul(layers.len()) > MAX_HIDDEN_CELLS {
        return openai(StatusCode::BAD_REQUEST, "prompt tokens x layers exceeds 262144", "layers", "");
    }
    let prepared = match state
        .backend
        .prepare_prompt(
            ninfer_capi::PromptSpec::Tokens {
                tokens: tokens.clone(),
                allow_prefix_identity: false,
                starts_in_reasoning: false,
                thinking_enabled: false,
                tool_jsons: Vec::new(),
                has_tool_history: false,
                continuation_content: None,
            },
            CancelHandle::new(),
        )
        .await
    {
        Ok(prepared) => prepared,
        Err(error) => return backend_error(error),
    };
    let exported = match state.backend.export_hidden_states(prepared, &layers, 0, CancelHandle::new()).await {
        Ok(exported) => exported,
        Err(error) => return backend_error(error),
    };
    let mut token_texts = Vec::with_capacity(exported.token_ids.len());
    let mut token_byte_lens = Vec::with_capacity(exported.token_ids.len());
    for id in &exported.token_ids {
        let bytes = state.backend.token_bytes(*id).unwrap_or_default();
        token_byte_lens.push(bytes.len());
        token_texts.push(String::from_utf8_lossy(&bytes).into_owned());
    }
    let single_layer = payload.get("layer").filter(|value| !value.is_null()).and_then(Value::as_i64);
    let header = json!({
        "model": state.config.model_id,
        "seq_len": exported.seq_len,
        "num_layers": exported.num_layers,
        "layers": layers,
        "layer": single_layer.filter(|layer| *layer >= 0),
        "hidden_size": exported.hidden_size,
        "dtype": "bf16",
        "token_ids": exported.token_ids,
        "token_types": exported.token_types,
        "token_texts": token_texts,
        "token_byte_lens": token_byte_lens,
        "prefill_ms": exported.prefill_seconds * 1000.0,
        "vision_ms": exported.vision_seconds * 1000.0,
    });
    let header_bytes = serde_json::to_vec(&header).unwrap_or_default();
    let mut bytes = Vec::with_capacity(8 + header_bytes.len() + exported.bf16_words.len() * 2);
    bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&header_bytes);
    for word in &exported.bf16_words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/octet-stream")],
        bytes,
    )
        .into_response()
}

async fn systemone<B: InferenceBackend>(State(state): State<ServeState<B>>, body: Bytes) -> Response {
    let payload = match object_body(&body) {
        Ok(value) => value,
        Err(_) => return systemone_usage(),
    };
    const ALLOWED: &[&str] = &["model", "state", "questions", "assets", "temperature", "policy"];
    if payload.as_object().into_iter().flat_map(|map| map.keys()).any(|key| !ALLOWED.contains(&key.as_str())) {
        return systemone_usage();
    }
    if payload.get("assets").is_some() {
        return systemone_message("image assets are not implemented in this handler");
    }
    if let Some(policy) = payload.get("policy").filter(|value| !value.is_null()) {
        if policy.as_object().is_none() {
            return systemone_usage();
        }
    }
    let model = match payload.get("model").and_then(Value::as_str) {
        Some(model) if !model.is_empty() => model.to_string(),
        _ => return systemone_message("Unknown model: "),
    };
    let (model_name, model_temperature) = split_model_temperature(&model);
    let temperature = match payload.get("temperature") {
        None | Some(Value::Null) => model_temperature.unwrap_or(1.0),
        Some(Value::Number(number)) => {
            let value = number.as_f64().unwrap_or(f64::NAN);
            if !value.is_finite() || value <= 0.0 {
                return systemone_usage();
            }
            value
        }
        _ => return systemone_usage(),
    };
    let state_text = match render_state(payload.get("state")) {
        Ok(text) => text,
        Err(response) => return response,
    };
    let Some(questions) = payload.get("questions").and_then(Value::as_object) else {
        return systemone_usage();
    };
    if questions.is_empty() || questions.len() > MAX_SYSTEMONE_QUESTIONS || questions.keys().any(|key| key.is_empty()) {
        return systemone_usage();
    }
    let mut answers = Map::new();
    let mut input_tokens = 0_i64;
    let mut output_tokens = 0_i64;
    for (id, question) in questions {
        let Some(question) = question.as_object() else {
            return systemone_usage();
        };
        let kind = question.get("type").and_then(Value::as_str).unwrap_or("");
        let instructions = content_text(question.get("instructions")).unwrap_or_default();
        let prompt = match kind {
            "noul" => {
                let (yes, no) = noul_criteria(question.get("criteria"));
                let instructions = if instructions.is_empty() && yes.is_empty() && no.is_empty() {
                    return systemone_message(&format!("Noul question must have criteria or instructions: {id}"));
                } else if instructions.is_empty() {
                    "Based on the criteria below, is the answer Yes or No?".to_string()
                } else {
                    instructions
                };
                noul_prompt(&instructions, &yes, &no)
            }
            "choice" => {
                let options = match choice_options(question.get("criteria")) {
                    Ok(options) => options,
                    Err(response) => return response,
                };
                if !(1..=62).contains(&options.len()) {
                    return systemone_message("choice questions in this handler support 1 to 62 options");
                }
                let instructions = if instructions.is_empty() {
                    "Which option best fits the state?".to_string()
                } else {
                    instructions
                };
                choice_prompt(&instructions, &options)
            }
            "score" => {
                let levels = match score_levels(question.get("criteria")) {
                    Ok(levels) => levels,
                    Err(response) => return response,
                };
                let instructions = if instructions.is_empty() {
                    "Which rating level best fits the state?".to_string()
                } else {
                    instructions
                };
                score_prompt(&instructions, &levels)
            }
            "box" => return systemone_message("box questions are not implemented in this handler"),
            _ => return systemone_usage(),
        };
        let messages = vec![
            json!({"role": "system", "content": evaluation_state(&state_text)}),
            json!({"role": "user", "content": prompt}),
        ];
        let tokens = match render_tokens(state.backend.as_ref(), &messages) {
            Ok(tokens) => tokens,
            Err(response) => return response,
        };
        let labels: Vec<String> = match kind {
            "noul" => vec!["Yes".into(), "No".into()],
            "choice" => choice_options(question.get("criteria")).unwrap_or_default().into_iter().map(|option| option.label).collect(),
            "score" => (0..score_levels(question.get("criteria")).unwrap_or_default().len()).map(|level| level.to_string()).collect(),
            _ => Vec::new(),
        };
        let candidate_ids = match label_ids(state.backend.as_ref(), &labels) {
            Ok(ids) => ids,
            Err(response) => return response,
        };
        let scored = match state
            .backend
            .score_candidates(
                CandidateScoreRequest {
                    shared_prefix_tokens: tokens,
                    branches: vec![CandidateBranchSpec {
                        suffix_tokens: Vec::new(),
                        candidate_token_ids: candidate_ids,
                        prompt_positions: Vec::new(),
                        top_k: 0,
                        route_tag: 0,
                    }],
                    mode: CandidateScoreMode::RelativeOnly,
                    publish_prefix: false,
                    read_only_cache: true,
                    max_parallel_branches: 1,
                },
                CancelHandle::new(),
            )
            .await
        {
            Ok(scored) => scored,
            Err(error) => return backend_error(error),
        };
        let Some(branch) = scored.into_iter().next() else {
            return openai(StatusCode::INTERNAL_SERVER_ERROR, "systemone returned no branch", "", "internal_error");
        };
        input_tokens += branch.prompt_tokens as i64;
        output_tokens += 1;
        let scores: Vec<f64> = branch.candidates.iter().map(|item| item.raw_logprob as f64).collect();
        let probs = softmax_temperature(&scores, temperature);
        let answer = match kind {
            "noul" => json!({"type": "noul", "noul": probs.first().copied().unwrap_or(0.0)}),
            "choice" => {
                let options = choice_options(question.get("criteria")).unwrap_or_default();
                let winner = probs.iter().enumerate().max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)).map(|(i, _)| i).unwrap_or(0);
                let mut probability_map = Map::new();
                for (option, prob) in options.iter().zip(&probs) {
                    probability_map.insert(option.key.clone(), json!(prob));
                }
                json!({
                    "type": "choice",
                    "choice": options.get(winner).map(|option| option.key.clone()).unwrap_or_default(),
                    "confidence": choice_confidence(&probs),
                    "probabilities": Value::Object(probability_map),
                })
            }
            "score" => {
                let levels = score_levels(question.get("criteria")).unwrap_or_default();
                let mut legend = Map::new();
                let mut probability_map = Map::new();
                for (level, text) in levels.iter().enumerate() {
                    legend.insert(level.to_string(), Value::String(text.clone()));
                    probability_map.insert(level.to_string(), json!(probs.get(level).copied().unwrap_or(0.0)));
                }
                json!({
                    "type": "score",
                    "score": expected_score(&probs),
                    "confidence": score_confidence(&probs),
                    "legend": Value::Object(legend),
                    "probabilities": Value::Object(probability_map),
                })
            }
            _ => json!({}),
        };
        answers.insert(id.clone(), answer);
    }
    let _ = model_name;
    Json(json!({
        "model": model,
        "answers": Value::Object(answers),
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }))
    .into_response()
}

struct PreparedScore {
    id: String,
    text_form: bool,
    texts: Vec<String>,
    branch_start: usize,
    branch_count: usize,
    positions: Vec<Vec<u32>>,
}

enum ScoreCandidate {
    Text(String),
    Token(i32),
}

fn parse_candidate(value: &Value) -> Result<ScoreCandidate, String> {
    match value {
        Value::String(text) if !text.is_empty() => Ok(ScoreCandidate::Text(text.clone())),
        Value::Number(number) => number
            .as_i64()
            .and_then(|id| i32::try_from(id).ok())
            .map(ScoreCandidate::Token)
            .ok_or_else(|| "candidate token id is out of range".into()),
        _ => Err("candidates are nonempty strings or token ids".into()),
    }
}

fn suffix_after(prefix: &[i32], full: &[i32]) -> Option<Vec<i32>> {
    full.starts_with(prefix).then(|| full[prefix.len()..].to_vec())
}

fn token_text<B: InferenceBackend + ?Sized>(backend: &B, token: i32) -> String {
    backend
        .token_bytes(token)
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_default()
}

fn distribution(probabilities: &[f64]) -> (f64, Value) {
    let entropy = probabilities.iter().filter(|prob| **prob > 0.0).map(|prob| -prob * prob.ln()).sum::<f64>();
    let mut ranked: Vec<usize> = (0..probabilities.len()).collect();
    ranked.sort_by(|&left, &right| probabilities[right].partial_cmp(&probabilities[left]).unwrap_or(std::cmp::Ordering::Equal));
    let margin = if ranked.len() >= 2 && probabilities[ranked[1]] > 0.0 {
        json!(probabilities[ranked[0]] / probabilities[ranked[1]])
    } else if ranked.len() == 1 {
        Value::Null
    } else {
        json!(0.0)
    };
    (entropy, margin)
}

fn render_tokens<B: InferenceBackend + ?Sized>(backend: &B, messages: &[Value]) -> Result<Vec<i32>, Response> {
    render_messages(backend, messages, true).map(|(tokens, _)| tokens)
}

fn render_messages<B: InferenceBackend + ?Sized>(
    backend: &B,
    messages: &[Value],
    generation_prompt: bool,
) -> Result<(Vec<i32>, Vec<u32>), Response> {
    let encoder = Qwen4ChatEncoder::new();
    let opts = Qwen4EncodeOptions {
        add_generation_prompt: generation_prompt,
        enable_thinking: Some(false),
        ..Qwen4EncodeOptions::default()
    };
    let segments = encoder.encode(messages, None, &opts).map_err(|error| {
        openai(StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::BAD_REQUEST), &error.to_string(), "messages", "invalid_prompt")
    })?;
    let tokenizer = BackendSegmentTokenizer(backend);
    let mut ids = Vec::new();
    let mut positions = Vec::new();
    for segment in &segments {
        if segment.text.is_empty() {
            continue;
        }
        let tokens = tokenizer.tokenize_segment(&segment.text, segment.allow_special).map_err(|error| {
            openai(StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR), &error.to_string(), "messages", "invalid_prompt")
        })?;
        if segment.tag == "asst/content" {
            for offset in 0..tokens.len() {
                let index = ids.len() + offset;
                if index == 0 {
                    return Err(openai(
                        StatusCode::BAD_REQUEST,
                        "template has no exact candidate content boundary",
                        "candidates",
                        "invalid_logprob_candidate",
                    ));
                }
                positions.push((index - 1) as u32);
            }
        }
        ids.extend(tokens);
    }
    Ok((ids, positions))
}

fn label_ids<B: InferenceBackend + ?Sized>(backend: &B, labels: &[String]) -> Result<Vec<i32>, Response> {
    let mut ids = Vec::with_capacity(labels.len());
    for label in labels {
        let tokens = backend.tokenize_text(label, false).map_err(backend_error)?;
        if tokens.len() != 1 {
            return Err(openai(StatusCode::BAD_REQUEST, "answer label is not one token", "questions", ""));
        }
        ids.push(tokens[0]);
    }
    Ok(ids)
}

fn object_body(body: &Bytes) -> Result<Value, Response> {
    let value: Value = serde_json::from_slice(body).map_err(|_| openai(StatusCode::BAD_REQUEST, "request body must be an object", "", ""))?;
    if !value.is_object() {
        return Err(openai(StatusCode::BAD_REQUEST, "request body must be an object", "", ""));
    }
    Ok(value)
}

fn required_string<'a>(payload: &'a Value, field: &str) -> Result<&'a str, ()> {
    payload.get(field).and_then(Value::as_str).ok_or(())
}

fn optional_bool(payload: &Value, field: &str, default: bool) -> Result<bool, Response> {
    match payload.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(value)) => Ok(*value),
        _ => Err(openai(StatusCode::BAD_REQUEST, &format!("{field} must be a boolean"), field, "")),
    }
}

fn optional_u32(payload: &Value, field: &str, default: u32) -> Result<u32, Response> {
    match payload.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(number)) => number.as_u64().and_then(|value| u32::try_from(value).ok()).ok_or_else(|| {
            openai(StatusCode::BAD_REQUEST, &format!("{field} must be a nonnegative integer"), field, "")
        }),
        _ => Err(openai(StatusCode::BAD_REQUEST, &format!("{field} must be a nonnegative integer"), field, "")),
    }
}

fn rerank_documents(payload: &Value, max_documents: usize) -> Result<Vec<String>, Response> {
    let Some(items) = payload.get("documents").and_then(Value::as_array) else {
        return Err(openai(StatusCode::BAD_REQUEST, &format!("documents must be an array of 1 to {max_documents} entries"), "documents", ""));
    };
    if items.is_empty() || items.len() > max_documents {
        return Err(openai(StatusCode::BAD_REQUEST, &format!("documents must be an array of 1 to {max_documents} entries"), "documents", ""));
    }
    let mut documents = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let text = match item {
            Value::String(text) => text.clone(),
            Value::Object(object) => object.get("text").and_then(Value::as_str).unwrap_or("").to_string(),
            _ => String::new(),
        };
        if text.is_empty() {
            return Err(openai(StatusCode::BAD_REQUEST, "document text must be a nonempty string", &format!("documents[{index}]"), ""));
        }
        documents.push(text);
    }
    Ok(documents)
}

fn top_n(payload: &Value, count: usize) -> Result<usize, Response> {
    match payload.get("top_n") {
        None | Some(Value::Null) => Ok(count),
        Some(Value::Number(number)) => {
            if !number.is_i64() && !number.is_u64() {
                return Err(openai(StatusCode::BAD_REQUEST, "top_n must be an integer", "top_n", ""));
            }
            let requested = number.as_i64().unwrap_or(i64::MAX);
            if requested < 1 {
                Ok(1)
            } else {
                Ok((requested as usize).min(count).max(1))
            }
        }
        _ => Err(openai(StatusCode::BAD_REQUEST, "top_n must be an integer", "top_n", "")),
    }
}

fn check_rerank_model(config: &ServeConfig, payload: &Value) -> Result<(), Response> {
    match payload.get("model") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(model)) if model.is_empty() => {
            Err(openai(StatusCode::BAD_REQUEST, "model must be a nonempty string", "model", ""))
        }
        Some(Value::String(model)) if model_known(config, model) || model == &config.rerank_model_id => Ok(()),
        Some(Value::String(_)) => Err(openai(StatusCode::NOT_FOUND, "model not found", "model", "model_not_found")),
        _ => Err(openai(StatusCode::BAD_REQUEST, "model must be a nonempty string", "model", "")),
    }
}

fn check_served_model(config: &ServeConfig, payload: &Value, required: bool) -> Result<(), Response> {
    match payload.get("model") {
        None | Some(Value::Null) if !required => Ok(()),
        Some(Value::String(model)) if model_known(config, model) => Ok(()),
        Some(Value::String(_)) => Err(openai(StatusCode::NOT_FOUND, "model not found", "model", "model_not_found")),
        None | Some(Value::Null) => Err(openai(StatusCode::BAD_REQUEST, "model must be a nonempty string", "model", "")),
        _ => Err(openai(StatusCode::BAD_REQUEST, "model must be a nonempty string", "model", "")),
    }
}

fn model_known(config: &ServeConfig, model: &str) -> bool {
    model == config.model_id || model == "default" || config.aliases.iter().any(|alias| alias == model)
}

fn hidden_layers(payload: &Value) -> Result<Vec<i32>, Response> {
    let has_layer = payload.get("layer").is_some_and(|value| !value.is_null());
    let has_layers = payload.get("layers").is_some_and(|value| !value.is_null());
    if has_layer && has_layers {
        return Err(openai(StatusCode::BAD_REQUEST, "specify either layer or layers, not both", "layers", ""));
    }
    if has_layers {
        let Some(values) = payload["layers"].as_array() else {
            return Err(openai(StatusCode::BAD_REQUEST, "layers must be a nonempty array of integers", "layers", ""));
        };
        if values.is_empty() || values.len() > MAX_HIDDEN_LAYERS {
            return Err(openai(StatusCode::BAD_REQUEST, "layers exceeds maximum tap count (8)", "layers", ""));
        }
        values.iter().map(|value| layer_id(value, "layers")).collect()
    } else if has_layer {
        layer_id(&payload["layer"], "layer").map(|layer| vec![layer])
    } else {
        Ok(vec![-1])
    }
}

fn layer_id(value: &Value, param: &str) -> Result<i32, Response> {
    let Some(layer) = value.as_i64() else {
        return Err(openai(StatusCode::BAD_REQUEST, "layer index must be an integer (-2=embedding, -1=final, >=0=block)", param, ""));
    };
    if !(-2..=i32::MAX as i64).contains(&layer) {
        return Err(openai(StatusCode::BAD_REQUEST, "layer index must be >= -2 and <= INT32_MAX", param, ""));
    }
    Ok(layer as i32)
}

fn render_state(state: Option<&Value>) -> Result<String, Response> {
    match state {
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Object(_) | Value::Array(_)) => serde_json::to_string_pretty(state.unwrap())
            .map_err(|_| systemone_usage()),
        _ => Err(systemone_usage()),
    }
}

fn content_text(value: Option<&Value>) -> Option<String> {
    match value {
        None | Some(Value::Null) => Some(String::new()),
        Some(Value::String(text)) => Some(text.clone()),
        Some(other @ (Value::Object(_) | Value::Array(_))) => serde_json::to_string_pretty(other).ok(),
        _ => None,
    }
}

fn noul_criteria(value: Option<&Value>) -> (String, String) {
    let Some(object) = value.and_then(Value::as_object) else {
        return (String::new(), String::new());
    };
    (
        content_text(object.get("true")).unwrap_or_default(),
        content_text(object.get("false")).unwrap_or_default(),
    )
}

fn choice_options(value: Option<&Value>) -> Result<Vec<prompts::ChoiceOption>, Response> {
    let Some(object) = value.and_then(Value::as_object) else {
        return Err(systemone_message("choice criteria must be an object"));
    };
    if object.is_empty() || object.len() > 255 {
        return Err(systemone_message("choice criteria must contain 1 to 255 options"));
    }
    let verbatim = object.keys().all(|key| single_printable_ascii(key));
    let mut options = Vec::with_capacity(object.len());
    for (index, (key, description)) in object.iter().enumerate() {
        let description = match description {
            Value::Null => String::new(),
            Value::String(text) => text.clone(),
            other => serde_json::to_string_pretty(other).unwrap_or_default(),
        };
        let label = if verbatim {
            key.clone()
        } else {
            choice_label(index).map(|label| label.to_string()).unwrap_or_default()
        };
        if label.is_empty() {
            return Err(systemone_message("choice option has no single-token label"));
        }
        options.push(prompts::ChoiceOption { key: key.clone(), label, description });
    }
    Ok(options)
}

fn score_levels(value: Option<&Value>) -> Result<Vec<String>, Response> {
    let Some(levels) = value.and_then(Value::as_array) else {
        return Err(systemone_message("score criteria must be an array"));
    };
    if levels.is_empty() || levels.len() > 10 || levels.iter().any(Value::is_null) {
        return Err(systemone_message("score criteria must contain 1 to 10 non-null levels"));
    }
    levels
        .iter()
        .map(|level| content_text(Some(level)).ok_or_else(systemone_usage))
        .collect()
}

fn split_model_temperature(model: &str) -> (String, Option<f64>) {
    let Some(index) = model.rfind("-t") else {
        return (model.to_string(), None);
    };
    let suffix = &model[index + 2..];
    if suffix.is_empty() || suffix.chars().any(|ch| !(ch.is_ascii_digit() || ch == '.')) {
        return (model.to_string(), None);
    }
    match suffix.parse::<f64>() {
        Ok(temperature) if temperature.is_finite() && temperature > 0.0 => (model[..index].to_string(), Some(temperature)),
        _ => (model.to_string(), None),
    }
}

fn openai(status: StatusCode, message: &str, param: &str, code: &str) -> Response {
    let error_type = if status == StatusCode::NOT_FOUND { "not_found" } else if status.is_server_error() { "server_error" } else { "invalid_request_error" };
    (status, Json(json!({"error": {"message": message, "type": error_type, "param": param, "code": code}}))).into_response()
}

fn systemone_usage() -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"detail": {"error_type": "api_usage_error", "message": "Invalid request."}}))).into_response()
}

fn systemone_message(message: &str) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({"detail": {"error_type": "api_usage_error", "message": message}}))).into_response()
}

fn backend_error(error: BackendError) -> Response {
    let status = StatusCode::from_u16(error.http_status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    openai(status, &error.to_string(), "", "internal_error")
}
