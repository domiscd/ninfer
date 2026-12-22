use axum::body::Body;
use axum::http::{Request, StatusCode};
use ninfer_capi::{MockBackend, MockConfig};
use ninfer_serve::http::{router, ServeConfig, ServeState};
use serde_json::Value;
use std::sync::Arc;
use tower::ServiceExt;

fn app() -> axum::Router {
    let backend = Arc::new(MockBackend::new(MockConfig::default()));
    router(ServeState {
        backend,
        config: Arc::new(ServeConfig {
            model_id: "qwen4-35b-a3b".into(),
            ..ServeConfig::default()
        }),
    })
}

async fn post(path: &str, body: Value) -> (StatusCode, Value) {
    let response = app()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&body).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json)
}

#[tokio::test]
async fn rerank_orders_equal_scores_by_index_and_keeps_document_text() {
    let (status, json) = post(
        "/v1/rerank",
        serde_json::json!({
            "query": "where is the invoice?",
            "documents": ["alpha passage", {"text": "beta passage"}],
            "top_n": 2
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(json["model"], "ninfer-choice-rerank-v1");
    assert_eq!(json["results"][0]["index"], 0);
    assert_eq!(json["results"][1]["index"], 1);
    assert_eq!(json["results"][0]["document"]["text"], "alpha passage");
    let score = json["results"][0]["relevance_score"].as_f64().unwrap();
    assert!(score > 0.0 && score <= 1.0);
}

#[tokio::test]
async fn rerank_rejects_an_empty_document() {
    let (status, json) = post(
        "/v1/rerank",
        serde_json::json!({"query": "q", "documents": [""]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["error"]["param"], "documents[0]");
}

#[tokio::test]
async fn score_returns_token_form_for_single_token_candidates() {
    let (status, json) = post(
        "/v1/score",
        serde_json::json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "system", "content": "document"}],
            "questions": [{"id": "q1", "content": "Is the invoice overdue?", "candidates": ["A", "B"]}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["object"], "score");
    assert_eq!(json["results"][0]["form"], "token");
    assert_eq!(json["results"][0]["candidate_logprobs"].as_array().unwrap().len(), 2);
    assert!(json["results"][0]["entropy"].as_f64().unwrap() >= 0.0);
}

#[tokio::test]
async fn score_text_form_sums_continuation_tokens_and_picks_the_shorter_candidate() {
    let (status, json) = post(
        "/v1/score",
        serde_json::json!({
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "system", "content": "document"}],
            "questions": [{"id": "q1", "content": "Continue.", "candidates": ["ab", "abcd"]}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["results"][0]["form"], "text");
    assert_eq!(json["results"][0]["token"], "ab");
    let candidates = json["results"][0]["candidate_logprobs"].as_array().unwrap();
    assert_eq!(candidates[0]["tokens"].as_array().unwrap().len(), 2);
    assert_eq!(candidates[1]["tokens"].as_array().unwrap().len(), 4);
    assert!(candidates[0]["logprob"].as_f64().unwrap() > candidates[1]["logprob"].as_f64().unwrap());
}

#[tokio::test]
async fn score_rejects_a_token_id_mixed_into_text_form() {
    let (status, json) = post(
        "/v1/score",
        serde_json::json!({
            "model": "default",
            "messages": [{"role": "user", "content": "q"}],
            "questions": [{"content": "Continue.", "candidates": [32, "abcd"]}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{json}");
    assert!(json["error"]["message"].as_str().unwrap().contains("token id"));
}

#[tokio::test]
async fn hidden_states_frames_a_bf16_payload() {
    let backend = Arc::new(MockBackend::new(MockConfig::default()));
    let response = router(ServeState {
        backend,
        config: Arc::new(ServeConfig::default()),
    })
    .oneshot(
        Request::builder()
            .method("POST")
            .uri("/v1/hidden_states")
            .header("content-type", "application/json")
            .body(Body::from(
                serde_json::to_vec(&serde_json::json!({
                    "messages": [{"role": "user", "content": "hello"}],
                    "layers": [-1]
                }))
                .unwrap(),
            ))
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers().get("content-type").unwrap(), "application/octet-stream");
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + header_len]).unwrap();
    let seq_len = header["seq_len"].as_u64().unwrap() as usize;
    let hidden = header["hidden_size"].as_u64().unwrap() as usize;
    assert_eq!(header["dtype"], "bf16");
    assert_eq!(bytes.len(), 8 + header_len + seq_len * hidden * 2);
}

#[tokio::test]
async fn systemone_noul_answers_yes_probability_and_rejects_unknown_fields() {
    let (status, json) = post(
        "/v1/systemone",
        serde_json::json!({
            "model": "jev-latest",
            "state": "Please refund order 9482.",
            "questions": {
                "is_urgent": {
                    "type": "noul",
                    "instructions": "Is this urgent?",
                    "criteria": {"true": "demands a refund", "false": "routine"}
                }
            }
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["answers"]["is_urgent"]["type"], "noul");
    let yes = json["answers"]["is_urgent"]["noul"].as_f64().unwrap();
    assert!(yes > 0.0 && yes < 1.0);

    let (status, json) = post(
        "/systemone",
        serde_json::json!({"model": "jev-latest", "state": "x", "questions": {}, "stream": false}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(json["detail"]["error_type"], "api_usage_error");
}

#[tokio::test]
async fn systemone_refuses_box_instead_of_guessing() {
    let (status, json) = post(
        "/v1/systemone",
        serde_json::json!({
            "model": "jev-latest",
            "state": "a photo",
            "questions": {"where": {"type": "box", "instructions": "the door"}}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(json["detail"]["message"].as_str().unwrap().contains("box"));
}
