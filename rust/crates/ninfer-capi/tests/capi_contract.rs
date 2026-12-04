use ninfer_capi::raw;
use ninfer_capi::*;
use std::mem::size_of;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

/// Verifies byte-for-byte `#[repr(C)]` struct size equivalence against the MSVC x64 C11
/// compiler output for `include/ninfer/capi.h`.
#[test]
fn capi_struct_sizes_match_msvc_c11() {
    assert_eq!(size_of::<raw::NinferError>(), 32);
    assert_eq!(size_of::<raw::NinferEngineOptions>(), 280);
    assert_eq!(size_of::<raw::NinferPromptInput>(), 112);
    assert_eq!(size_of::<raw::NinferPromptOptions>(), 48);
    assert_eq!(size_of::<raw::NinferTokenPromptMeta>(), 88);
    assert_eq!(size_of::<raw::NinferPromptSegment>(), 80);
    assert_eq!(size_of::<raw::NinferRequestOptions>(), 240);
    assert_eq!(size_of::<raw::NinferStreamEvent>(), 40);
    assert_eq!(size_of::<raw::NinferObservationCallbacks>(), 24);
    assert_eq!(size_of::<raw::NinferStreamCallbacks>(), 40);
    assert_eq!(size_of::<raw::NinferGenerationResultView>(), 240);
    assert_eq!(size_of::<raw::NinferCausalScoreOptions>(), 48);
    assert_eq!(size_of::<raw::NinferCandidateBranch>(), 112);
    assert_eq!(size_of::<raw::NinferCandidateScoreRequest>(), 64);
    assert_eq!(size_of::<raw::NinferHiddenStatesRequest>(), 88);
    assert_eq!(size_of::<raw::NinferHiddenStatesMeta>(), 40);
}

#[test]
fn error_mapping_covers_all_20_request_error_kinds_and_statuses() {
    for code in 1..=20u32 {
        let mut c_err = raw::NinferError {
            status: raw::NINFER_ERR_REQUEST,
            request_kind: code,
            source: if code % 2 == 0 { 1 } else { 0 },
            http_status: 400,
            message: std::ptr::null_mut(),
            pointer: std::ptr::null_mut(),
        };
        let err = unsafe { BackendError::from_c_error(raw::NINFER_ERR_REQUEST, &c_err) };
        match err {
            BackendError::Request { kind, error_source, http_status, .. } => {
                assert_ne!(kind, RequestErrorKind::None);
                assert_eq!(http_status, 400);
                assert_eq!(
                    error_source,
                    if code % 2 == 0 { ErrorSource::Tools } else { ErrorSource::OutputConstraint }
                );
            }
            other => panic!("expected Request error, got {other:?}"),
        }
        c_err.status = raw::NINFER_ERR_UNSUPPORTED;
        let unsup = unsafe { BackendError::from_c_error(raw::NINFER_ERR_UNSUPPORTED, &c_err) };
        assert_eq!(unsup.http_status(), 501);
        let reserve = unsafe { BackendError::from_c_error(raw::NINFER_ERR_DESKTOP_RESERVE, &c_err) };
        assert_eq!(reserve.http_status(), 503);
    }
}

#[tokio::test]
async fn streaming_deltas_tool_calls_and_cancellation() {
    let backend = MockBackend::new(MockConfig {
        scripted_stream: vec![
            ScriptedStreamItem { message: StreamMessage::ReasoningDelta("step1".into()), delay_ms: 0 },
            ScriptedStreamItem {
                message: StreamMessage::ToolCallStart { index: 0, name: "get_weather".into() },
                delay_ms: 0,
            },
            ScriptedStreamItem {
                message: StreamMessage::ToolArgsDelta {
                    index: 0,
                    text: r#"{"city":"Rio"}"#.into(),
                    parameter_complete: true,
                },
                delay_ms: 0,
            },
            ScriptedStreamItem {
                message: StreamMessage::ToolCallEnd { index: 0, status: ToolCallStatus::Complete },
                delay_ms: 0,
            },
            ScriptedStreamItem { message: StreamMessage::ContentDelta("done".into()), delay_ms: 0 },
        ],
        ..Default::default()
    });

    let prompt = backend
        .prepare_prompt(
            PromptSpec::Tokens {
                tokens: vec![248_045, 846, 198, 248_046],
                allow_prefix_identity: true,
                starts_in_reasoning: true,
                thinking_enabled: true,
                tool_jsons: vec![],
                has_tool_history: false,
                continuation_content: None,
            },
            CancelHandle::new(),
        )
        .await
        .unwrap();

    let (tx, mut rx) = mpsc::channel(16);
    let outcome = backend
        .generate(prompt.clone(), RequestOptions { streaming: true, ..Default::default() }, Some(tx), CancelHandle::new())
        .await
        .unwrap();
    assert_eq!(outcome.finish_reason, FinishReason::StopToken);

    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    assert_eq!(events.len(), 6); // Start + 5 scripted events
    assert!(matches!(events[2], StreamMessage::ToolCallStart { index: 0, .. }));

    // Mid-stream cancellation test
    backend.set_stream(vec![
        ScriptedStreamItem { message: StreamMessage::ContentDelta("first".into()), delay_ms: 0 },
        ScriptedStreamItem { message: StreamMessage::ContentDelta("second".into()), delay_ms: 25 },
    ]);
    let cancel = CancelHandle::new();
    let cancel_trigger = cancel.clone();
    let (tx2, mut rx2) = mpsc::channel(8);
    let cancel_task = tokio::spawn(async move {
        if let Some(_start) = rx2.recv().await {
            if let Some(_first) = rx2.recv().await {
                cancel_trigger.cancel();
            }
        }
    });
    let cancelled = backend
        .generate(prompt, RequestOptions { streaming: true, ..Default::default() }, Some(tx2), cancel)
        .await
        .unwrap();
    cancel_task.await.unwrap();
    assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
    assert_eq!(cancelled.content, "first");
}

#[tokio::test]
async fn scoring_candidates_and_hidden_states_contracts() {
    let backend = MockBackend::new(MockConfig::default());

    // 1. score_tokens with reference tokens & BF16 hidden capture
    let cs = backend
        .score_tokens(
            &[10, 20, 30, 40],
            CausalScoreOptions {
                first_target: 1,
                reference_count: 2,
                reference_tokens: vec![1, 2, 3, 4, 5, 6],
                capture_hidden_rows: true,
            },
        )
        .await
        .unwrap();
    assert_eq!(cs.target_logprobs.len(), 3);
    assert_eq!(cs.reference_logprobs.len(), 6);
    assert_eq!(cs.hidden_size, 2048);
    assert_eq!(cs.hidden_rows_bf16.len(), 3 * 2048);

    // 2. score_candidates RelativeOnly (gather-GEMV fast path) vs FullVocab
    let rel = backend
        .score_candidates(
            CandidateScoreRequest {
                shared_prefix_tokens: vec![1, 2, 3, 4, 5],
                branches: vec![
                    CandidateBranchSpec {
                        suffix_tokens: vec![10, 11],
                        candidate_token_ids: vec![32, 33, 34, 35],
                        prompt_positions: vec![],
                        top_k: 0,
                        route_tag: 1,
                    },
                    CandidateBranchSpec {
                        suffix_tokens: vec![12, 13],
                        candidate_token_ids: vec![32, 33, 34, 35],
                        prompt_positions: vec![],
                        top_k: 0,
                        route_tag: 2,
                    },
                ],
                mode: CandidateScoreMode::RelativeOnly,
                publish_prefix: false,
                read_only_cache: true,
                max_parallel_branches: 4,
            },
            CancelHandle::new(),
        )
        .await
        .unwrap();
    assert_eq!(rel.len(), 2);
    assert_eq!(rel[0].reused_prompt_tokens, 0);
    assert_eq!(rel[1].reused_prompt_tokens, 5);
    assert_eq!(*backend.last_candidate_mode.lock().unwrap(), Some(CandidateScoreMode::RelativeOnly));
    // RelativeOnly rejects top_k > 0 (needs FullVocab)
    let bad = backend
        .score_candidates(
            CandidateScoreRequest {
                shared_prefix_tokens: vec![1],
                branches: vec![CandidateBranchSpec {
                    suffix_tokens: vec![2],
                    candidate_token_ids: vec![32],
                    prompt_positions: vec![],
                    top_k: 5,
                    route_tag: 0,
                }],
                mode: CandidateScoreMode::RelativeOnly,
                publish_prefix: false,
                read_only_cache: true,
                max_parallel_branches: 1,
            },
            CancelHandle::new(),
        )
        .await;
    assert!(matches!(bad, Err(BackendError::InvalidArgument(_))));

    // 3. export_hidden_states multi-layer BF16 readout
    let prompt = backend
        .prepare_prompt(
            PromptSpec::Tokens {
                tokens: vec![1, 2, 3, 4],
                allow_prefix_identity: false,
                starts_in_reasoning: false,
                thinking_enabled: false,
                tool_jsons: vec![],
                has_tool_history: false,
                continuation_content: None,
            },
            CancelHandle::new(),
        )
        .await
        .unwrap();
    let hs = backend
        .export_hidden_states(prompt, &[-2, 19, -1], 77, CancelHandle::new())
        .await
        .unwrap();
    assert_eq!(hs.seq_len, 4);
    assert_eq!(hs.num_layers, 3);
    assert_eq!(hs.hidden_size, 2048);
    assert_eq!(hs.bf16_words.len(), 4 * 3 * 2048);
}

#[tokio::test]
async fn residency_idle_unload_and_single_flight_reload() {
    let mut factory = MockBackendFactory::new(MockConfig::default());
    factory.load_delay_ms = 20;
    let factory = Arc::new(factory);
    let residency = ModelResidency::new(Arc::clone(&factory), 15);

    residency.load_at_startup().await.unwrap();
    assert_eq!(residency.status().state, ResidencyState::Loaded);
    assert_eq!(factory.load_count.load(Ordering::SeqCst), 1);

    // Status lease does not block idle timer reset, but delays actual drop until released.
    tokio::time::sleep(Duration::from_millis(25)).await;
    {
        let _status = residency.peek().expect("resident");
        assert_eq!(residency.status().leases, 1);
    }
    assert!(residency.try_unload_if_idle().await);
    assert_eq!(residency.status().state, ResidencyState::Unloaded);
    assert_eq!(residency.status().unloads, 1);
    assert_eq!(factory.reclaim_count.load(Ordering::SeqCst), 1);
    assert!(residency.peek().is_none());

    // 4 concurrent acquire() calls while Unloaded must coalesce into ONE single load!
    let mut joins = Vec::new();
    for _ in 0..4 {
        let r = Arc::clone(&residency);
        joins.push(tokio::spawn(async move {
            let lease = r.acquire().await.unwrap();
            assert!(lease.backend().is_available());
        }));
    }
    for j in joins {
        j.await.unwrap();
    }
    assert_eq!(residency.status().state, ResidencyState::Loaded);
    assert_eq!(residency.status().loads, 2);
    assert_eq!(factory.load_count.load(Ordering::SeqCst), 2);
}
