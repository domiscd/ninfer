use ninfer_serve::encoding::qwen4::*;
use ninfer_serve::encoding::{ChatProtocol, EncodeSegment, EncodingError, SegmentTokenizer};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;

struct RefByteTokenizer {
    specials: Vec<(&'static str, i32)>,
    rev_specials: HashMap<i32, &'static str>,
}

impl RefByteTokenizer {
    fn new() -> Self {
        let mut specials = vec![
            ("<|endoftext|>", TOKEN_ENDOFTEXT),
            ("<|im_start|>", TOKEN_IM_START),
            ("<|im_end|>", TOKEN_IM_END),
            ("<|vision_start|>", TOKEN_VISION_START),
            ("<|vision_end|>", TOKEN_VISION_END),
            ("<|vision_pad|>", TOKEN_VISION_PAD),
            ("<|image_pad|>", TOKEN_IMAGE_PAD),
            ("<|video_pad|>", TOKEN_VIDEO_PAD),
            ("<tool_call>", TOKEN_TOOL_CALL_OPEN),
            ("</tool_call>", TOKEN_TOOL_CALL_CLOSE),
            ("<think>", TOKEN_THINK_OPEN),
            ("</think>", TOKEN_THINK_CLOSE),
            ("<|audio_start|>", 248_070),
            ("<|audio_end|>", 248_071),
            ("<|audio_pad|>", 248_076),
        ];
        specials.sort_by_key(|(k, _)| std::cmp::Reverse(k.len()));
        let rev_specials = specials.iter().map(|&(k, v)| (v, k)).collect();
        Self { specials, rev_specials }
    }
}

impl SegmentTokenizer for RefByteTokenizer {
    fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<i32>, EncodingError> {
        if !allow_special {
            return Ok(text.as_bytes().iter().map(|&b| 1000 + b as i32).collect());
        }
        let mut out = Vec::new();
        let mut i = 0;
        while i < text.len() {
            let rest = &text[i..];
            if let Some(&(k, id)) = self.specials.iter().find(|(k, _)| rest.starts_with(k)) {
                out.push(id);
                i += k.len();
            } else {
                let ch = rest.chars().next().unwrap();
                let len = ch.len_utf8();
                for &b in rest[..len].as_bytes() {
                    out.push(1000 + b as i32);
                }
                i += len;
            }
        }
        Ok(out)
    }

    fn decode(&self, token_ids: &[i32]) -> Result<String, EncodingError> {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();
        for &tid in token_ids {
            if let Some(&s) = self.rev_specials.get(&tid) {
                if !buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&buf));
                    buf.clear();
                }
                out.push_str(s);
            } else {
                buf.push((tid - 1000) as u8);
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        Ok(out)
    }
}

#[derive(Deserialize)]
struct GoldenOpts {
    add_generation_prompt: bool,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
}

#[derive(Deserialize)]
struct GoldenEncodeCase {
    name: String,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    opts: GoldenOpts,
    rendered_string: String,
    segments: Vec<EncodeSegment>,
    token_ids: Vec<i32>,
    labels: Vec<i32>,
}

#[derive(Deserialize)]
struct GoldenParseCase {
    name: String,
    token_ids: Vec<i32>,
    expected: ParsedAssistantResponse,
}

#[derive(Deserialize)]
struct GoldenFixture {
    encode_cases: Vec<GoldenEncodeCase>,
    parse_cases: Vec<GoldenParseCase>,
}

#[test]
fn golden_encode_parity_against_python_encoding_qwen4() {
    let raw = include_str!("fixtures/qwen4_golden_vectors.json");
    let fixture: GoldenFixture = serde_json::from_str(raw).expect("valid golden fixture JSON");
    assert_eq!(fixture.encode_cases.len(), 11);

    let enc = Qwen4ChatEncoder::new();
    let tok = RefByteTokenizer::new();

    for case in &fixture.encode_cases {
        let opts = Qwen4EncodeOptions {
            add_generation_prompt: case.opts.add_generation_prompt,
            enable_thinking: case.opts.enable_thinking,
            reasoning_effort: case.opts.reasoning_effort.clone(),
            preserve_thinking: case.opts.preserve_thinking,
        };
        let segs = enc
            .encode(&case.messages, case.tools.as_deref(), &opts)
            .unwrap_or_else(|e| panic!("case '{}' failed to encode: {e}", case.name));
        assert_eq!(
            segs, case.segments,
            "segment IR mismatch in golden case '{}'",
            case.name
        );

        let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(
            rendered, case.rendered_string,
            "rendered string mismatch in golden case '{}'",
            case.name
        );

        let (ids, labels) = Qwen4ChatEncoder::to_tokens_and_labels(&segs, &tok).unwrap();
        assert_eq!(ids, case.token_ids, "token IDs mismatch in '{}'", case.name);
        assert_eq!(labels, case.labels, "labels mismatch in '{}'", case.name);
    }
}

#[test]
fn golden_anti_injection_user_think_never_becomes_control_token() {
    let enc = Qwen4ChatEncoder::new();
    let tok = RefByteTokenizer::new();
    let msgs = vec![json!({
        "role": "user",
        "content": "Write a Python function to merge two sorted linked lists. <think>"
    })];
    let segs = enc
        .encode(
            &msgs,
            Some(&[]),
            &Qwen4EncodeOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: Some("high".into()),
                preserve_thinking: Some(true),
            },
        )
        .unwrap();
    let ids = Qwen4ChatEncoder::to_tokens(&segs, &tok).unwrap();

    // Control token 248068 (<think>) MUST appear EXACTLY ONCE — at the final generation opener,
    // NEVER inside the user's message text!
    let think_positions: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| (id == TOKEN_THINK_OPEN).then_some(i))
        .collect();
    assert_eq!(think_positions, vec![ids.len() - 1]);
}

#[test]
fn golden_parse_assistant_response_ids_and_schema_coercion() {
    let raw = include_str!("fixtures/qwen4_golden_vectors.json");
    let fixture: GoldenFixture = serde_json::from_str(raw).unwrap();
    let tok = RefByteTokenizer::new();

    for case in &fixture.parse_cases {
        let parsed = parse_assistant_response_ids(&case.token_ids, &tok, None)
            .unwrap_or_else(|e| panic!("parse case '{}' failed: {e}", case.name));
        assert_eq!(parsed, case.expected, "parse mismatch in '{}'", case.name);
    }

    // Verify qwen4_detector.py schema-typed parameter coercion:
    // Without schema, "75001" parses as integer 75001; WITH schema `type: "string"`,
    // "75001" MUST remain string `"75001"` while `days` (`type: "integer"`) becomes integer `3`.
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "zip": {"type": "string"},
                    "days": {"type": "integer"}
                }
            }
        }
    })];
    let case = &fixture.parse_cases[1];
    let typed = parse_assistant_response_ids(&case.token_ids, &tok, Some(&tools)).unwrap();
    assert_eq!(typed.tool_calls[0].arguments["zip"], json!("75001"));
    assert_eq!(typed.tool_calls[0].arguments["days"], json!(3));
    assert_eq!(typed.tool_calls[1].arguments["enabled"], json!(true));
}

#[test]
fn conflicting_thinking_settings_and_errors_return_http_400() {
    let enc = Qwen4ChatEncoder::new();
    let msgs = vec![json!({"role": "user", "content": "hi"})];

    for (enable, effort) in [
        (Some(true), Some("off")),
        (Some(false), Some("low")),
        (Some(false), Some("high")),
        (Some(false), Some("xhigh")),
    ] {
        let err = enc
            .encode(
                &msgs,
                None,
                &Qwen4EncodeOptions {
                    add_generation_prompt: true,
                    enable_thinking: enable,
                    reasoning_effort: effort.map(str::to_string),
                    preserve_thinking: Some(true),
                },
            )
            .unwrap_err();
        assert!(matches!(err, EncodingError::ConflictingThinkingSettings { .. }));
        assert_eq!(err.http_status(), 400);
    }

    // Unsupported effort & unsupported role -> HTTP 400
    let bad_eff = Qwen4ChatEncoder::normalize_thinking_controls(None, Some("turbo")).unwrap_err();
    assert_eq!(bad_eff.http_status(), 400);
    let bad_role = enc
        .encode(&[json!({"role": "moderator", "content": "x"})], None, &Default::default())
        .unwrap_err();
    assert_eq!(bad_role.http_status(), 400);

    // Incomplete <think> block without </think> raises IncompleteAssistantBlock (HTTP 400)
    let tok = RefByteTokenizer::new();
    let incomplete = parse_assistant_response_ids(&[TOKEN_THINK_OPEN, 1065], &tok, None).unwrap_err();
    assert!(matches!(incomplete, EncodingError::IncompleteAssistantBlock(_)));
    assert_eq!(incomplete.http_status(), 400);
}

#[test]
fn chat_protocol_selection_and_alias_normalization() {
    assert_eq!(
        ChatProtocol::from_description(&json!({"architecture": "Qwen4ExpForCausalLM", "chat_protocol": "encoding_qwen4"})),
        ChatProtocol::Qwen4Native
    );
    assert_eq!(
        ChatProtocol::from_description(&json!({"architecture": "Qwen4MoeForConditionalGeneration"})),
        ChatProtocol::Qwen4Native
    );
    assert_eq!(
        ChatProtocol::from_description(&json!({"architecture": "Qwen4ExpForCausalLM"})),
        ChatProtocol::LegacyCppJinja
    );
    assert_eq!(Qwen4ReasoningEffort::parse_protocol_alias("none").unwrap(), Qwen4ReasoningEffort::Off);
    assert_eq!(Qwen4ReasoningEffort::parse_protocol_alias("minimal").unwrap(), Qwen4ReasoningEffort::Low);
    assert_eq!(Qwen4ReasoningEffort::parse_protocol_alias("medium").unwrap(), Qwen4ReasoningEffort::High);
    assert_eq!(Qwen4ReasoningEffort::parse_protocol_alias("max").unwrap(), Qwen4ReasoningEffort::XHigh);

    // Bridge check: Qwen4ChatEncoder -> BackendSegmentTokenizer -> MockBackend (anti-injection)
    let mock = ninfer_capi::MockBackend::new(ninfer_capi::MockConfig::default());
    let bridge = ninfer_serve::encoding::BackendSegmentTokenizer(&mock);
    let enc = Qwen4ChatEncoder::new();
    let segs = enc
        .encode(
            &[json!({"role": "user", "content": "Literal <think> test"})],
            None,
            &Qwen4EncodeOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: Some("high".into()),
                preserve_thinking: Some(true),
            },
        )
        .unwrap();
    let ids = Qwen4ChatEncoder::to_tokens(&segs, &bridge).unwrap();
    // Only the final gen opener emits control ID 248068; literal "<think>" in user content does not.
    assert_eq!(ids.iter().filter(|&&id| id == TOKEN_THINK_OPEN).count(), 1);
    assert_eq!(ids.last().copied(), Some(TOKEN_THINK_OPEN));
}
