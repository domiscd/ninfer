//! Native Rust implementation of the official `Qwen/Qwen4-35B-A3B` chat encoding protocol
//! (`encoding_qwen4.py`) and schema-typed XML tool-call parameter decoder (`qwen4_detector.py`).
//!
//! Eliminates the Jinja flat-string training-inference mismatch (`README-tokenizer.md`) by
//! tokenizing every data segment with `allow_special = false` and emitting protocol control
//! tokens (`248044..248069`) strictly on scaffolding segments.

use crate::encoding::{EncodeSegment, EncodingError, SegmentTokenizer};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

/* Canonical Qwen4 control token IDs (`qwen4_35b_a3b_contract.md` §9.1) */
pub const TOKEN_ENDOFTEXT: i32 = 248_044;
pub const TOKEN_IM_START: i32 = 248_045;
pub const TOKEN_IM_END: i32 = 248_046;
pub const TOKEN_VISION_START: i32 = 248_053;
pub const TOKEN_VISION_END: i32 = 248_054;
pub const TOKEN_VISION_PAD: i32 = 248_055;
pub const TOKEN_IMAGE_PAD: i32 = 248_056;
pub const TOKEN_VIDEO_PAD: i32 = 248_057;
pub const TOKEN_TOOL_CALL_OPEN: i32 = 248_058;
pub const TOKEN_TOOL_CALL_CLOSE: i32 = 248_059;
pub const TOKEN_TOOL_RESP_OPEN: i32 = 248_066; // Deprecated/unused in Qwen4
pub const TOKEN_TOOL_RESP_CLOSE: i32 = 248_067; // Deprecated/unused in Qwen4
pub const TOKEN_THINK_OPEN: i32 = 248_068;
pub const TOKEN_THINK_CLOSE: i32 = 248_069;

/* Canonical control token strings */
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

pub const IGNORE_INDEX: i32 = -100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Qwen4ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl Qwen4ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::XHigh => "xhigh",
            Self::High => "high",
            Self::Low => "low",
            Self::Off => "off",
        }
    }

    pub fn parse_strict(s: &str) -> Result<Self, EncodingError> {
        match s {
            "xhigh" => Ok(Self::XHigh),
            "high" => Ok(Self::High),
            "low" => Ok(Self::Low),
            "off" => Ok(Self::Off),
            other => Err(EncodingError::UnsupportedReasoningEffort(other.to_string())),
        }
    }

    /// Normalizes OpenAI protocol effort aliases (`none`/`minimal`/`medium`/`max`) alongside
    /// native Qwen4 effort names (`xhigh`/`high`/`low`/`off`).
    pub fn parse_protocol_alias(s: &str) -> Result<Self, EncodingError> {
        match s {
            "none" | "off" => Ok(Self::Off),
            "minimal" | "low" => Ok(Self::Low),
            "medium" | "high" => Ok(Self::High),
            "xhigh" | "max" => Ok(Self::XHigh),
            other => Err(EncodingError::UnsupportedReasoningEffort(other.to_string())),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4EncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct Qwen4ChatEncoder {
    pub strict_arguments: bool,
    pub reorder_tool_results: bool,
}

impl Default for Qwen4ChatEncoder {
    fn default() -> Self {
        Self {
            strict_arguments: true,
            reorder_tool_results: true,
        }
    }
}

impl Qwen4ChatEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mirrors `Qwen4ChatEncoder.normalize_thinking_controls(enable_thinking, reasoning_effort)`.
    pub fn normalize_thinking_controls(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<Qwen4ReasoningEffort, EncodingError> {
        let parsed = match reasoning_effort {
            None => None,
            Some(s) => Some(Qwen4ReasoningEffort::parse_strict(s)?),
        };
        match (enable_thinking, parsed) {
            (None, None) => Ok(Qwen4ReasoningEffort::High),
            (None, Some(e)) => Ok(e),
            (Some(false), None) | (Some(false), Some(Qwen4ReasoningEffort::Off)) => {
                Ok(Qwen4ReasoningEffort::Off)
            }
            (Some(false), Some(_)) => Err(EncodingError::ConflictingThinkingSettings {
                enable_thinking,
                reasoning_effort: reasoning_effort.map(str::to_string),
            }),
            (Some(true), None) => Ok(Qwen4ReasoningEffort::High),
            (Some(true), Some(Qwen4ReasoningEffort::Off)) => {
                Err(EncodingError::ConflictingThinkingSettings {
                    enable_thinking,
                    reasoning_effort: reasoning_effort.map(str::to_string),
                })
            }
            (Some(true), Some(e)) => Ok(e),
        }
    }

    /// Mirrors `Qwen4ChatEncoder.normalize_messages(messages, preserve_thinking=...)`.
    pub fn normalize_messages(
        &self,
        messages: &[Value],
        preserve_thinking: Option<bool>,
    ) -> Result<Vec<Value>, EncodingError> {
        let preserve = preserve_thinking.unwrap_or(true);
        let mut msgs: Vec<Value> = messages.to_vec();

        for m in &mut msgs {
            let obj = m
                .as_object_mut()
                .ok_or_else(|| EncodingError::UnsupportedRole("non-object message".into()))?;
            let role = obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let normalized_role = if role == "developer" {
                obj.insert("role".into(), Value::String("system".into()));
                "system"
            } else {
                role.as_str()
            };
            if !matches!(normalized_role, "system" | "user" | "assistant" | "tool") {
                return Err(EncodingError::UnsupportedRole(normalized_role.to_string()));
            }
            if !obj.contains_key("reasoning_content") {
                if let Some(r) = obj.remove("reasoning") {
                    obj.insert("reasoning_content".into(), r);
                }
            }
        }

        if !preserve {
            let last_user = msgs
                .iter()
                .rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
            if let Some(lu) = last_user {
                for (i, m) in msgs.iter_mut().enumerate() {
                    if i < lu && m.get("role").and_then(Value::as_str) == Some("assistant") {
                        if let Some(obj) = m.as_object_mut() {
                            obj.insert("reasoning_content".into(), Value::Array(Vec::new()));
                        }
                    }
                }
            }
        }

        if self.reorder_tool_results {
            msgs = Self::reorder_tool_results(msgs);
        }
        Ok(msgs)
    }

    /// Mirrors `Qwen4ChatEncoder.encode(messages, tools, ...) -> list[EncodeSegment]`.
    pub fn encode(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: &Qwen4EncodeOptions,
    ) -> Result<Vec<EncodeSegment>, EncodingError> {
        let effort = Self::normalize_thinking_controls(
            opts.enable_thinking,
            opts.reasoning_effort.as_deref(),
        )?;
        let mut msgs = self.normalize_messages(messages, opts.preserve_thinking)?;
        let tools_norm = Self::normalize_tools(tools)?;

        // Always prepend synthetic leading system turn with reasoning effort instruction.
        let mut effort_msg = Map::new();
        effort_msg.insert("role".into(), Value::String("system".into()));
        effort_msg.insert(
            "content".into(),
            Value::String(format!("Reasoning effort is set to {}.", effort.as_str())),
        );
        msgs.insert(0, Value::Object(effort_msg));

        let tools_target = if !tools_norm.is_empty() {
            if msgs
                .first()
                .and_then(|m| m.get("role"))
                .and_then(Value::as_str)
                == Some("system")
            {
                Some(0usize)
            } else {
                let mut empty_sys = Map::new();
                empty_sys.insert("role".into(), Value::String("system".into()));
                empty_sys.insert("content".into(), Value::String(String::new()));
                msgs.insert(0, Value::Object(empty_sys));
                Some(0usize)
            }
        } else {
            None
        };

        let mut segs: Vec<EncodeSegment> = Vec::new();
        for (i, m) in msgs.iter().enumerate() {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            match role {
                "system" => {
                    let t = if tools_target == Some(i) {
                        Some(tools_norm.as_slice())
                    } else {
                        None
                    };
                    self.render_system(&mut segs, m, t)?;
                }
                "user" => self.render_user(&mut segs, m)?,
                "assistant" => {
                    self.render_assistant(&mut segs, m, effort == Qwen4ReasoningEffort::Off)?
                }
                "tool" => self.render_tool(&mut segs, m)?,
                other => return Err(EncodingError::UnsupportedRole(other.to_string())),
            }
        }

        if opts.add_generation_prompt {
            Self::sp(&mut segs, &format!("{IM_START}assistant\n"), "gen", false);
            Self::sp(&mut segs, THINK_O, "gen", false);
            if effort == Qwen4ReasoningEffort::Off {
                Self::sp(&mut segs, THINK_C, "gen", false);
            }
        }

        Ok(segs)
    }

    pub fn render_string(
        &self,
        messages: &[Value],
        tools: Option<&[Value]>,
        opts: &Qwen4EncodeOptions,
    ) -> Result<String, EncodingError> {
        let segs = self.encode(messages, tools, opts)?;
        let mut out = String::new();
        for s in segs {
            out.push_str(&s.text);
        }
        Ok(out)
    }

    pub fn to_tokens<T: SegmentTokenizer>(
        segments: &[EncodeSegment],
        tokenizer: &T,
    ) -> Result<Vec<i32>, EncodingError> {
        let mut ids = Vec::new();
        for s in segments {
            if !s.text.is_empty() {
                ids.extend(tokenizer.tokenize_segment(&s.text, s.allow_special)?);
            }
        }
        Ok(ids)
    }

    pub fn to_tokens_and_labels<T: SegmentTokenizer>(
        segments: &[EncodeSegment],
        tokenizer: &T,
    ) -> Result<(Vec<i32>, Vec<i32>), EncodingError> {
        let mut ids = Vec::new();
        let mut labels = Vec::new();
        for s in segments {
            if !s.text.is_empty() {
                let toks = tokenizer.tokenize_segment(&s.text, s.allow_special)?;
                if s.trainable {
                    labels.extend_from_slice(&toks);
                } else {
                    labels.extend(std::iter::repeat_n(IGNORE_INDEX, toks.len()));
                }
                ids.extend(toks);
            }
        }
        Ok((ids, labels))
    }

    fn sp(segs: &mut Vec<EncodeSegment>, text: &str, tag: &str, trainable: bool) {
        if text.is_empty() {
            return;
        }
        segs.push(EncodeSegment {
            text: text.to_string(),
            allow_special: true,
            trainable,
            tag: tag.to_string(),
        });
    }

    fn dt(segs: &mut Vec<EncodeSegment>, text: &str, tag: &str, trainable: bool) {
        if text.is_empty() {
            return;
        }
        segs.push(EncodeSegment {
            text: text.to_string(),
            allow_special: false,
            trainable,
            tag: tag.to_string(),
        });
    }

    fn render_system(
        &self,
        segs: &mut Vec<EncodeSegment>,
        m: &Value,
        tools_norm: Option<&[Value]>,
    ) -> Result<(), EncodingError> {
        Self::sp(segs, &format!("{IM_START}system\n"), "sys/role", false);
        let mut content_segs = Vec::new();
        self.render_content(&mut content_segs, m.get("content"), "sys/content", false)?;
        let has_content_text = content_segs.iter().any(|s| !s.text.is_empty());
        segs.extend(content_segs);
        if let Some(tools) = tools_norm {
            if !tools.is_empty() {
                if has_content_text {
                    Self::sp(segs, "\n\n", "sys/sep", false);
                }
                Self::render_tools_block(segs, tools);
            }
        }
        Self::sp(segs, &format!("{IM_END}\n"), "sys/role", false);
        Ok(())
    }

    fn render_user(&self, segs: &mut Vec<EncodeSegment>, m: &Value) -> Result<(), EncodingError> {
        Self::sp(segs, &format!("{IM_START}user\n"), "user/role", false);
        self.render_content(segs, m.get("content"), "user/content", false)?;
        Self::sp(segs, &format!("{IM_END}\n"), "user/role", false);
        Ok(())
    }

    fn render_tool(&self, segs: &mut Vec<EncodeSegment>, m: &Value) -> Result<(), EncodingError> {
        Self::sp(segs, &format!("{IM_START}tool\n"), "tool/role", false);
        self.render_content(segs, m.get("content"), "tool/content", false)?;
        Self::sp(segs, &format!("\n{IM_END}\n"), "tool/role", false);
        Ok(())
    }

    fn render_assistant(
        &self,
        segs: &mut Vec<EncodeSegment>,
        m: &Value,
        thinking_off: bool,
    ) -> Result<(), EncodingError> {
        Self::sp(segs, &format!("{IM_START}assistant\n"), "asst/role", false);
        let mut content_block = Vec::new();
        self.render_content(&mut content_block, m.get("content"), "asst/content", true)?;

        // Canonicalize outer data-text boundaries only, stopping at the first special/media segment.
        for seg in &mut content_block {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_start().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }
        for seg in content_block.iter_mut().rev() {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = seg.text.trim_end().to_string();
            if !seg.text.is_empty() {
                break;
            }
        }

        let reasoning_text = Self::reasoning_to_text(m.get("reasoning_content"))
            .trim()
            .to_string();
        Self::sp(segs, THINK_O, "asst/think", false);
        Self::dt(segs, &reasoning_text, "asst/think", true);
        Self::sp(
            segs,
            THINK_C,
            "asst/think",
            !(thinking_off && reasoning_text.is_empty()),
        );

        segs.extend(content_block);
        if let Some(tool_calls) = m.get("tool_calls").and_then(Value::as_array) {
            for tc in tool_calls {
                segs.extend(self.tool_call_segments(tc, true)?);
            }
        }

        Self::sp(segs, IM_END, "asst/role", true);
        Self::sp(segs, "\n", "asst/role", false);
        Ok(())
    }

    fn tool_call_segments(
        &self,
        tc: &Value,
        trainable: bool,
    ) -> Result<Vec<EncodeSegment>, EncodingError> {
        let (name, arguments) = Self::tc_fields(tc);
        let pairs = self.normalize_arguments(arguments)?;
        let mut body = String::new();
        body.push_str("<function=");
        body.push_str(&name);
        body.push_str(">\n");
        for (k, v) in pairs {
            body.push_str("<parameter=");
            body.push_str(&k);
            body.push_str(">\n");
            body.push_str(&Self::as_text(&v));
            body.push_str("\n</parameter>\n");
        }
        body.push_str("</function>\n");
        Ok(vec![
            EncodeSegment {
                text: format!("{TOOL_CALL_O}\n"),
                allow_special: true,
                trainable,
                tag: "tc/open".into(),
            },
            EncodeSegment {
                text: body,
                allow_special: false,
                trainable,
                tag: "tc/body".into(),
            },
            EncodeSegment {
                text: TOOL_CALL_C.into(),
                allow_special: true,
                trainable,
                tag: "tc/close".into(),
            },
        ])
    }

    fn tc_fields(tc: &Value) -> (String, Option<&Value>) {
        if let Some(fn_obj) = tc.get("function").and_then(Value::as_object) {
            let name = fn_obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            return (name, fn_obj.get("arguments"));
        }
        let name = tc
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        (name, tc.get("arguments"))
    }

    fn normalize_arguments(
        &self,
        arguments: Option<&Value>,
    ) -> Result<Vec<(String, Value)>, EncodingError> {
        let Some(arg_val) = arguments else {
            return Ok(Vec::new());
        };
        if arg_val.is_null() {
            return Ok(Vec::new());
        }
        let owned: Value;
        let effective = if let Some(s) = arg_val.as_str() {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            match serde_json::from_str::<Value>(trimmed) {
                Ok(parsed) => {
                    owned = parsed;
                    &owned
                }
                Err(_) => {
                    if self.strict_arguments {
                        return Err(EncodingError::InvalidToolArguments(format!(
                            "tool arguments not valid JSON: {s:?}"
                        )));
                    }
                    return Ok(vec![(String::new(), Value::String(s.to_string()))]);
                }
            }
        } else {
            arg_val
        };

        if let Some(map) = effective.as_object() {
            return Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect());
        }
        if let Some(arr) = effective.as_array() {
            let mut pairs = Vec::new();
            for item in arr {
                if let Some(map) = item.as_object() {
                    for (k, v) in map {
                        pairs.push((k.clone(), v.clone()));
                    }
                } else if self.strict_arguments {
                    return Err(EncodingError::InvalidToolArguments(format!(
                        "list argument element must be dict, got {item}"
                    )));
                }
            }
            return Ok(pairs);
        }
        if self.strict_arguments {
            return Err(EncodingError::InvalidToolArguments(format!(
                "unsupported arguments type: {effective}"
            )));
        }
        Ok(vec![(String::new(), effective.clone())])
    }

    fn tool_call_id_index(tool_calls: Option<&Value>) -> HashMap<String, (usize, Option<String>)> {
        let mut index = HashMap::new();
        let Some(list) = tool_calls.and_then(Value::as_array) else {
            return index;
        };
        for (idx, tc) in list.iter().enumerate() {
            let position = idx + 1;
            let Some(obj) = tc.as_object() else {
                continue;
            };
            let Some(call_id) = obj.get("id") else {
                continue;
            };
            if call_id.is_null() {
                continue;
            }
            let key = match call_id.as_str() {
                Some(s) => s.to_string(),
                None => py_json_dumps(call_id),
            };
            if index.contains_key(&key) {
                continue;
            }
            let name = obj
                .get("function")
                .and_then(Value::as_object)
                .and_then(|f| f.get("name"))
                .or_else(|| obj.get("name"))
                .and_then(Value::as_str)
                .map(str::to_string);
            index.insert(key, (position, name));
        }
        index
    }

    fn reorder_tool_results(messages: Vec<Value>) -> Vec<Value> {
        let mut out = Vec::with_capacity(messages.len());
        let mut id_index: HashMap<String, (usize, Option<String>)> = HashMap::new();
        let n = messages.len();
        let mut i = 0;
        while i < n {
            let role = messages[i]
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("");
            if role == "assistant" {
                id_index = Self::tool_call_id_index(messages[i].get("tool_calls"));
                out.push(messages[i].clone());
                i += 1;
                continue;
            }
            if role != "tool" {
                out.push(messages[i].clone());
                i += 1;
                continue;
            }
            let mut run: Vec<(Option<usize>, usize, Value, Option<String>)> = Vec::new();
            let mut off = 0usize;
            let mut unresolved = false;
            while i < n && messages[i].get("role").and_then(Value::as_str) == Some("tool") {
                let tm = messages[i].clone();
                let cid = tm
                    .get("tool_call_id")
                    .or_else(|| tm.get("id"))
                    .filter(|v| !v.is_null());
                let matched = cid.and_then(|v| {
                    let key = match v.as_str() {
                        Some(s) => s.to_string(),
                        None => py_json_dumps(v),
                    };
                    id_index.get(&key).cloned()
                });
                match matched {
                    None => {
                        unresolved = true;
                        run.push((None, off, tm, None));
                    }
                    Some((pos, name)) => {
                        run.push((Some(pos), off, tm, name));
                    }
                }
                off += 1;
                i += 1;
            }
            if unresolved {
                for (_, _, tm, _) in run {
                    out.push(tm);
                }
            } else {
                run.sort_by_key(|t| (t.0.unwrap_or(usize::MAX), t.1));
                for (_, _, mut tm, name) in run {
                    if let (Some(obj), Some(n)) = (tm.as_object_mut(), name) {
                        obj.insert("tool".into(), Value::String(n.clone()));
                        if obj.contains_key("name") {
                            obj.insert("name".into(), Value::String(n));
                        }
                    }
                    out.push(tm);
                }
            }
        }
        out
    }

    fn as_text(v: &Value) -> String {
        if let Some(s) = v.as_str() {
            s.to_string()
        } else {
            py_json_dumps(v)
        }
    }

    fn reasoning_to_text(reasoning: Option<&Value>) -> String {
        let Some(val) = reasoning else {
            return String::new();
        };
        if val.is_null() {
            return String::new();
        }
        if let Some(s) = val.as_str() {
            return s.to_string();
        }
        if let Some(arr) = val.as_array() {
            let mut out = String::new();
            for part in arr {
                if let Some(s) = part.as_str() {
                    out.push_str(s);
                } else if let Some(obj) = part.as_object() {
                    let ptype = obj.get("type").and_then(Value::as_str);
                    if ptype.is_none() || ptype == Some("text") {
                        if let Some(t) = obj.get("text").and_then(Value::as_str) {
                            out.push_str(t);
                        }
                    } else {
                        out.push_str(&Self::as_text(part));
                    }
                } else {
                    out.push_str(&Self::as_text(part));
                }
            }
            return out;
        }
        Self::as_text(val)
    }

    fn render_tools_block(segs: &mut Vec<EncodeSegment>, tools_norm: &[Value]) {
        Self::sp(
            segs,
            "# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n",
            "tools/prose",
            false,
        );
        for t in tools_norm {
            Self::dt(segs, &py_json_dumps(t), "tools/schema", false);
            Self::sp(segs, "\n", "tools/sep", false);
        }
        Self::sp(
            segs,
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            "tools/prose2",
            false,
        );
        Self::sp(segs, &format!("{TOOL_CALL_O}\n"), "tools/ex", false);
        Self::dt(
            segs,
            "<function={function-name}>\n\
             <parameter={parameter-name}>\n\
             {parameter-value}\n\
             </parameter>\n\
             </function>\n",
            "tools/ex",
            false,
        );
        Self::sp(segs, TOOL_CALL_C, "tools/ex", false);
    }

    fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>, EncodingError> {
        let Some(list) = tools else {
            return Ok(Vec::new());
        };
        if list.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(list.len());
        for t in list {
            let Some(obj) = t.as_object() else {
                return Err(EncodingError::UnsupportedToolSpec(t.to_string()));
            };
            if obj.get("type").and_then(Value::as_str) == Some("function")
                && obj.contains_key("function")
            {
                out.push(t.clone());
            } else if let Some(fn_val) = obj.get("function") {
                let mut m = Map::new();
                m.insert("type".into(), Value::String("function".into()));
                m.insert("function".into(), fn_val.clone());
                out.push(Value::Object(m));
            } else {
                let mut m = Map::new();
                m.insert("type".into(), Value::String("function".into()));
                m.insert("function".into(), t.clone());
                out.push(Value::Object(m));
            }
        }
        Ok(out)
    }

    fn render_content(
        &self,
        segs: &mut Vec<EncodeSegment>,
        content: Option<&Value>,
        tag: &str,
        trainable: bool,
    ) -> Result<(), EncodingError> {
        let Some(val) = content else {
            return Ok(());
        };
        if val.is_null() {
            return Ok(());
        }
        if let Some(s) = val.as_str() {
            Self::dt(segs, s, tag, trainable);
            return Ok(());
        }
        if let Some(arr) = val.as_array() {
            for part in arr {
                if let Some(s) = part.as_str() {
                    Self::dt(segs, s, tag, trainable);
                    continue;
                }
                let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "text" => {
                        let t = part.get("text").and_then(Value::as_str).unwrap_or("");
                        Self::dt(segs, t, tag, trainable);
                    }
                    "image" | "image_url" => {
                        Self::sp(
                            segs,
                            &format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                            &format!("{tag}/image"),
                            false,
                        );
                    }
                    "video" | "video_url" => {
                        Self::sp(
                            segs,
                            &format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                            &format!("{tag}/video"),
                            false,
                        );
                    }
                    "audio" | "audio_url" => {
                        Self::sp(
                            segs,
                            &format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                            &format!("{tag}/audio"),
                            false,
                        );
                    }
                    other => return Err(EncodingError::UnsupportedContentPart(other.to_string())),
                }
            }
            return Ok(());
        }
        Self::dt(segs, &Self::as_text(val), tag, trainable);
        Ok(())
    }
}

/// Formats a `serde_json::Value` identically to Python `json.dumps(v, ensure_ascii=False)`
/// (inserting `", "` and `": "` separators while preserving insertion key order).
pub fn py_json_dumps(v: &Value) -> String {
    let mut out = String::new();
    write_py_json(v, &mut out);
    out
}

fn write_py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(_) => out.push_str(&serde_json::to_string(v).unwrap()),
        Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, val)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap());
                out.push_str(": ");
                write_py_json(val, out);
            }
            out.push('}');
        }
    }
}

/* ============================================================================
 * Assistant Response Token-ID Parser (`parse_assistant_response_ids` +
 * `qwen4_detector.py` Schema-Typed Parameter Coercion)
 * ========================================================================== */

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedAssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ParsedToolCall>,
}

fn toolcall_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)^<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>$")
            .unwrap()
    })
}

fn parameter_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?s)(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>")
            .unwrap()
    })
}

fn schema_type(schema: Option<&Value>) -> Option<String> {
    let obj = schema?.as_object()?;
    if let Some(direct) = obj.get("type") {
        if let Some(s) = direct.as_str() {
            return Some(s.to_ascii_lowercase());
        }
        if let Some(arr) = direct.as_array() {
            return Some(
                arr.iter()
                    .filter_map(Value::as_str)
                    .find(|s| *s != "null")
                    .map(|s| s.to_ascii_lowercase())
                    .unwrap_or_else(|| "null".to_string()),
            );
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(choices) = obj.get(union_key).and_then(Value::as_array) {
            if let Some(found) = choices
                .iter()
                .filter_map(|c| schema_type(Some(c)))
                .find(|t| t != "null")
            {
                return Some(found);
            }
        }
    }
    if obj.contains_key("properties") {
        return Some("object".into());
    }
    if obj.contains_key("items") {
        return Some("array".into());
    }
    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        let non_null: Vec<&Value> = enum_vals.iter().filter(|v| !v.is_null()).collect();
        if non_null.is_empty() {
            return Some("null".into());
        }
        if non_null.iter().all(|v| v.is_string()) {
            return Some("string".into());
        }
        if non_null.iter().all(|v| v.is_boolean()) {
            return Some("boolean".into());
        }
        if non_null.iter().all(|v| v.is_i64() || v.is_u64()) {
            return Some("integer".into());
        }
        if non_null.iter().all(|v| v.is_number()) {
            return Some("number".into());
        }
    }
    None
}

/// Mirrors `qwen4_detector._decode_value(raw, schema)`: preserves `"75001"` as string when schema
/// declares `"type": "string"`, coerces typed JSON scalars/objects/arrays otherwise.
pub fn decode_tool_parameter_value(raw: &str, schema: Option<&Value>) -> Value {
    let kind = schema_type(schema);
    if kind.as_deref() == Some("string") {
        return Value::String(raw.to_string());
    }
    let Ok(val) = serde_json::from_str::<Value>(raw) else {
        return Value::String(raw.to_string());
    };
    match kind.as_deref() {
        Some("integer") => {
            if val.is_i64() || val.is_u64() {
                val
            } else if let Some(f) = val.as_f64() {
                if f.fract() == 0.0 && f.is_finite() {
                    Value::from(f as i64)
                } else {
                    Value::String(raw.to_string())
                }
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("number") => {
            if val.is_number() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if val.is_boolean() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("object") => {
            if val.is_object() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("array") => {
            if val.is_array() {
                val
            } else {
                Value::String(raw.to_string())
            }
        }
        Some("null") => {
            if val.is_null() {
                Value::Null
            } else {
                Value::String(raw.to_string())
            }
        }
        _ => val,
    }
}

fn tool_property_schemas<'a>(function_name: &str, tools: Option<&'a [Value]>) -> Option<&'a Map<String, Value>> {
    let list = tools?;
    for tool in list {
        let obj = tool.as_object()?;
        let func = if obj.get("type").and_then(Value::as_str) == Some("function") {
            obj.get("function").and_then(Value::as_object)
        } else {
            obj.get("function").and_then(Value::as_object).or(Some(obj))
        };
        if let Some(f) = func {
            if f.get("name").and_then(Value::as_str) == Some(function_name) {
                return f
                    .get("parameters")
                    .and_then(|p| p.get("properties"))
                    .and_then(Value::as_object);
            }
        }
    }
    None
}

fn parse_parameters(body: &str, schemas: Option<&Map<String, Value>>) -> Map<String, Value> {
    let mut args = Map::new();
    for cap in parameter_regex().captures_iter(body) {
        let key = cap.name("key").map(|m| m.as_str()).unwrap_or("");
        let raw_val = cap.name("value").map(|m| m.as_str()).unwrap_or("");
        let prop_schema = schemas.and_then(|m| m.get(key));
        args.insert(key.to_string(), decode_tool_parameter_value(raw_val, prop_schema));
    }
    args
}

/// Mirrors `encoding_qwen4.parse_assistant_response_ids(token_ids, tokenizer)` with optional
/// `qwen4_detector.py` schema-typed parameter coercion (`tools`).
pub fn parse_assistant_response_ids<T: SegmentTokenizer>(
    token_ids: &[i32],
    tokenizer: &T,
    tools: Option<&[Value]>,
) -> Result<ParsedAssistantResponse, EncodingError> {
    let resolve_ctrl = |tag: &str| -> Result<i32, EncodingError> {
        let enc = tokenizer.tokenize_segment(tag, true)?;
        if enc.len() != 1 {
            return Err(EncodingError::Tokenizer(format!(
                "{tag:?} must encode to one control token ID"
            )));
        }
        Ok(enc[0])
    };
    let id_think_o = resolve_ctrl(THINK_O)?;
    let id_think_c = resolve_ctrl(THINK_C)?;
    let id_tc_o = resolve_ctrl(TOOL_CALL_O)?;
    let id_tc_c = resolve_ctrl(TOOL_CALL_C)?;
    let id_im_end = resolve_ctrl(IM_END)?;

    let ids = match token_ids.iter().position(|&x| x == id_im_end) {
        Some(end) => &token_ids[..end],
        None => token_ids,
    };

    let close_after = |tag_name: &str, tag_id: i32, from: usize| -> Result<usize, EncodingError> {
        ids[from..]
            .iter()
            .position(|&x| x == tag_id)
            .map(|rel| from + rel)
            .ok_or_else(|| {
                EncodingError::IncompleteAssistantBlock(format!("missing {tag_name} control ID"))
            })
    };

    let mut reasoning = None;
    let mut start = 0usize;
    if ids.first() == Some(&id_think_o) {
        let close = close_after(THINK_C, id_think_c, 1)?;
        reasoning = Some(tokenizer.decode(&ids[1..close])?);
        start = close + 1;
    }

    let first_tc = ids[start..]
        .iter()
        .position(|&x| x == id_tc_o)
        .map(|rel| start + rel)
        .unwrap_or(ids.len());
    let prefix = tokenizer.decode(&ids[start..first_tc])?;
    let content = if prefix.is_empty() { None } else { Some(prefix) };

    let mut tool_calls = Vec::new();
    let mut pos = first_tc;
    while pos < ids.len() {
        let close = close_after(TOOL_CALL_C, id_tc_c, pos + 1)?;
        let inner = tokenizer.decode(&ids[pos + 1..close])?;
        let full = format!("{TOOL_CALL_O}{inner}{TOOL_CALL_C}");
        let caps = toolcall_regex().captures(&full).ok_or_else(|| {
            EncodingError::InvalidToolCallMarkup("invalid tool-call function/parameter markup".into())
        })?;
        let name = caps.name("name").map(|m| m.as_str()).unwrap_or("").to_string();
        let body = caps.name("body").map(|m| m.as_str()).unwrap_or("");
        let schemas = tool_property_schemas(&name, tools);
        let arguments = parse_parameters(body, schemas);
        tool_calls.push(ParsedToolCall { name, arguments });

        pos = ids[close + 1..]
            .iter()
            .position(|&x| x == id_tc_o)
            .map(|rel| close + 1 + rel)
            .unwrap_or(ids.len());
    }

    Ok(ParsedAssistantResponse {
        reasoning_content: reasoning,
        content,
        tool_calls,
    })
}
