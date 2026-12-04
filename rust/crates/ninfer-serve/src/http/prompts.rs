//! Question text copied from the C++ System One and rerank builders.
//! The chat wrapper around these strings is the Qwen4 encoder, not the C++ Jinja template.

pub const RERANK_KEYS: [&str; 4] = ["exact", "substitute", "complement", "irrelevant"];

pub const RERANK_DESCRIPTIONS: [&str; 4] = [
    "Document answers the query directly / is an exact match",
    "Document is a useful near-match or substitute answer",
    "Document is related / complementary but not sufficient alone",
    "Document is unrelated to the query",
];

pub const RERANK_WEIGHTS: [f64; 4] = [1.0, 0.6, 0.25, 0.0];

pub fn choice_label(index: usize) -> Option<char> {
    match index {
        0..=25 => Some((b'A' + index as u8) as char),
        26..=51 => Some((b'a' + (index as u8 - 26)) as char),
        52..=61 => Some((b'0' + (index as u8 - 52)) as char),
        _ => None,
    }
}

pub fn single_printable_ascii(key: &str) -> bool {
    let mut chars = key.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_graphic() && chars.next().is_none())
}

pub fn choice_prompt(instructions: &str, options: &[ChoiceOption]) -> String {
    let mut prompt = format!("Question: {instructions}\n\nOptions:\n");
    for option in options {
        prompt.push_str("- ");
        prompt.push_str(&option.label);
        if option.key != option.label {
            prompt.push_str(": [");
            prompt.push_str(&option.key);
            prompt.push(']');
            if !option.description.is_empty() {
                prompt.push(' ');
                prompt.push_str(&option.description);
            }
        } else if !option.description.is_empty() {
            prompt.push_str(": ");
            prompt.push_str(&option.description);
        }
        prompt.push('\n');
    }
    let closer = if options.len() <= 26 {
        "\nSelect the best option. Answer with only the option letter:\n"
    } else {
        "\nSelect the best option. Answer with only the option letter or digit:\n"
    };
    prompt.push_str(closer);
    prompt
}

pub fn noul_prompt(instructions: &str, yes: &str, no: &str) -> String {
    let mut prompt = format!("Question: {instructions}\n");
    if !yes.is_empty() || !no.is_empty() {
        prompt.push_str("\nCriteria:\n");
        if !yes.is_empty() {
            prompt.push_str("- Yes: ");
            prompt.push_str(yes);
            prompt.push('\n');
        }
        if !no.is_empty() {
            prompt.push_str("- No: ");
            prompt.push_str(no);
            prompt.push('\n');
        }
    }
    prompt.push_str("\nAnswer with only Yes or No:\n");
    prompt
}

pub fn score_prompt(instructions: &str, levels: &[String]) -> String {
    let mut prompt = format!("Question: {instructions}\n\nRating levels:\n");
    for (level, text) in levels.iter().enumerate() {
        prompt.push_str(&format!("- {level}: {text}\n"));
    }
    prompt.push_str("\nSelect the rating level that best applies. Answer with only the level number:\n");
    prompt
}

pub fn rerank_instructions(document: &str) -> String {
    format!("How relevant is this document to the query?\n\nDocument:\n{document}")
}

pub fn evaluation_state(state: &str) -> String {
    format!("You are an evaluation assistant. State to evaluate:\n{state}")
}

pub fn rerank_options() -> Vec<ChoiceOption> {
    RERANK_KEYS
        .iter()
        .zip(RERANK_DESCRIPTIONS)
        .enumerate()
        .map(|(index, (key, description))| ChoiceOption {
            key: (*key).to_string(),
            label: choice_label(index).unwrap().to_string(),
            description: (*description).to_string(),
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoiceOption {
    pub key: String,
    pub label: String,
    pub description: String,
}

pub fn relevance(probabilities: &[f64], weights: [f64; 4]) -> f64 {
    probabilities.iter().zip(weights).map(|(p, w)| p * w).sum()
}

pub fn softmax_temperature(scores: &[f64], temperature: f64) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    if scores.len() == 1 {
        return vec![1.0];
    }
    let max = scores.iter().copied().filter(|value| value.is_finite()).fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<f64> = scores
        .iter()
        .map(|score| {
            if score.is_finite() {
                ((score - max) / temperature).exp()
            } else {
                0.0
            }
        })
        .collect();
    let sum: f64 = probs.iter().sum();
    if sum > 0.0 {
        for prob in &mut probs {
            *prob /= sum;
        }
    } else {
        let uniform = 1.0 / probs.len() as f64;
        probs.fill(uniform);
    }
    probs
}

pub fn probabilities(logprobs: &[f64]) -> Vec<f64> {
    if logprobs.is_empty() {
        return Vec::new();
    }
    if logprobs.len() == 1 {
        return vec![1.0];
    }
    let mut probs: Vec<f64> = logprobs.iter().map(|lp| lp.exp()).collect();
    let sum: f64 = probs.iter().sum();
    if sum > 0.0 {
        for prob in &mut probs {
            *prob /= sum;
        }
    } else {
        let uniform = 1.0 / probs.len() as f64;
        probs.fill(uniform);
    }
    probs
}

pub fn choice_confidence(probabilities: &[f64]) -> f64 {
    let n = probabilities.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return 1.0;
    }
    let max_p = probabilities.iter().copied().fold(0.0_f64, f64::max);
    (((n as f64) * max_p - 1.0) / (n as f64 - 1.0)).clamp(0.0, 1.0)
}

pub fn expected_score(probabilities: &[f64]) -> f64 {
    probabilities.iter().enumerate().map(|(i, p)| i as f64 * p).sum()
}

pub fn score_confidence(probabilities: &[f64]) -> f64 {
    let n = probabilities.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return 1.0;
    }
    let mode = probabilities
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let spread: f64 = probabilities
        .iter()
        .enumerate()
        .map(|(level, p)| {
            let distance = level.abs_diff(mode) as f64;
            p * distance
        })
        .sum();
    let uniform = ((n * n) / 4) as f64 / n as f64;
    if uniform == 0.0 {
        return 1.0;
    }
    (1.0 - spread / uniform).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rerank_prompt_keeps_class_order_and_one_document() {
        let options = rerank_options();
        let prompt = choice_prompt(&rerank_instructions("alpha passage"), &options);
        let exact = prompt.find("exact match").unwrap();
        let substitute = prompt.find("substitute answer").unwrap();
        let complement = prompt.find("complementary").unwrap();
        let irrelevant = prompt.find("unrelated").unwrap();
        assert!(exact < substitute && substitute < complement && complement < irrelevant);
        assert!(prompt.contains("alpha passage"));
        assert!(!prompt.contains("beta passage"));
        assert!(prompt.contains("- A: [exact] "));
        assert!(prompt.contains("Answer with only the option letter:"));
    }
}
