//! Lexical feature extraction for the neural tagger, mirroring
//! `doc.to_array([NORM, PREFIX, SUFFIX, SHAPE, SPACY, IS_SPACE])`.
//!
//! String-valued attributes are converted to spaCy string-store ids
//! (MurmurHash64A, seed 1); the two boolean columns are 0/1.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::murmur::hash_string;

/// Number of feature columns.
pub const N_FEATURES: usize = 6;

struct Norms {
    base: HashMap<String, String>,
    lexeme: HashMap<String, String>,
}

static NORMS: OnceLock<Norms> = OnceLock::new();

fn norms() -> &'static Norms {
    NORMS.get_or_init(|| {
        let raw: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/data/norms.json"
        )))
        .expect("parse norms.json");
        let to_map = |v: &serde_json::Value| -> HashMap<String, String> {
            v.as_object()
                .unwrap()
                .iter()
                .map(|(k, val)| (k.clone(), val.as_str().unwrap().to_string()))
                .collect()
        };
        Norms {
            base: to_map(&raw["base_norms"]),
            lexeme: to_map(&raw["lexeme_norm"]),
        }
    })
}

/// Resolve a token's NORM (mirrors `Token.norm_` with the vocab's NORM
/// getter, `util.add_lookups(lower, BASE_NORMS, lexeme_norm)`):
/// 1. a NORM set by the tokenizer special case that produced the token,
/// 2. else spaCy's `BASE_NORMS` (punctuation normalizations),
/// 3. else the vocab's `lexeme_norm` table, keyed by the exact orth,
/// 4. else the lowercase form.
pub fn norm(text: &str, special_norm: Option<&str>) -> String {
    if let Some(n) = special_norm {
        return n.to_string();
    }
    let n = norms();
    if let Some(v) = n.base.get(text) {
        return v.clone();
    }
    if let Some(v) = n.lexeme.get(text) {
        return v.clone();
    }
    text.to_lowercase()
}

/// Mirrors spaCy's `PREFIX` lexical attribute: the first character.
pub fn prefix(text: &str) -> String {
    text.chars().take(1).collect()
}

/// Mirrors spaCy's `SUFFIX` lexical attribute: the last three characters.
pub fn suffix(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let start = chars.len().saturating_sub(3);
    chars[start..].iter().collect()
}

/// Mirrors `spacy.lang.lex_attrs.word_shape`, including Python's
/// `str.isalpha()`/`str.isdigit()` semantics (`²` is a digit, `Ⓐ` is not
/// a letter) — the SHAPE feeds the tagger's Bloom embeddings, so char
/// classification must match CPython exactly.
pub fn word_shape(text: &str) -> String {
    if text.chars().count() >= 100 {
        return "LONG".to_string();
    }
    let mut shape = String::new();
    let mut last: Option<char> = None;
    let mut seq = 0;
    for c in text.chars() {
        let shape_char: char = if super::lex_attrs::py_is_alpha_char(c) {
            if c.is_uppercase() { 'X' } else { 'x' }
        } else if super::lex_attrs::py_is_digit_char(c) {
            'd'
        } else {
            c
        };
        if last == Some(shape_char) {
            seq += 1;
        } else {
            seq = 0;
            last = Some(shape_char);
        }
        if seq < 4 {
            shape.push(shape_char);
        }
    }
    shape
}

/// Compute the six feature values for one token.
///
/// `special_norm` is the NORM carried by the tokenizer special case (if
/// any); `trailing_space` mirrors the `SPACY` attribute.
pub fn token_features(
    text: &str,
    special_norm: Option<&str>,
    trailing_space: bool,
) -> [u64; N_FEATURES] {
    [
        hash_string(&norm(text, special_norm)),
        hash_string(&prefix(text)),
        hash_string(&suffix(text)),
        hash_string(&word_shape(text)),
        trailing_space as u64,
        0, // IS_SPACE: whitespace never survives tokenization here
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_word_shape() {
        assert_eq!(word_shape("Apple"), "Xxxxx");
        assert_eq!(word_shape("Aaaaaaaaple"), "Xxxxx"); // capped at 4 repeats
        assert_eq!(word_shape("3:56"), "d:dd");
        assert_eq!(word_shape("don't"), "xxx'x");
        assert_eq!(word_shape("COVID-19"), "XXXX-dd");
        // Python str.isdigit/isalpha parity (spaCy shapes these the same).
        assert_eq!(word_shape("m\u{b2}"), "xd"); // m² — ² isdigit in Python
        assert_eq!(word_shape("\u{24b6}b"), "\u{24b6}x"); // Ⓐ is not isalpha
    }

    #[test]
    fn test_prefix_suffix() {
        assert_eq!(prefix("Moon"), "M");
        assert_eq!(suffix("Moon"), "oon");
        assert_eq!(suffix("at"), "at");
        assert_eq!(prefix("東京"), "東");
        assert_eq!(suffix("東京"), "東京");
    }
}
