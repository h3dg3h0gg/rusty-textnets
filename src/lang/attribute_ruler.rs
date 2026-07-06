//! The `attribute_ruler` pipeline component, applying the exported
//! `en_core_web_sm` patterns (`data/attribute_ruler.json`): the PTB→UD tag
//! map plus morphology rules.
//!
//! Semantics mirror `AttributeRuler.__call__`: all matches are found
//! against the tagger's output first, then applied in pattern order (later
//! patterns override earlier ones for the same token).
//!
//! With the dependency parser (Phase 2) all patterns apply, including the
//! 13 `DEP`-conditioned ones (pronoun case features, determiners-as-
//! pronouns, main-verb *do/have*, adverbial *but*).

use std::sync::OnceLock;

use fancy_regex::Regex;

use super::{Morph, Pos, Token};

enum StrCond {
    Eq(String),
    In(Vec<String>),
    NotIn(Vec<String>),
    Regex(Regex),
}

impl StrCond {
    fn parse(v: &serde_json::Value) -> Option<StrCond> {
        if let Some(s) = v.as_str() {
            return Some(StrCond::Eq(s.to_string()));
        }
        if let Some(obj) = v.as_object() {
            if let Some(arr) = obj.get("IN").and_then(|x| x.as_array()) {
                return Some(StrCond::In(
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect(),
                ));
            }
            if let Some(arr) = obj.get("NOT_IN").and_then(|x| x.as_array()) {
                return Some(StrCond::NotIn(
                    arr.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect(),
                ));
            }
            if let Some(re) = obj.get("REGEX").and_then(|x| x.as_str()) {
                // The pattern data is embedded at compile time, so a
                // pattern the regex engine cannot compile is a data bug:
                // fail loudly at load rather than silently dropping the
                // condition (which would make the pattern over-match).
                return Some(StrCond::Regex(Regex::new(re).unwrap_or_else(|e| {
                    panic!("attribute_ruler.json REGEX {re:?} failed to compile: {e}")
                })));
            }
        }
        None
    }

    fn matches(&self, value: &str) -> bool {
        match self {
            StrCond::Eq(s) => s == value,
            StrCond::In(items) => items.iter().any(|s| s == value),
            StrCond::NotIn(items) => !items.iter().any(|s| s == value),
            // Backtracking-limit errors count as "no match" (asserts in
            // debug builds); see `lex_attrs::re_ok`.
            StrCond::Regex(re) => super::lex_attrs::re_ok(re.is_match(value)).unwrap_or(false),
        }
    }
}

struct TokCond {
    tag: Option<StrCond>,
    lower: Option<StrCond>,
    dep: Option<StrCond>,
    /// IS_SPACE condition value, if present.
    is_space: Option<bool>,
}

/// Attributes a pattern can set. The exported `en_core_web_sm` rules also
/// contain one `DEP`-setting pattern, which is intentionally not modeled:
/// its only trigger condition is `IS_SPACE: true`, and whitespace tokens
/// never survive tokenization here, so it can never fire.
struct RulerAttrs {
    pos: Option<Pos>,
    morph: Option<Morph>,
    lemma: Option<String>,
    tag: Option<String>,
}

struct RulerPattern {
    /// Alternative token-sequence patterns (any may match).
    patterns: Vec<Vec<TokCond>>,
    attrs: RulerAttrs,
    /// Index of the token within the matched span that receives the attrs.
    index: i64,
}

static PATTERNS: OnceLock<Vec<RulerPattern>> = OnceLock::new();

fn patterns() -> &'static [RulerPattern] {
    PATTERNS.get_or_init(|| {
        let raw: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/data/attribute_ruler.json"
        )))
        .expect("parse attribute_ruler.json");
        raw.as_array()
            .expect("pattern array")
            .iter()
            .map(|p| {
                let patterns = p["patterns"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|tp| {
                        tp.as_array()
                            .unwrap()
                            .iter()
                            .map(|tok| TokCond {
                                tag: tok.get("TAG").and_then(StrCond::parse),
                                lower: tok.get("LOWER").and_then(StrCond::parse),
                                dep: tok.get("DEP").and_then(StrCond::parse),
                                is_space: tok.get("IS_SPACE").and_then(|v| v.as_bool()),
                            })
                            .collect()
                    })
                    .collect();
                let a = &p["attrs"];
                RulerPattern {
                    patterns,
                    attrs: RulerAttrs {
                        pos: a.get("POS").and_then(|v| v.as_str()).map(Pos::from_upos),
                        morph: a.get("MORPH").and_then(|v| v.as_str()).map(Morph::parse),
                        lemma: a.get("LEMMA").and_then(|v| v.as_str()).map(String::from),
                        tag: a.get("TAG").and_then(|v| v.as_str()).map(String::from),
                    },
                    index: p["index"].as_i64().unwrap_or(0),
                }
            })
            .collect()
    })
}

fn cond_matches(cond: &TokCond, tok: &Token, tok_lower: &str) -> bool {
    if let Some(dep) = &cond.dep {
        if !dep.matches(&tok.dep) {
            return false;
        }
    }
    if let Some(want) = cond.is_space {
        // Whitespace tokens never survive tokenization here.
        if want {
            return false;
        }
    }
    if let Some(tag) = &cond.tag {
        if !tag.matches(&tok.tag) {
            return false;
        }
    }
    if let Some(lower) = &cond.lower {
        if !lower.matches(tok_lower) {
            return false;
        }
    }
    true
}

/// Apply the attribute ruler: set POS / MORPH / TAG and record LEMMA
/// overrides (the lemmatizer only fills lemmas that are still unset,
/// mirroring `overwrite=False`).
///
/// Matches are computed against the incoming tag/lower values before any
/// are applied, mirroring `match()` + `set_annotations()`.
pub fn apply(tokens: &mut [Token]) -> Vec<Option<String>> {
    let pats = patterns();
    // Lowercase each token once (LOWER conditions run per pattern × token).
    let lowers: Vec<String> = tokens.iter().map(|t| t.lower()).collect();
    // (pattern order, start, span len) for every match.
    let mut matches: Vec<(usize, usize, usize)> = Vec::new();
    for (pi, pat) in pats.iter().enumerate() {
        for alt in &pat.patterns {
            if alt.is_empty() {
                continue;
            }
            for start in 0..tokens.len().saturating_sub(alt.len() - 1) {
                if alt.iter().enumerate().all(|(j, cond)| {
                    cond_matches(cond, &tokens[start + j], &lowers[start + j])
                }) {
                    matches.push((pi, start, alt.len()));
                }
            }
        }
    }
    matches.sort();

    let mut lemma_overrides: Vec<Option<String>> = vec![None; tokens.len()];
    for (pi, start, len) in matches {
        let pat = &pats[pi];
        // Span indexing, possibly negative (mirrors `span[index]`).
        let idx = if pat.index < 0 {
            let i = len as i64 + pat.index;
            if i < 0 {
                continue;
            }
            start + i as usize
        } else {
            if pat.index as usize >= len {
                continue;
            }
            start + pat.index as usize
        };
        let tok = &mut tokens[idx];
        if let Some(pos) = pat.attrs.pos {
            tok.pos = pos;
        }
        if let Some(morph) = &pat.attrs.morph {
            tok.morph = morph.clone();
        }
        if let Some(tag) = &pat.attrs.tag {
            tok.tag = tag.clone();
        }
        if let Some(lemma) = &pat.attrs.lemma {
            lemma_overrides[idx] = Some(lemma.clone());
        }
    }
    lemma_overrides
}
