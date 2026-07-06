//! The spaCy tokenization algorithm with the real `en_core_web_sm` rules.
//!
//! Port of the algorithm in `spacy/tokenizer.pyx` (`_split_affixes` /
//! `_attach_tokens` / `_apply_special_cases`, kept in sync with the
//! documented `Tokenizer.explain`), using the special-case rules and
//! prefix/suffix/infix patterns extracted verbatim from the live English
//! pipeline (`data/tokenizer_exceptions.json`, `data/tokenizer_patterns.json`).
//!
//! Three subtleties beyond the published pseudo-code are ported:
//!
//! 1. An infix match at the very start of a substring does not split
//!    (`_attach_tokens`: `if infix_start == start_before_infixes: continue`).
//! 2. A **zero-width** infix match at any later position *is* a split
//!    point that emits no infix token — French/Italian/Catalan elision
//!    (`dell'avvocato` → `dell'`, `avvocato`) is implemented in spaCy as
//!    lookaround-only infix patterns.
//! 3. After tokenization, a *special-case matcher* re-merges consecutive
//!    tokens whose sequence equals the affix-split form of a special case
//!    (e.g. `Truly:)` → `Truly`, `:`, `)` → `Truly`, `:)`), mirroring
//!    `_apply_special_cases` with the default `faster_heuristics`.
//!
//! Special-case pieces carry their `NORM` overrides
//! (`data/tokenizer_norms.json`), used by the tagger's feature extraction.
//!
//! Whitespace handling deliberately differs from spaCy (see the note on
//! [`super`]): whitespace runs never become tokens, and the final token of
//! a text never carries the `SPACY` flag even if the raw text ends with a
//! space. Texts are split on Python's `str.split()` whitespace set
//! (which includes U+001C–U+001F, unlike `char::is_whitespace`).

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use fancy_regex::Regex;

use super::lex_attrs::{py_is_space_char, re_ok, url_match_regex};

/// One tokenized piece: the token text, an optional NORM override from the
/// special case that produced it, and whether it is followed by whitespace
/// (spaCy's `SPACY` attribute).
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// Token text.
    pub text: String,
    /// NORM override from a tokenizer special case, if any.
    pub norm: Option<String>,
    /// Is the token followed by whitespace?
    pub trailing_space: bool,
}

impl Piece {
    fn plain(text: impl Into<String>) -> Self {
        Piece {
            text: text.into(),
            norm: None,
            trailing_space: false,
        }
    }
}

/// Tokenizer with spaCy-compatible behaviour.
pub struct SpacyTokenizer {
    special: &'static HashMap<String, Vec<String>>,
    special_norms: &'static HashMap<String, Vec<Option<String>>>,
    prefix: &'static Regex,
    suffix: &'static Regex,
    infix: &'static Regex,
    url_match: Option<&'static Regex>,
    token_match: Option<&'static Regex>,
    /// Special-matcher patterns: first piece → [(affix-split pieces, key)].
    special_patterns: Option<&'static SpecialPatterns>,
}

/// Special-matcher patterns: first piece → [(affix-split pieces, key)].
type SpecialPatterns = HashMap<String, Vec<(Vec<String>, String)>>;

struct TokenizerData {
    special: HashMap<String, Vec<String>>,
    special_norms: HashMap<String, Vec<Option<String>>>,
    prefix: Regex,
    suffix: Regex,
    infix: Regex,
}

static DATA: OnceLock<TokenizerData> = OnceLock::new();
static EMPTY_SPECIAL: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();
static EMPTY_NORMS: OnceLock<HashMap<String, Vec<Option<String>>>> = OnceLock::new();
static SPECIAL_PATTERNS: OnceLock<SpecialPatterns> = OnceLock::new();

fn data() -> &'static TokenizerData {
    DATA.get_or_init(|| {
        let special: HashMap<String, Vec<String>> = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/data/tokenizer_exceptions.json"
        )))
        .expect("parse tokenizer_exceptions.json");
        let special_norms: HashMap<String, Vec<Option<String>>> =
            serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/data/tokenizer_norms.json"
            )))
            .expect("parse tokenizer_norms.json");
        let patterns: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/data/tokenizer_patterns.json"
        )))
        .expect("parse tokenizer_patterns.json");
        let compile = |key: &str| -> Regex {
            let p = patterns[key].as_str().expect("pattern string");
            Regex::new(&p.replace("(?u)", "")).unwrap_or_else(|e| panic!("{key} regex: {e}"))
        };
        TokenizerData {
            special,
            special_norms,
            prefix: compile("prefix"),
            suffix: compile("suffix"),
            infix: compile("infix"),
        }
    })
}

/// Build the special-matcher patterns (mirrors `add_special_case`: a pattern
/// is registered for special strings that hit affix or infix rules; the
/// pattern is the special string's affix-split tokenization).
fn special_patterns() -> &'static SpecialPatterns {
    SPECIAL_PATTERNS.get_or_init(|| {
        let d = data();
        // A tokenizer with specials and the merge pass disabled, used to
        // compute each special string's affix-split form (mirrors
        // `_tokenize_affixes(string, False)`).
        let plain = SpacyTokenizer {
            special: EMPTY_SPECIAL.get_or_init(HashMap::new),
            special_norms: EMPTY_NORMS.get_or_init(HashMap::new),
            prefix: &d.prefix,
            suffix: &d.suffix,
            infix: &d.infix,
            url_match: url_match_regex(),
            token_match: None,
            special_patterns: None,
        };
        build_special_patterns(&plain, d.special.keys())
    })
}

/// Build the special-matcher patterns for a set of special-case keys,
/// using `plain` (a tokenizer with specials disabled) to compute each
/// key's affix-split form (mirrors `_tokenize_affixes(string, False)`).
fn build_special_patterns<'a>(
    plain: &SpacyTokenizer,
    keys: impl Iterator<Item = &'a String>,
) -> SpecialPatterns {
    let mut by_first: SpecialPatterns = HashMap::new();
    for key in keys {
        if key.trim().is_empty() {
            continue;
        }
        if !plain.special_hits_affix(key) {
            continue;
        }
        let pieces: Vec<String> = plain
            .tokenize_chunk(key)
            .into_iter()
            .map(|p| p.text)
            .collect();
        if pieces.is_empty() {
            continue;
        }
        by_first
            .entry(pieces[0].clone())
            .or_default()
            .push((pieces, key.clone()));
    }
    by_first
}

/// The English tokenizer (special cases + English punctuation rules).
pub fn english() -> SpacyTokenizer {
    let d = data();
    SpacyTokenizer {
        special: &d.special,
        special_norms: &d.special_norms,
        prefix: &d.prefix,
        suffix: &d.suffix,
        infix: &d.infix,
        url_match: url_match_regex(),
        token_match: None,
        special_patterns: Some(special_patterns()),
    }
}

/// Per-language blank tokenizer data (mirrors `spacy.blank(lang)`),
/// extracted from every spaCy language (`data/blank_langs.json`). Fields
/// identical to the base config are omitted in the data file.
struct BlankLang {
    special: HashMap<String, Vec<String>>,
    special_norms: HashMap<String, Vec<Option<String>>>,
    prefix: Option<Regex>,
    suffix: Option<Regex>,
    infix: Option<Regex>,
    token_match: Option<Regex>,
    special_patterns: OnceLock<SpecialPatterns>,
    num_words: std::collections::HashSet<String>,
    /// Ordinal words, for languages whose `like_num` consults them (all
    /// 24 exporting languages do, via a membership test).
    ordinal_words: std::collections::HashSet<String>,
}

static BLANK_RAW: OnceLock<serde_json::Value> = OnceLock::new();
static BLANK_LANGS: OnceLock<std::sync::Mutex<HashMap<String, &'static BlankLang>>> =
    OnceLock::new();

fn blank_raw() -> &'static serde_json::Value {
    BLANK_RAW.get_or_init(|| {
        // With `english-only`, the 5.3MB blank-language table is not embedded;
        // no `spacy.blank(lang)` pipelines are available (English's trained
        // pipeline does not use them).
        #[cfg(feature = "english-only")]
        {
            serde_json::Value::Object(serde_json::Map::new())
        }
        #[cfg(not(feature = "english-only"))]
        {
            serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/data/blank_langs.json"
            )))
            .expect("parse blank_langs.json")
        }
    })
}

/// Does spaCy define a blank pipeline for this language code?
pub fn known_blank_lang(lang: &str) -> bool {
    blank_raw().get(lang).is_some()
}

/// Build (or fetch the cached) blank-language data, returning an error if
/// any of the language's regex patterns fails to compile under
/// fancy-regex. `Ok(None)` means the language is unknown.
fn try_blank_lang(lang: &str) -> Result<Option<&'static BlankLang>, String> {
    let registry = BLANK_LANGS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    {
        let reg = registry.lock().unwrap();
        if let Some(&entry) = reg.get(lang) {
            return Ok(Some(entry));
        }
    }
    let Some(raw) = blank_raw().get(lang) else {
        return Ok(None);
    };
    let compile = |key: &str| -> Result<Option<Regex>, String> {
        match raw.get(key).and_then(|v| v.as_str()) {
            None => Ok(None),
            Some(p) => Regex::new(&p.replace("(?u)", ""))
                .map(Some)
                .map_err(|e| format!("'{lang}' {key} pattern: {e}")),
        }
    };
    let word_set = |key: &str| -> std::collections::HashSet<String> {
        raw.get(key)
            .and_then(|v| v.as_array().cloned())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default()
    };
    let special: HashMap<String, Vec<String>> = raw
        .get("exceptions")
        .map(|v| serde_json::from_value(v.clone()).expect("exceptions"))
        .unwrap_or_default();
    let special_norms: HashMap<String, Vec<Option<String>>> = raw
        .get("norms")
        .map(|v| serde_json::from_value(v.clone()).expect("norms"))
        .unwrap_or_default();
    let entry: &'static BlankLang = Box::leak(Box::new(BlankLang {
        special,
        special_norms,
        prefix: compile("prefix")?,
        suffix: compile("suffix")?,
        infix: compile("infix")?,
        token_match: compile("token_match")?,
        special_patterns: OnceLock::new(),
        num_words: word_set("num_words"),
        ordinal_words: word_set("ordinal_words"),
    }));
    // Build the special-case matcher patterns with this language's rules.
    let plain = SpacyTokenizer {
        special: EMPTY_SPECIAL.get_or_init(HashMap::new),
        special_norms: EMPTY_NORMS.get_or_init(HashMap::new),
        prefix: entry.prefix.as_ref().unwrap_or(&data().prefix),
        suffix: entry.suffix.as_ref().unwrap_or(&data().suffix),
        infix: entry.infix.as_ref().unwrap_or(&data().infix),
        url_match: url_match_regex(),
        token_match: entry.token_match.as_ref(),
        special_patterns: None,
    };
    let by_first = build_special_patterns(&plain, entry.special.keys());
    let _ = entry.special_patterns.set(by_first);
    let mut reg = registry.lock().unwrap();
    let entry = *reg.entry(lang.to_string()).or_insert(entry);
    Ok(Some(entry))
}

fn blank_lang(lang: &str) -> Option<&'static BlankLang> {
    try_blank_lang(lang).ok().flatten()
}

/// Compile and cache a blank language's tokenizer data (including its
/// regex patterns), so that a pattern fancy-regex cannot compile surfaces
/// as an error at [`Nlp::load`](super::Nlp::load) time instead of a panic
/// on the first `process` call. Returns `Ok(false)` for unknown codes.
pub(crate) fn ensure_blank(lang: &str) -> Result<bool, String> {
    try_blank_lang(lang).map(|entry| entry.is_some())
}

/// Number words for a blank language, if spaCy defines them.
pub fn blank_num_words(lang: &str) -> Option<&'static std::collections::HashSet<String>> {
    blank_lang(lang).map(|e| &e.num_words)
}

/// Ordinal words for a blank language, if spaCy defines them. Every
/// language exporting this table checks it by membership in its
/// `like_num` (verified against spaCy 3.8.14 sources).
pub fn blank_ordinal_words(lang: &str) -> Option<&'static std::collections::HashSet<String>> {
    blank_lang(lang).map(|e| &e.ordinal_words)
}

/// A "blank" tokenizer (mirrors `spacy.blank(lang)`): the language's own
/// punctuation rules and tokenizer exceptions where spaCy defines them,
/// otherwise the base config.
pub fn blank(lang: &str) -> SpacyTokenizer {
    let d = data();
    match blank_lang(lang) {
        Some(entry) => SpacyTokenizer {
            special: &entry.special,
            special_norms: &entry.special_norms,
            prefix: entry.prefix.as_ref().unwrap_or(&d.prefix),
            suffix: entry.suffix.as_ref().unwrap_or(&d.suffix),
            infix: entry.infix.as_ref().unwrap_or(&d.infix),
            url_match: url_match_regex(),
            token_match: entry.token_match.as_ref(),
            special_patterns: entry.special_patterns.get(),
        },
        None => SpacyTokenizer {
            special: EMPTY_SPECIAL.get_or_init(HashMap::new),
            special_norms: EMPTY_NORMS.get_or_init(HashMap::new),
            prefix: &d.prefix,
            suffix: &d.suffix,
            infix: &d.infix,
            url_match: url_match_regex(),
            token_match: None,
            special_patterns: None,
        },
    }
}

impl SpacyTokenizer {
    // Regex errors (fancy-regex backtracking limit on pathological input)
    // are mapped to "no match" via `re_ok`, which asserts in debug builds;
    // see `lex_attrs::re_ok` for the tradeoff.

    fn find_prefix(&self, s: &str) -> Option<usize> {
        re_ok(self.prefix.find(s))
            .flatten()
            .map(|m| m.end())
            .filter(|&e| e > 0)
    }

    fn find_suffix(&self, s: &str) -> Option<usize> {
        re_ok(self.suffix.find(s))
            .flatten()
            .map(|m| m.start())
            .filter(|&st| st < s.len())
    }

    fn url_matches(&self, s: &str) -> bool {
        self.url_match
            .map(|re| re_ok(re.is_match(s)).unwrap_or(false))
            .unwrap_or(false)
    }

    fn token_matches(&self, s: &str) -> bool {
        self.token_match
            .map(|re| re_ok(re.is_match(s)).unwrap_or(false))
            .unwrap_or(false)
    }

    /// All infix matches, mirroring CPython `re.finditer` semantics: scan
    /// left to right; after a non-empty match continue at its end (an
    /// empty match *at* that position is still yielded); after an empty
    /// match advance by one character. fancy-regex's own `find_iter`
    /// skips some empty matches, so the scan drives `find_from_pos`
    /// manually (which also lets lookbehinds see the preceding text).
    fn find_infix_matches(&self, s: &str) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos <= s.len() {
            let Some(m) = re_ok(self.infix.find_from_pos(s, pos)).flatten() else {
                break;
            };
            out.push((m.start(), m.end()));
            if m.end() > m.start() {
                pos = m.end();
            } else {
                // Empty match: bump one character, like CPython's scanner.
                match s[m.end()..].chars().next() {
                    Some(c) => pos = m.end() + c.len_utf8(),
                    None => break,
                }
            }
        }
        out
    }

    /// Mirrors `add_special_case`'s registration test (with the default
    /// `faster_heuristics`): the special string hits a prefix, a suffix,
    /// *any* infix match — including a zero-width one; spaCy tests
    /// `find_infix(string)` list truthiness — or contains a space.
    fn special_hits_affix(&self, key: &str) -> bool {
        self.find_prefix(key).is_some()
            || self.find_suffix(key).is_some()
            || re_ok(self.infix.find(key)).flatten().is_some()
            || key.contains(' ')
    }

    /// Expand a special case into pieces with their NORM overrides.
    fn expand_special(&self, key: &str) -> Vec<Piece> {
        let texts = &self.special[key];
        let norms = self.special_norms.get(key);
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| Piece {
                text: t.clone(),
                norm: norms.and_then(|ns| ns.get(i).cloned().flatten()),
                trailing_space: false,
            })
            .collect()
    }

    /// Tokenize a text into plain token strings.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        self.tokenize_pieces(text)
            .into_iter()
            .map(|p| p.text)
            .collect()
    }

    /// Tokenize a text into [`Piece`]s with NORM overrides and trailing-space
    /// flags, mirroring spaCy's tokenizer.
    ///
    /// Divergence note (see the module docs): the last token of the text
    /// never carries `trailing_space`, even if the raw text ends with a
    /// space (spaCy would set the `SPACY` flag there). Irrelevant for
    /// whitespace-normalized input, which is what
    /// [`Corpus`](crate::corpus::Corpus) feeds this.
    pub fn tokenize_pieces(&self, text: &str) -> Vec<Piece> {
        let mut tokens: Vec<Piece> = Vec::new();
        // Per-document cache of chunk tokenizations (spaCy's tokenizer
        // keeps a persistent `_cache` keyed by chunk; natural text repeats
        // words heavily, so this skips the regex machinery for repeats).
        let mut cache: HashMap<&str, Vec<Piece>> = HashMap::new();
        for substring in text.split(py_is_space_char).filter(|s| !s.is_empty()) {
            let chunk = cache.entry(substring).or_insert_with(|| {
                let mut chunk_tokens = self.tokenize_chunk(substring);
                if let Some(patterns) = self.special_patterns {
                    chunk_tokens = self.apply_special_matcher(chunk_tokens, patterns);
                }
                chunk_tokens.retain(|p| !p.text.is_empty());
                chunk_tokens
            });
            let mut chunk_tokens = chunk.clone();
            if let Some(last) = chunk_tokens.last_mut() {
                last.trailing_space = true;
            }
            tokens.extend(chunk_tokens);
        }
        if let Some(last) = tokens.last_mut() {
            last.trailing_space = false;
        }
        tokens
    }

    /// Tokenize one whitespace-delimited chunk (the main affix/special/infix
    /// algorithm, without the special-matcher pass).
    fn tokenize_chunk(&self, substring: &str) -> Vec<Piece> {
        let mut tokens: Vec<Piece> = Vec::new();
        let mut suffixes: Vec<Piece> = Vec::new();
        // `sub` is a shrinking window into `substring`; affix stripping
        // narrows it without reallocating.
        let mut sub: &str = substring;
        while !sub.is_empty() {
            if self.special.contains_key(sub) {
                tokens.extend(self.expand_special(sub));
                sub = "";
                continue;
            }
            // Strip prefixes and suffixes (`_split_affixes`).
            loop {
                let has_prefix = self.find_prefix(sub).is_some();
                let has_suffix = self.find_suffix(sub).is_some();
                if !(has_prefix || has_suffix) {
                    break;
                }
                if self.token_matches(sub) {
                    tokens.push(Piece::plain(sub));
                    sub = "";
                    break;
                }
                if self.special.contains_key(sub) {
                    tokens.extend(self.expand_special(sub));
                    sub = "";
                    break;
                }
                let mut progressed = false;
                if let Some(split) = self.find_prefix(sub) {
                    tokens.push(Piece::plain(&sub[..split]));
                    sub = &sub[split..];
                    progressed = true;
                    if self.special.contains_key(sub) {
                        continue;
                    }
                }
                if let Some(split) = self.find_suffix(sub) {
                    suffixes.push(Piece::plain(&sub[split..]));
                    sub = &sub[..split];
                    progressed = true;
                }
                if !progressed {
                    break;
                }
            }
            if sub.is_empty() {
                continue;
            }
            // `_attach_tokens`: specials/cache are tried *before*
            // token_match/url_match (matters when the affix-stripped
            // remainder is a special case that also looks like a URL,
            // e.g. Italian "C.so").
            if self.special.contains_key(sub) {
                tokens.extend(self.expand_special(sub));
                sub = "";
            } else if self.token_matches(sub) || self.url_matches(sub) {
                tokens.push(Piece::plain(sub));
                sub = "";
            } else {
                let infix_matches = self.find_infix_matches(sub);
                if !infix_matches.is_empty() {
                    // `_attach_tokens` infix loop. A zero-width match at
                    // position k > 0 is a split point that emits no infix
                    // token (elision in fr/it/ca/… is lookaround-only).
                    let mut start = 0usize;
                    for (i_start, i_end) in infix_matches {
                        // An infix match at the very start of the
                        // substring does not split (`_attach_tokens`:
                        // `if infix_start == start_before_infixes`).
                        if i_start == 0 {
                            continue;
                        }
                        if i_start != start {
                            tokens.push(Piece::plain(&sub[start..i_start]));
                        }
                        if i_start != i_end {
                            tokens.push(Piece::plain(&sub[i_start..i_end]));
                        }
                        start = i_end;
                    }
                    if start < sub.len() {
                        tokens.push(Piece::plain(&sub[start..]));
                    }
                    sub = "";
                } else {
                    tokens.push(Piece::plain(sub));
                    sub = "";
                }
            }
        }
        tokens.extend(suffixes.into_iter().rev());
        tokens.retain(|p| !p.text.is_empty());
        tokens
    }

    /// Mirrors `Tokenizer._apply_special_cases`: find token runs matching
    /// the affix-split form of a special case, filter the matches (longest
    /// first, skipping runs whose boundary tokens were already claimed —
    /// see `_filter_special_spans`), and replace each kept run with the
    /// special case's pieces.
    fn apply_special_matcher(&self, tokens: Vec<Piece>, patterns: &SpecialPatterns) -> Vec<Piece> {
        // Find matches: (start, end, key).
        let mut matches: Vec<(usize, usize, &String)> = Vec::new();
        for i in 0..tokens.len() {
            if let Some(candidates) = patterns.get(&tokens[i].text) {
                for (pieces, key) in candidates {
                    let end = i + pieces.len();
                    if end <= tokens.len()
                        && tokens[i..end]
                            .iter()
                            .map(|p| p.text.as_str())
                            .eq(pieces.iter().map(|s| s.as_str()))
                    {
                        matches.push((i, end, key));
                    }
                }
            }
        }
        if matches.is_empty() {
            return tokens;
        }
        // _filter_special_spans: spaCy sorts ascending by length with ties
        // broken by *descending* start (`len_start_cmp`), then iterates from
        // the back — so among equal-length overlapping spans the earliest
        // one wins. Keep a span if neither its first nor its last token
        // index has been seen; mark all covered indices.
        matches.sort_by_key(|&(start, end, _)| (end - start, std::cmp::Reverse(start)));
        let mut seen: HashSet<usize> = HashSet::new();
        let mut kept: Vec<(usize, usize, &String)> = Vec::new();
        for &(start, end, key) in matches.iter().rev() {
            if !seen.contains(&start) && !seen.contains(&(end - 1)) {
                kept.push((start, end, key));
            }
            for i in start..end {
                seen.insert(i);
            }
        }
        kept.sort_by_key(|&(start, _, _)| start);
        // Replace kept runs with the special-case pieces.
        let mut result: Vec<Piece> = Vec::with_capacity(tokens.len());
        let mut i = 0;
        let mut k = 0;
        while i < tokens.len() {
            if k < kept.len() && kept[k].0 == i {
                let (_, end, key) = kept[k];
                result.extend(self.expand_special(key));
                i = end;
                k += 1;
            } else {
                result.push(tokens[i].clone());
                i += 1;
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_tokenization() {
        let tok = english();
        assert_eq!(
            tok.tokenize("Man Walks on Moon"),
            vec!["Man", "Walks", "on", "Moon"]
        );
    }

    #[test]
    fn test_contraction() {
        let tok = english();
        assert_eq!(
            tok.tokenize("That's one small step"),
            vec!["That", "'s", "one", "small", "step"]
        );
        assert_eq!(tok.tokenize("don't"), vec!["do", "n't"]);
    }

    #[test]
    fn test_special_norms() {
        let tok = english();
        let pieces = tok.tokenize_pieces("don't stop");
        assert_eq!(pieces[0].text, "do");
        assert_eq!(pieces[1].text, "n't");
        assert_eq!(pieces[1].norm.as_deref(), Some("not"));
        // trailing space: "n't" is chunk-final and followed by a space.
        assert!(pieces[1].trailing_space);
        assert!(!pieces[2].trailing_space); // last token of the text
    }

    #[test]
    fn test_punctuation_split() {
        let tok = english();
        assert_eq!(
            tok.tokenize("3:56 am: Man Steps On to the Moon"),
            vec!["3:56", "am", ":", "Man", "Steps", "On", "to", "the", "Moon"]
        );
        assert_eq!(
            tok.tokenize("\"Take One Small Step for Man\""),
            vec!["\"", "Take", "One", "Small", "Step", "for", "Man", "\""]
        );
    }

    #[test]
    fn test_double_dash() {
        let tok = english();
        assert_eq!(
            tok.tokenize("Men Walk on Moon -- Astronauts Land"),
            vec!["Men", "Walk", "on", "Moon", "--", "Astronauts", "Land"]
        );
    }

    #[test]
    fn test_url_kept_whole() {
        let tok = english();
        assert_eq!(
            tok.tokenize("see https://example.com/x today"),
            vec!["see", "https://example.com/x", "today"]
        );
    }

    #[test]
    fn test_emoticon_merge() {
        let tok = english();
        assert_eq!(tok.tokenize("Truly:) maybe"), vec!["Truly", ":)", "maybe"]);
    }

    /// The infix scanner must mirror CPython `re.finditer` semantics,
    /// including zero-width matches. Expected byte offsets generated with
    /// Python 3.13 `re` on the exported French infix pattern.
    #[test]
    fn test_infix_scanner_matches_python_finditer() {
        let tok = blank("fr");
        let vectors: [(&str, &[(usize, usize)]); 6] = [
            ("quelqu'un", &[(7, 7)]),
            ("presqu'\u{ee}le", &[(7, 7)]),
            ("rock'n'roll", &[(5, 5), (7, 7)]),
            ("N'est-ce", &[(2, 2), (5, 6)]),
            ("aujourd'hui", &[(8, 8)]),
            ("a-b", &[(1, 2)]),
        ];
        for (text, want) in vectors {
            assert_eq!(
                tok.find_infix_matches(text),
                want.to_vec(),
                "finditer mismatch on {text:?}"
            );
        }
    }

    /// Elision splitting via zero-width infix matches; expected outputs
    /// captured from live `spacy.blank(lang)` (spaCy 3.8.14).
    #[test]
    fn test_french_elision_matches_spacy_blank() {
        let tok = blank("fr");
        let cases: [(&str, &[&str]); 10] = [
            ("quelqu'un", &["quelqu'", "un"]),
            ("puisqu'on", &["puisqu'", "on"]),
            ("presqu'\u{ee}le", &["presqu'", "\u{ee}le"]),
            ("N'est-ce pas?", &["N'", "est", "-ce", "pas", "?"]),
            ("(qu'ils)", &["(", "qu'", "ils", ")"]),
            ("l'ordinateur", &["l'", "ordinateur"]),
            ("rock'n'roll", &["rock'", "n'", "roll"]),
            ("aujourd'hui", &["aujourd'hui"]), // tokenizer exception
            ("jusqu'\u{e0}", &["jusqu'", "\u{e0}"]),
            ("lorsqu'elle arrive", &["lorsqu'", "elle", "arrive"]),
        ];
        for (text, want) in cases {
            assert_eq!(tok.tokenize(text), want, "fr mismatch on {text:?}");
        }
    }

    /// Same for Italian and Catalan (elision is entirely infix-based
    /// there); expected outputs from live `spacy.blank(lang)`.
    #[test]
    fn test_italian_catalan_elision_matches_spacy_blank() {
        let it = blank("it");
        let it_cases: [(&str, &[&str]); 6] = [
            ("dell'avvocato", &["dell'", "avvocato"]),
            ("un'altra", &["un'", "altra"]),
            ("anch'io", &["anch'", "io"]),
            ("quell'uomo", &["quell'", "uomo"]),
            ("l'ho vista", &["l'", "ho", "vista"]),
            ("po'", &["po'"]),
        ];
        for (text, want) in it_cases {
            assert_eq!(it.tokenize(text), want, "it mismatch on {text:?}");
        }
        let ca = blank("ca");
        let ca_cases: [(&str, &[&str]); 5] = [
            ("l'aigua", &["l'", "aigua"]),
            ("d'ella", &["d'", "ella"]),
            ("s'ha", &["s'", "ha"]),
            ("m'agrada", &["m'", "agrada"]),
            ("l'home (gran)", &["l'", "home", "(", "gran", ")"]),
        ];
        for (text, want) in ca_cases {
            assert_eq!(ca.tokenize(text), want, "ca mismatch on {text:?}");
        }
    }

    /// Python `str.split()` also splits on the C0 separators U+001C–1F.
    #[test]
    fn test_python_whitespace_split() {
        let tok = english();
        assert_eq!(tok.tokenize("a\u{1c}b"), vec!["a", "b"]);
    }
}
