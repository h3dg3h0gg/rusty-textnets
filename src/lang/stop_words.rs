//! Stop words for all 76 languages spaCy defines them for, extracted
//! verbatim from spaCy 3.8 (`spacy.lang.<code>.stop_words.STOP_WORDS`).
//!
//! Blank pipelines (`spacy.blank(lang)`) carry their language's stop words,
//! so `Corpus.tokenized(remove_stop_words=True)` filters them even without a
//! trained model — the Rust port mirrors that.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

static STOP_WORDS_JSON: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/stop_words_all.json"
));

static STOP_WORDS: OnceLock<HashMap<String, HashSet<String>>> = OnceLock::new();

fn all_stop_words() -> &'static HashMap<String, HashSet<String>> {
    STOP_WORDS.get_or_init(|| {
        let raw: HashMap<String, Vec<String>> =
            serde_json::from_str(STOP_WORDS_JSON).expect("parse stop_words_all.json");
        raw.into_iter()
            .map(|(lang, words)| (lang, words.into_iter().collect()))
            .collect()
    })
}

/// The stop-word set for an ISO language code, if spaCy defines one.
pub fn stop_words_for(lang: &str) -> Option<&'static HashSet<String>> {
    all_stop_words().get(lang)
}

/// The English stop-word set.
pub fn stop_words() -> &'static HashSet<String> {
    stop_words_for("en").expect("English stop words present")
}

/// Mirrors spaCy's `IS_STOP` lexical attribute for English: the *lowercase*
/// form is checked against the stop-word set.
pub fn is_stop(text: &str) -> bool {
    stop_words().contains(&text.to_lowercase())
}
