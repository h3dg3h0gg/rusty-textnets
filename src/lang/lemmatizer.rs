//! English rule-based lemmatizer, ported exactly from
//! `spacy.pipeline.lemmatizer.Lemmatizer.rule_lemmatize` and
//! `spacy.lang.en.lemmatizer.EnglishLemmatizer.is_base_form`, using the
//! `lemma_rules` / `lemma_index` / `lemma_exc` lookup tables extracted from
//! `en_core_web_sm` (`data/lemma_*.json`).
//!
//! Given the same part-of-speech tag and morphology, this produces the same
//! lemma spaCy does. (POS tags come from the neural [tagger](super::tagger_nn)
//! via the [attribute ruler](super::attribute_ruler).)

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use super::{Morph, Pos};

struct Tables {
    rules: HashMap<String, Vec<(String, String)>>,
    index: HashMap<String, HashSet<String>>,
    exc: HashMap<String, HashMap<String, Vec<String>>>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let rules_raw: HashMap<String, Vec<Vec<String>>> = serde_json::from_str(include_str!(
            concat!(env!("CARGO_MANIFEST_DIR"), "/data/lemma_rules.json")
        ))
        .expect("parse lemma_rules.json");
        let rules = rules_raw
            .into_iter()
            .map(|(pos, rs)| {
                let pairs = rs
                    .into_iter()
                    .map(|r| {
                        let mut it = r.into_iter();
                        (it.next().unwrap_or_default(), it.next().unwrap_or_default())
                    })
                    .collect();
                (pos, pairs)
            })
            .collect();
        let index_raw: HashMap<String, Vec<String>> = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/data/lemma_index.json"
        )))
        .expect("parse lemma_index.json");
        let index = index_raw
            .into_iter()
            .map(|(pos, words)| (pos, words.into_iter().collect()))
            .collect();
        let exc: HashMap<String, HashMap<String, Vec<String>>> = serde_json::from_str(
            include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/data/lemma_exc.json")),
        )
        .expect("parse lemma_exc.json");
        Tables { rules, index, exc }
    })
}

/// Mirrors `EnglishLemmatizer.is_base_form` (one arm per Python condition).
fn is_base_form(pos: Pos, morph: &Morph) -> bool {
    (pos == Pos::Noun && morph.get("Number") == Some("Sing"))
        || (pos == Pos::Verb && morph.get("VerbForm") == Some("Inf"))
        || (pos == Pos::Verb
            && morph.get("VerbForm") == Some("Fin")
            && morph.get("Tense") == Some("Pres")
            && morph.get("Number").is_none())
        || (pos == Pos::Adj && morph.get("Degree") == Some("Pos"))
        || morph.get("VerbForm") == Some("Inf")
        || morph.get("VerbForm") == Some("None")
        || morph.get("Degree") == Some("Pos")
}

/// Mirrors `Lemmatizer.rule_lemmatize` (returns `forms[0]`).
pub fn lemmatize(text: &str, pos: Pos, morph: &Morph) -> String {
    let univ_pos = pos.as_lower_str();
    // Python: univ_pos in ("", "eol", "space") → lower
    if is_base_form(pos, morph) {
        return text.to_lowercase();
    }
    let t = tables();
    let any_table = t.index.contains_key(univ_pos)
        || t.exc.contains_key(univ_pos)
        || t.rules.contains_key(univ_pos);
    if !any_table {
        if pos == Pos::Propn {
            return text.to_string();
        }
        return text.to_lowercase();
    }
    static EMPTY_INDEX: OnceLock<HashSet<String>> = OnceLock::new();
    static EMPTY_EXC: OnceLock<HashMap<String, Vec<String>>> = OnceLock::new();
    static EMPTY_RULES: OnceLock<Vec<(String, String)>> = OnceLock::new();
    let index = t
        .index
        .get(univ_pos)
        .unwrap_or_else(|| EMPTY_INDEX.get_or_init(HashSet::new));
    let exceptions = t
        .exc
        .get(univ_pos)
        .unwrap_or_else(|| EMPTY_EXC.get_or_init(HashMap::new));
    let rules = t
        .rules
        .get(univ_pos)
        .unwrap_or_else(|| EMPTY_RULES.get_or_init(Vec::new));

    let orig = text.to_string();
    let string = text.to_lowercase();
    let mut forms: Vec<String> = Vec::new();
    let mut oov_forms: Vec<String> = Vec::new();
    for (old, new) in rules {
        if string.ends_with(old.as_str()) {
            let form = format!("{}{}", &string[..string.len() - old.len()], new);
            if form.is_empty() {
                // pass
            } else if index.contains(&form) {
                forms.insert(0, form);
            } else if !form.chars().all(super::lex_attrs::py_is_alpha_char) {
                // Python `form.isalpha()`: L* categories only.
                forms.push(form);
            } else {
                oov_forms.push(form);
            }
        }
    }
    // Remove duplicates but preserve the ordering (dict.fromkeys).
    let mut seen: HashSet<&str> = HashSet::new();
    let mut deduped: Vec<String> = Vec::new();
    for f in &forms {
        if seen.insert(f.as_str()) {
            deduped.push(f.clone());
        }
    }
    let mut forms = deduped;
    // Put exceptions at the front of the list, so they get priority.
    if let Some(excs) = exceptions.get(&string) {
        for form in excs {
            if !forms.contains(form) {
                forms.insert(0, form.clone());
            }
        }
    }
    if forms.is_empty() {
        forms.extend(oov_forms);
    }
    if forms.is_empty() {
        forms.push(orig);
    }
    forms.into_iter().next().unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m() -> Morph {
        Morph::default()
    }

    #[test]
    fn test_noun_plural() {
        let morph = Morph::parse("Number=Plur");
        assert_eq!(lemmatize("rocks", Pos::Noun, &morph), "rock");
        assert_eq!(lemmatize("men", Pos::Noun, &morph), "man");
        assert_eq!(lemmatize("aardwolves", Pos::Noun, &morph), "aardwolf");
    }

    #[test]
    fn test_noun_base_form() {
        let morph = Morph::parse("Number=Sing");
        // Singular noun → base form shortcut → lowercase, unmodified.
        assert_eq!(lemmatize("Men", Pos::Noun, &morph), "men");
        assert_eq!(lemmatize("Moon", Pos::Noun, &morph), "moon");
    }

    #[test]
    fn test_verb_forms() {
        let past = Morph::parse("Tense=Past|VerbForm=Fin");
        assert_eq!(lemmatize("landed", Pos::Verb, &past), "land");
        assert_eq!(lemmatize("took", Pos::Verb, &past), "take");
        let third = Morph::parse("Number=Sing|Person=3|Tense=Pres|VerbForm=Fin");
        assert_eq!(lemmatize("takes", Pos::Verb, &third), "take");
        assert_eq!(lemmatize("steps", Pos::Verb, &third), "step");
    }

    #[test]
    fn test_propn_unchanged() {
        assert_eq!(lemmatize("Armstrong", Pos::Propn, &m()), "Armstrong");
        assert_eq!(lemmatize("Walks", Pos::Propn, &m()), "Walks");
    }

    #[test]
    fn test_adj() {
        let cmp = Morph::parse("Degree=Cmp");
        assert_eq!(lemmatize("smaller", Pos::Adj, &cmp), "small");
        assert_eq!(lemmatize("better", Pos::Adj, &cmp), "well");
    }
}
