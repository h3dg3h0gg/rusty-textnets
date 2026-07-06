//! Validation of the dependency parser against spaCy `en_core_web_sm`:
//! heads, dependency labels, sentence starts, left edges, and noun chunks
//! for 169 texts (`tests/parser_golden.json`), plus the now-complete POS
//! and morphology (all attribute-ruler patterns active).

use rusty_textnets::lang::Nlp;
use serde_json::Value;

fn golden() -> &'static Vec<Value> {
    static G: std::sync::OnceLock<Vec<Value>> = std::sync::OnceLock::new();
    G.get_or_init(|| {
        serde_json::from_str(include_str!("parser_golden.json")).expect("parse parser_golden")
    })
}

#[test]
fn golden_heads_and_deps() {
    let nlp = Nlp::load("en_core_web_sm").unwrap();
    let mut total = 0usize;
    let mut head_wrong = 0usize;
    let mut dep_wrong = 0usize;
    let mut examples: Vec<String> = Vec::new();
    for case in golden() {
        let text = case["text"].as_str().unwrap();
        let doc = nlp.process(text);
        for (i, tok) in doc.tokens.iter().enumerate() {
            total += 1;
            let e_head = case["heads"][i].as_u64().unwrap() as usize;
            let e_dep = case["deps"][i].as_str().unwrap();
            if tok.head != e_head {
                head_wrong += 1;
                if examples.len() < 12 {
                    examples.push(format!(
                        "'{}' head got {} want {e_head} in: {text}",
                        tok.text, tok.head
                    ));
                }
            }
            if tok.dep != e_dep {
                dep_wrong += 1;
                if examples.len() < 12 {
                    examples.push(format!(
                        "'{}' dep got {} want {e_dep} in: {text}",
                        tok.text, tok.dep
                    ));
                }
            }
        }
    }
    assert!(
        head_wrong == 0 && dep_wrong == 0,
        "{head_wrong}/{total} heads and {dep_wrong}/{total} deps differ:\n{}",
        examples.join("\n")
    );
}

#[test]
fn golden_sent_starts_and_edges() {
    let nlp = Nlp::load("en_core_web_sm").unwrap();
    for case in golden() {
        let text = case["text"].as_str().unwrap();
        let doc = nlp.process(text);
        for (i, tok) in doc.tokens.iter().enumerate() {
            assert_eq!(
                tok.sent_start,
                case["sent_starts"][i].as_bool().unwrap(),
                "sent_start for '{}' in: {text}",
                tok.text
            );
            assert_eq!(
                tok.left_edge,
                case["left_edges"][i].as_u64().unwrap() as usize,
                "left_edge for '{}' in: {text}",
                tok.text
            );
        }
    }
}

#[test]
fn golden_noun_chunks() {
    let nlp = Nlp::load("en_core_web_sm").unwrap();
    for case in golden() {
        let text = case["text"].as_str().unwrap();
        let doc = nlp.process(text);
        let expect: Vec<(usize, usize)> = case["noun_chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| {
                (
                    c[0].as_u64().unwrap() as usize,
                    c[1].as_u64().unwrap() as usize,
                )
            })
            .collect();
        assert_eq!(doc.noun_chunks, expect, "noun chunks for: {text}");
    }
}

#[test]
fn golden_pos_morph_exact() {
    // With the parser present, every attribute-ruler pattern applies:
    // POS and morphology must now be exact.
    let nlp = Nlp::load("en_core_web_sm").unwrap();
    for case in golden() {
        let text = case["text"].as_str().unwrap();
        let doc = nlp.process(text);
        for (i, tok) in doc.tokens.iter().enumerate() {
            assert_eq!(
                tok.pos.as_upos(),
                case["pos"][i].as_str().unwrap(),
                "POS for '{}' in: {text}",
                tok.text
            );
            assert_eq!(
                tok.morph.as_feats(),
                case["morph"][i].as_str().unwrap(),
                "morph for '{}' in: {text}",
                tok.text
            );
            assert_eq!(
                tok.lemma,
                case["lemmas"][i].as_str().unwrap(),
                "lemma for '{}' in: {text}",
                tok.text
            );
        }
    }
}
