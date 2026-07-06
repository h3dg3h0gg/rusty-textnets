//! Dump Rust outputs as JSON for differential analysis against Python.
//! Run with: `cargo run --example dump_analysis`

use rusty_textnets::prelude::*;

fn tidy_json(tt: &TidyText) -> serde_json::Value {
    serde_json::json!(
        tt.rows
            .iter()
            .map(|r| serde_json::json!({
                "label": r.label, "term": r.term, "n": r.n, "term_weight": r.term_weight
            }))
            .collect::<Vec<_>>()
    )
}

fn main() {
    let corpus = moon_landing_corpus();
    let mut out = serde_json::Map::new();

    out.insert("tokenized".into(), tidy_json(&corpus.tokenized()));
    out.insert(
        "noun_phrases".into(),
        tidy_json(&corpus.noun_phrases().unwrap()),
    );
    out.insert(
        "noun_phrases_normalized".into(),
        tidy_json(
            &corpus
                .noun_phrases_with(&NounPhraseOptions {
                    normalize: true,
                    ..Default::default()
                })
                .unwrap(),
        ),
    );
    out.insert(
        "ngrams3".into(),
        tidy_json(&corpus.ngrams(3)),
    );
    out.insert(
        "tokenized_nostem".into(),
        tidy_json(&corpus.tokenized_with(&TokenOptions {
            stem: false,
            ..TokenOptions::default()
        })),
    );

    // Czech corpus through the blank pipeline.
    let czech_docs = [
        "Holka modrooká nesedávej tam",
        "Holka modrooká nesedávej u potoka",
        "podemele tvoje oči",
        "vezme li tě bude škoda",
        "V potoce je hastrmánek",
        "V potoce je velká voda",
        "V potoce se voda točí",
        "zatahá tě za copánek",
    ];
    let czech = Corpus::new(
        czech_docs
            .iter()
            .enumerate()
            .map(|(i, d)| (i.to_string(), Some(d.to_string())))
            .collect(),
        Some("cs"),
    )
    .unwrap();
    out.insert("czech_tokenized".into(), tidy_json(&czech.tokenized()));

    println!("{}", serde_json::Value::Object(out));
}
