//! Gap-analysis dump: exercise untested paths and emit JSON for
//! comparison against Python.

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

fn prose_corpus() -> Corpus {
    // Multi-sentence prose: exercises Break transitions, sentence
    // segmentation, and cross-sentence noun chunks.
    let docs = [
        (
            "essay",
            "The committee rejected the proposal. It had been drafted hastily, \
                   and nobody defended it. Dr. Reeves, who chaired the meeting, called \
                   for a second review.",
        ),
        (
            "news",
            "Stocks fell sharply on Tuesday. The central bank raised interest \
                  rates by half a point, surprising most analysts. Markets in Asia \
                  and Europe followed the decline.",
        ),
        (
            "recipe",
            "Preheat the oven to 220 degrees. Slice the onions thinly and fry \
                    them in butter until golden. Meanwhile, whisk three eggs with a \
                    pinch of salt.",
        ),
        (
            "letter",
            "I hope this finds you well. We visited grandmother's farm last \
                    weekend, and the children fed the chickens. She sends her love \
                    and a jar of honey.",
        ),
        (
            "review",
            "The film's second act drags considerably. However, the lead \
                    actress delivers a remarkable performance that almost redeems \
                    the sluggish pacing. Critics have been divided.",
        ),
    ];
    Corpus::new(
        docs.iter()
            .map(|(l, d)| (l.to_string(), Some(d.to_string())))
            .collect(),
        Some("en_core_web_sm"),
    )
    .unwrap()
}

fn main() {
    let mut out = serde_json::Map::new();
    let corpus = prose_corpus();

    // Tidy-text variants.
    out.insert("prose_tokenized".into(), tidy_json(&corpus.tokenized()));
    out.insert(
        "prose_noun_phrases".into(),
        tidy_json(&corpus.noun_phrases().unwrap()),
    );
    out.insert(
        "prose_noun_phrases_norm_remove".into(),
        tidy_json(
            &corpus
                .noun_phrases_with(&NounPhraseOptions {
                    normalize: true,
                    remove: vec!["the onions".to_string()],
                    ..Default::default()
                })
                .unwrap(),
        ),
    );
    out.insert(
        "prose_ngrams2_stemmed".into(),
        tidy_json(&corpus.ngrams_with(
            2,
            &TokenOptions {
                stem: true,
                remove_stop_words: true,
                lower: true,
                ..TokenOptions::for_ngrams()
            },
        )),
    );
    out.insert(
        "prose_tokenized_variant".into(),
        tidy_json(&corpus.tokenized_with(&TokenOptions {
            remove: vec!["oven".to_string(), "film".to_string()],
            lower: false,
            remove_punctuation: false,
            sublinear: false,
            ..TokenOptions::default()
        })),
    );

    // Per-token annotations on the prose corpus (tags/deps/sents/chunks).
    let nlp = rusty_textnets::lang::Nlp::load("en_core_web_sm").unwrap();
    let annotations: Vec<serde_json::Value> = corpus
        .documents()
        .iter()
        .map(|(label, text)| {
            let doc = nlp.process(&text.split_whitespace().collect::<Vec<_>>().join(" "));
            serde_json::json!({
                "label": label,
                "tokens": doc.tokens.iter().map(|t| t.text.clone()).collect::<Vec<_>>(),
                "tags": doc.tokens.iter().map(|t| t.tag.clone()).collect::<Vec<_>>(),
                "heads": doc.tokens.iter().map(|t| t.head).collect::<Vec<_>>(),
                "deps": doc.tokens.iter().map(|t| t.dep.clone()).collect::<Vec<_>>(),
                "lemmas": doc.tokens.iter().map(|t| t.lemma.clone()).collect::<Vec<_>>(),
                "sent_starts": doc.tokens.iter().map(|t| t.sent_start).collect::<Vec<_>>(),
                "chunks": doc.noun_chunks,
            })
        })
        .collect();
    out.insert("prose_annotations".into(), serde_json::json!(annotations));

    // Graph layer on the prose corpus.
    let tt = corpus.tokenized();
    let net = Textnet::new(
        &tt,
        TextnetOptions {
            min_docs: Some(1),
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    let g = net.graph();
    out.insert(
        "prose_textnet".into(),
        serde_json::json!({
            "nodes": g.node_ids.clone(),
            "edges": g.edges().iter().map(|&(a, b, w)| {
                serde_json::json!([g.node_ids[a], g.node_ids[b], w])
            }).collect::<Vec<_>>(),
        }),
    );
    let docs_proj = net.project(DOC);
    out.insert(
        "prose_doc_betweenness".into(),
        serde_json::json!(
            docs_proj
                .node_ids()
                .iter()
                .zip(docs_proj.betweenness())
                .map(|(l, v)| serde_json::json!([l, v]))
                .collect::<Vec<_>>()
        ),
    );
    let bgrm = bipartite_rank(
        &net,
        Normalizer::Bgrm,
        BipartiteRankOptions {
            alpha: 0.7,
            beta: 0.9,
            max_iter: Some(200),
            tolerance: 1.0e-6,
        },
    );
    out.insert(
        "prose_bgrm_custom".into(),
        serde_json::json!(
            net.node_ids()
                .iter()
                .zip(bgrm)
                .map(|(l, v)| serde_json::json!([l, v]))
                .collect::<Vec<_>>()
        ),
    );

    // Blank pipelines for languages with custom spaCy tokenizer rules
    // (Hungarian: custom punctuation; Irish: tokenizer exceptions).
    for (key, lang, texts) in [
        (
            "hungarian_blank",
            "hu",
            vec![
                "Az 1848-49-es forradalom és szabadságharc jelentős esemény volt.",
                "A kamat 2,5%-kal nőtt, kb. 10.000 forintra.",
            ],
        ),
        (
            "irish_blank",
            "ga",
            vec![
                "B'fhéidir go dtiocfaidh sé amárach.",
                "Ní dhearna mé é ach b'é sin an fhadhb.",
            ],
        ),
    ] {
        let c = Corpus::new(
            texts
                .iter()
                .enumerate()
                .map(|(i, t)| (i.to_string(), Some(t.to_string())))
                .collect(),
            Some(lang),
        )
        .unwrap();
        out.insert(format!("{key}_tokenized"), tidy_json(&c.tokenized()));
    }

    // Duplicate labels + missing docs: resulting documents.
    let dup = Corpus::new(
        vec![
            ("b".into(), Some("second doc".into())),
            ("a".into(), Some("first doc".into())),
            ("b".into(), Some("second doc again".into())),
            ("c".into(), None),
            ("a".into(), Some("first doc encore".into())),
        ],
        Some("en_core_web_sm"),
    )
    .unwrap();
    out.insert("dup_documents".into(), serde_json::json!(dup.documents()));

    // Save files for cross-compatibility testing (Python will load these).
    let dir = std::env::args()
        .nth(1)
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("rusty-textnets-xcompat"));
    std::fs::create_dir_all(&dir).unwrap();
    corpus.save(dir.join("rust.corpus")).unwrap();
    let net2 = Textnet::new(
        &tt,
        TextnetOptions {
            min_docs: Some(1),
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    net2.save(dir.join("rust.textnet")).unwrap();
    let params = Params {
        lang: "de".into(),
        seed: 1234,
        tuning_parameter: 0.75,
        ..Params::default()
    };
    params.save(dir.join("rust.params")).unwrap();

    println!("{}", serde_json::Value::Object(out));
}
