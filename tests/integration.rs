//! Tests for the `rusty-textnets` package: a 1:1 port of the Python
//! `tests/test_textnets.py` suite.
//!
//! Omitted (out of scope for the Rust port, which has no plotting):
//! `test_plot`, `test_plot_layout`, `test_plot_projected`,
//! `test_plot_backbone`, `test_plot_scaled`, `test_plot_filtered`,
//! `test_html_repr`.
//!
//! The `msg.counts` assertions from the Python suite are order-dependent
//! (wasabi counts accumulate across the whole session); here we assert the
//! per-test *delta*, which pins down the same messages more precisely.

use indexmap::IndexMap;
use rusty_textnets::msg;
use rusty_textnets::prelude::*;

/// Python: `roughly = partial(approx, rel=0.1)`.
fn roughly(actual: i64, expected: f64) -> bool {
    (actual as f64 - expected).abs() <= 0.1 * expected
}

/// The `msg` counters are global (like wasabi's singleton printer). The
/// Python suite runs serially; Rust tests run in parallel threads, so tests
/// that assert message-count deltas serialize on this lock.
///
/// INVARIANT: every test in this binary that can emit a message — directly
/// or through the library (corpus construction with duplicate/missing
/// labels or an uninstalled language, basic-model tokenization,
/// `Params::load`, textual spanning on non-document nodes) — must hold this
/// lock; otherwise the delta assertions below race nondeterministically.
static MSG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The global `params` are process-wide state; tests that mutate them
/// serialize on this lock (poison-tolerant, like `MSG_LOCK`).
static PARAMS_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Provide test data (mirrors the `testdata` fixture).
fn testdata() -> IndexMap<String, String> {
    moon_landing()
}

/// Provide a test corpus (mirrors the `corpus` fixture).
fn corpus() -> Corpus {
    Corpus::from_dict(testdata(), Some("en_core_web_sm")).unwrap()
}

fn tmp_dir(name: &str) -> std::path::PathBuf {
    // Suffix with the process id so concurrent `cargo test` invocations
    // cannot clobber each other's directories.
    let dir = std::env::temp_dir()
        .join("rusty_textnets_tests")
        .join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn dir_contains_one_file(path: &std::path::Path) -> bool {
    std::fs::read_dir(path).unwrap().count() == 1
}

// ---------------------------------------------------------------------------

/// Test Corpus class using small data frame.
#[test]
fn test_corpus() {
    let corpus = corpus();
    assert_eq!(corpus.documents().len(), 7);

    let noun_phrases = corpus.noun_phrases().unwrap();
    assert!(
        roughly(noun_phrases.sum_n(), 26.0),
        "noun_phrases sum n = {}",
        noun_phrases.sum_n()
    );
    assert_eq!(noun_phrases.columns(), ["term", "n", "term_weight"]);

    let noun_phrases_remove = corpus
        .noun_phrases_with(&NounPhraseOptions {
            remove: vec!["moon".to_string()],
            ..Default::default()
        })
        .unwrap();
    assert!(
        roughly(noun_phrases_remove.sum_n(), 22.0),
        "noun_phrases(remove=[moon]) sum n = {}",
        noun_phrases_remove.sum_n()
    );
    assert_eq!(noun_phrases_remove.columns(), ["term", "n", "term_weight"]);

    let noun_phrases_norm = corpus
        .noun_phrases_with(&NounPhraseOptions {
            normalize: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(noun_phrases_norm.columns(), ["term", "n", "term_weight"]);

    let tokenized = corpus.tokenized();
    assert!(
        roughly(tokenized.sum_n(), 43.0),
        "tokenized sum n = {}",
        tokenized.sum_n()
    );
    assert_eq!(tokenized.columns(), ["term", "n", "term_weight"]);

    let nostem = corpus.tokenized_with(&TokenOptions {
        stem: false,
        ..TokenOptions::default()
    });
    assert_eq!(nostem.columns(), ["term", "n", "term_weight"]);

    let nopunct = corpus.tokenized_with(&TokenOptions {
        remove_punctuation: false,
        ..TokenOptions::default()
    });
    assert_eq!(nopunct.columns(), ["term", "n", "term_weight"]);

    let upper = corpus.tokenized_with(&TokenOptions {
        lower: false,
        ..TokenOptions::default()
    });
    assert_eq!(upper.columns(), ["term", "n", "term_weight"]);

    let ngrams = corpus.ngrams(3);
    assert!(
        roughly(ngrams.sum_n(), 67.0),
        "ngrams sum n = {}",
        ngrams.sum_n()
    );
    assert_eq!(ngrams.columns(), ["term", "n", "term_weight"]);
}

/// Test Corpus class on series with duplicated labels.
#[test]
fn test_corpus_duplicated() {
    let testdata = testdata();
    let mut data: Vec<(String, Option<String>)> = testdata
        .iter()
        .map(|(l, d)| (l.clone(), Some(d.clone())))
        .collect();
    for (l, d) in testdata.iter().take(3) {
        data.push((l.clone(), Some(d.clone())));
    }
    for (l, d) in testdata.iter().take(2) {
        data.push((l.clone(), Some(d.clone())));
    }
    let _guard = MSG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let info_before = msg::count("info");
    let corpus = Corpus::new(data, Some("en_core_web_sm")).unwrap();
    assert_eq!(msg::count("info") - info_before, 1);
    assert_eq!(corpus.documents().len(), 7);
}

/// Test Corpus class on series with missing data.
#[test]
fn test_corpus_missing() {
    let mut data: Vec<(String, Option<String>)> = testdata()
        .iter()
        .map(|(l, d)| (l.clone(), Some(d.clone())))
        .collect();
    data.push(("Missing".to_string(), None));
    let _guard = MSG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let warn_before = msg::count("warn");
    let corpus = Corpus::new(data, Some("en_core_web_sm")).unwrap();
    assert_eq!(msg::count("warn") - warn_before, 1);
    assert_eq!(corpus.documents().len(), 7);
}

/// Test Corpus class using Czech language documents.
#[test]
fn test_corpus_czech() {
    let docs = [
        "Holka modrooká nesedávej tam",
        "Holka modrooká nesedávej u potoka",
        "podemele tvoje oči",
        "vezme li tě bude škoda",
        "V potoce je hastrmánek",
        "V potoce je velká voda",
        "V potoce se voda točí",
        "zatahá tě za copánek",
    ];
    let data: Vec<(String, Option<String>)> = docs
        .iter()
        .enumerate()
        .map(|(i, d)| (i.to_string(), Some(d.to_string())))
        .collect();
    let _guard = MSG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let info_before = msg::count("info");
    // This outputs a message about an uninstalled language model
    let corpus = Corpus::new(data, Some("cs")).unwrap();
    assert_eq!(corpus.documents().len(), 8);
    // This outputs a message about lacking a language model
    let tokenized = corpus.tokenized();
    // Python asserts msg.counts["info"] == 3 cumulatively (1 from an earlier
    // test); the delta from this test is 2.
    assert_eq!(msg::count("info") - info_before, 2);
    assert!(tokenized.sum_n() > 8);
}

/// Test NLP on a long series (Python: parallelized NLP).
#[test]
fn test_corpus_long() {
    let words = [
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
    ];
    let data: Vec<(String, Option<String>)> = (0..1000)
        .map(|i| (i.to_string(), Some(words[i % 20].to_string())))
        .collect();
    let corpus = Corpus::new(data, Some("en_core_web_sm")).unwrap();
    assert_eq!(corpus.nlp().len(), 1000);
}

/// Test creating a corpus from a data frame.
#[test]
fn test_corpus_df() {
    let testdata = testdata();
    let meta = ["A", "B", "C", "D", "E", "F", "G"];
    let headers = vec![
        "label".to_string(),
        "headlines".to_string(),
        "meta".to_string(),
    ];
    let records: Vec<Vec<Option<String>>> = testdata
        .iter()
        .zip(meta)
        .map(|((l, d), m)| vec![Some(l.clone()), Some(d.clone()), Some(m.to_string())])
        .collect();
    let c = Corpus::from_records(
        headers,
        records,
        Some("label"),
        Some("headlines"),
        Some("en_core_web_sm"),
    )
    .unwrap();
    assert_eq!(c.documents().len(), 7);
}

/// Test creating a corpus from a dictionary.
#[test]
fn test_corpus_dict() {
    let c = Corpus::from_dict(testdata(), Some("en_core_web_sm")).unwrap();
    assert_eq!(c.documents().len(), 7);
}

/// Test creating a corpus from a CSV file.
#[test]
fn test_corpus_csv() {
    let dir = tmp_dir("csv");
    let out = dir.join("corpus.csv");
    // Mirrors pandas `Series.to_csv`: unnamed index column + value column.
    let mut csv = String::from(",headlines\n");
    for (label, doc) in testdata() {
        csv.push_str(&format!("\"{label}\",\"{}\"\n", doc.replace('"', "\"\"")));
    }
    std::fs::write(&out, csv).unwrap();
    let c = Corpus::from_csv(&out, None, None, Some("en_core_web_sm")).unwrap();
    assert_eq!(c.documents().len(), 7);
}

/// Test creating a corpus from a collection of plain text files.
#[test]
fn test_corpus_files() {
    let dir = tmp_dir("files");
    for (fn_, text) in testdata() {
        std::fs::write(dir.join(format!("{fn_}.txt")), text).unwrap();
    }
    let pattern = dir.join("*.txt");
    let c = Corpus::from_files_pattern(pattern.to_str().unwrap(), Some("en_core_web_sm")).unwrap();
    assert_eq!(c.documents().len(), 7);
}

/// Test creating a corpus from a SQL query.
#[test]
fn test_corpus_sql() {
    let conn = rusqlite::Connection::open_in_memory().unwrap();
    conn.execute("CREATE TABLE headlines (label TEXT, headlines TEXT)", [])
        .unwrap();
    for (label, doc) in testdata() {
        conn.execute("INSERT INTO headlines VALUES (?1, ?2)", [&label, &doc])
            .unwrap();
    }
    let c = Corpus::from_sql(
        "SELECT * FROM headlines",
        &conn,
        None,
        None,
        Some("en_core_web_sm"),
    )
    .unwrap();
    assert_eq!(c.documents().len(), 7);
}

/// Test roundtrip of saving and loading a corpus from file.
#[test]
fn test_corpus_save_and_load() {
    let dir = tmp_dir("corpus_save");
    let out = dir.join("out.corpus");
    let corpus = corpus();
    corpus.save(&out).unwrap();
    let loaded = load_corpus(&out).unwrap();
    assert_eq!(corpus.documents(), loaded.documents());
    assert_eq!(corpus.lang(), loaded.lang());
}

/// Test corpus methods without using sublinear scaling for tf-idf.
#[test]
fn test_corpus_sublinear_false() {
    let corpus = corpus();
    let noun_phrases = corpus
        .noun_phrases_with(&NounPhraseOptions {
            sublinear: false,
            ..Default::default()
        })
        .unwrap();
    assert!(
        roughly(noun_phrases.sum_n(), 26.0),
        "sum n = {}",
        noun_phrases.sum_n()
    );
    assert_eq!(noun_phrases.columns(), ["term", "n", "term_weight"]);
}

/// Test roundtrip of saving and loading a textnet from file.
#[test]
fn test_textnet_save_and_load() {
    let dir = tmp_dir("textnet_save");
    let out = dir.join("out.textnet");
    let corpus = corpus();
    let mut doc_attrs = std::collections::HashMap::new();
    doc_attrs.insert(
        "test".to_string(),
        std::collections::HashMap::from([
            ("New York Times".to_string(), AttrValue::Int(1)),
            ("Los Angeles Times".to_string(), AttrValue::Int(3)),
        ]),
    );
    let net = Textnet::new(
        &corpus.tokenized(),
        TextnetOptions {
            connected: true,
            doc_attrs: Some(doc_attrs),
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    net.save(&out).unwrap();
    let loaded = load_textnet(&out).unwrap();
    assert_eq!(net.node_ids(), loaded.node_ids());
    let net_weights: Vec<f64> = net.graph().edges().iter().map(|&(_, _, w)| w).collect();
    let loaded_weights: Vec<f64> = loaded.graph().edges().iter().map(|&(_, _, w)| w).collect();
    assert_eq!(net_weights, loaded_weights);
    assert_eq!(net.summary(), loaded.summary());
}

/// Test roundtrip of saving and loading configuration parameters.
#[test]
fn test_config_save_and_load() {
    let dir = tmp_dir("config_save");
    let out = dir.join("out.params");
    // `Params::load` emits an info message; hold the lock so the
    // message-count tests are not disturbed.
    let _guard = MSG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Operate on a local Params; `test_config_save_and_load_global` covers
    // the same flow through the global accessors.
    let defaults = Params::default();
    let mut params = defaults.clone();
    params.lang = "cs".to_string();
    params.autodownload = true;
    let changed = params.clone();
    params.save(&out).unwrap();
    let mut params = defaults.clone();
    params.load(&out).unwrap();
    assert_eq!(params, changed);
}

/// Restores the global parameters on drop, even if the test panics.
struct RestoreParams(Params);

impl Drop for RestoreParams {
    fn drop(&mut self) {
        set_params(self.0.clone());
    }
}

/// Test the configuration roundtrip through the *global* parameter
/// accessors (`params` / `params_mut` / `set_params` / `init_seed`),
/// mirroring the Python test, which mutates `tn.params` in place.
///
/// Only `lang` and `autodownload` are changed — values no other test in
/// this binary reads (they all pass an explicit language) — and the prior
/// globals are restored on exit, so this cannot race the rest of the suite.
#[test]
fn test_config_save_and_load_global() {
    let dir = tmp_dir("config_save_global");
    let out = dir.join("out.params");
    // `Params::load` emits an info message → hold MSG_LOCK; the test
    // mutates the global params → hold PARAMS_LOCK.
    let _msg_guard = MSG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _params_guard = PARAMS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prior = params();
    let _restore = RestoreParams(prior.clone());

    // Python: tn.params.update({"lang": "cs", "autodownload": True})
    params_mut(|p| {
        p.lang = "cs".to_string();
        p.autodownload = true;
    });
    let changed = params();
    assert_eq!(changed.lang, "cs");
    assert!(changed.autodownload);
    changed.save(&out).unwrap();

    // Python: tn.params.update(defaults)
    set_params(prior.clone());
    assert_eq!(params(), prior);

    // Python: tn.params.load(out); assert tn.params == changed
    let mut reloaded = params();
    reloaded.load(&out).unwrap();
    set_params(reloaded);
    assert_eq!(params(), changed);
    assert_eq!(init_seed(), changed.seed);
}

/// Test Textnet class using sample data.
#[test]
fn test_textnet() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();

    let n_np = Textnet::new(&noun_phrases, TextnetOptions::default()).unwrap();
    assert!(n_np.vcount() > 0);
    assert!(n_np.ecount() > 0);
    let g_np_groups = n_np.project(DOC);
    assert!(g_np_groups.vcount() > 0);
    assert!(g_np_groups.ecount() > 0);
    let g_np_words = n_np.project(TERM);
    assert!(g_np_words.vcount() > 0);
    assert!(g_np_words.ecount() > 0);
}

/// Test Textnet projection against the matrix crossproduct.
#[test]
fn test_textnet_matrix() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(&noun_phrases, TextnetOptions::default()).unwrap();
    let g_np_groups = n_np.project(DOC);
    // crossprod = n_np.m @ n_np.m.T with zeroed diagonal
    let bm = n_np.m();
    let crossprod = &bm.m * bm.m.transpose();
    let proj_m = g_np_groups.m();
    assert_eq!(proj_m.nrows(), crossprod.nrows());
    for i in 0..crossprod.nrows() {
        for j in 0..crossprod.ncols() {
            let expect = if i == j { 0.0 } else { crossprod[(i, j)] };
            let got = proj_m[(i, j)];
            // pandas assert_frame_equal(check_exact=False): rtol 1e-5.
            assert!(
                (got - expect).abs() <= 1e-5 * expect.abs().max(1e-8),
                "m[{i},{j}] = {got} != {expect}"
            );
        }
    }
}

/// Test removing weak edges.
#[test]
fn test_textnet_remove_weak_edges() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(
        &noun_phrases,
        TextnetOptions {
            remove_weak_edges: true,
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    assert!(n_np.ecount() > 0);
}

/// Test maximum document count.
#[test]
fn test_textnet_max_docs() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(
        &noun_phrases,
        TextnetOptions {
            max_docs: Some(3),
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    assert!(n_np.ecount() > 0);
}

/// Test cluster strength.
#[test]
fn test_textnet_cluster_strength() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(&noun_phrases, TextnetOptions::default()).unwrap();
    assert!(!n_np.cluster_strength().is_empty());
}

/// Test calculating bipartite centrality measures.
#[test]
fn test_textnet_birank() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(&noun_phrases, TextnetOptions::default()).unwrap();

    assert_eq!(n_np.birank().len(), n_np.vcount());
    assert_eq!(n_np.cohits().len(), n_np.vcount());
    assert_eq!(n_np.hits().len(), n_np.vcount());
    let bgrm = bipartite_rank(
        &n_np,
        Normalizer::Bgrm,
        BipartiteRankOptions {
            max_iter: Some(200),
            ..Default::default()
        },
    );
    assert_eq!(bgrm.len(), n_np.vcount());
}

/// Test BiRank in a connected graph.
#[test]
fn test_textnet_birank_connected() {
    let corpus = corpus();
    let n_np = Textnet::new(
        &corpus.tokenized(),
        TextnetOptions {
            min_docs: Some(1),
            connected: true,
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    assert_eq!(n_np.birank().len(), n_np.vcount());
}

/// Test calculating bipartite clustering coefficient.
#[test]
fn test_textnet_clustering() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(
        &noun_phrases,
        TextnetOptions {
            connected: true,
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    assert_eq!(n_np.bipartite_cc().len(), n_np.vcount());
}

/// Test calculating textual spanning measure.
#[test]
fn test_textnet_spanning() {
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(
        &noun_phrases,
        TextnetOptions {
            connected: true,
            ..TextnetOptions::default()
        },
    )
    .unwrap();
    let g_np_groups = n_np.project(DOC);
    assert_eq!(g_np_groups.spanning().len(), g_np_groups.vcount());
}

/// Test Textnet graph saving.
#[test]
fn test_save() {
    let dir = tmp_dir("graph_save");
    let corpus = corpus();
    let noun_phrases = corpus.noun_phrases().unwrap();
    let n_np = Textnet::new(&noun_phrases, TextnetOptions::default()).unwrap();
    let out = dir.join("graph.graphml");
    n_np.save_graph(&out).unwrap();
    assert!(out.exists());
    assert!(std::fs::metadata(&out).unwrap().len() > 1000);
    assert!(dir_contains_one_file(&dir));
}

/// The bundled example data must be byte-identical to Python
/// `textnets.examples` — including the hard-wrap newline + 12-space indent
/// that Python's triple-quoted `digitalisierung` literals carry (no Rust
/// counterpart exists in the Python suite; this pins raw-document
/// fidelity, which whitespace normalization in the NLP layer would hide).
#[test]
fn test_examples_byte_fidelity() {
    let ml = moon_landing();
    assert_eq!(ml.len(), 7);
    assert_eq!(ml["The Guardian"], "3:56 am: Man Steps On to the Moon");
    assert_eq!(
        ml["Los Angeles Times"],
        "Walk on Moon -- That's One Small Step for Man, One Giant Leap for Mankind"
    );

    let d = digitalisierung();
    assert_eq!(
        d.keys().collect::<Vec<_>>(),
        ["cdu/csu", "spd", "fdp", "linke", "gruene"]
    );
    let cdu = &d["cdu/csu"];
    assert!(cdu.starts_with(
        "Mit der Bund-Länder-Vereinbarung „Innovation in der\n            Hochschullehre“"
    ));
    assert!(cdu.ends_with("mit 15\n            Millionen Euro."));
    // Every hard wrap is a newline followed by exactly the 12-space source
    // indentation, as in the Python originals.
    for (label, text) in &d {
        for continuation in text.split('\n').skip(1) {
            assert!(
                continuation.starts_with("            "),
                "{label}: wrap without 12-space indent: {continuation:?}"
            );
        }
    }
}
