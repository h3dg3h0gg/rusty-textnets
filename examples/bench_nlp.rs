//! Throughput benchmark for the native `en_core_web_sm` NLP layer.
//!
//! Establishes a baseline BEFORE the tagger/parser scalar loops are
//! refactored into nalgebra GEMMs, so the refactor's speedup (and any
//! regression) can be measured against real numbers.
//!
//! Run with:
//! ```text
//! cargo run --release --example bench_nlp
//! ```
//!
//! Output is one `metric value` line per measurement, easy to grep/diff.
//! Two workloads are timed separately over several iterations, reporting
//! the median tokens/sec and the total wall time:
//!
//!  - `full_pipeline_*`  — `Nlp::process` per document (tokenizer + tagger
//!    + parser + attribute ruler + lemmatizer + noun chunks),
//!  - `tagger_only_*`    — the tok2vec encoder plus tagger head
//!    (`encode` + `predict_from_hidden`) over precomputed feature rows,
//!    isolating the neural kernels that are about to be refactored.
//!
//! The lazily-loaded model is warmed up first; its load-and-parse cost is
//! reported separately as `model_load_ms`.

use std::time::Instant;

use rusty_textnets::lang::{Nlp, features, tagger_nn};

/// Median of a slice of samples (does not mutate the input).
fn median(samples: &[f64]) -> f64 {
    let mut v = samples.to_vec();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

fn main() {
    // A pool of varied English sentences (declaratives, questions, quotes,
    // numbers, dates, URLs, emails, abbreviations, hyphenated compounds,
    // parentheticals) cycled into a handful of long documents.
    let pool: &[&str] = &[
        "The quick brown fox jumps over the lazy dog while the sun sets behind the hills.",
        "Dr. Smith asked whether the quarterly report, which was already late, would be ready.",
        "Our team shipped version 3.14 on January 5, 2021, and posted notes at https://example.com/x.",
        "Please email the signed contract to legal.department@example.org before Friday afternoon.",
        "It was a state-of-the-art solution (though far from cheap), and the critics loved it.",
        "Why did the committee reject the proposal after three long months of careful review?",
        "The recipe calls for 2 cups of flour, 1.5 teaspoons of salt, and 250 grams of butter.",
        "\"I never said that,\" he insisted, folding his arms and glaring across the crowded room.",
        "The population grew by 7.4% between 2010 and 2020, e.g. in Austin, Denver, and Seattle.",
        "She wondered whether the train, already forty minutes late, would arrive before midnight.",
        "Turn left at the second intersection and you will find the museum on your right.",
        "Investors reacted nervously when the company announced a surprising $4.2 billion loss.",
        "Could you clarify, i.e. in plain terms, exactly what the extended warranty actually covers?",
        "The children built an enormous sandcastle and watched the incoming tide creep steadily closer.",
        "Mr. Thompson promised sweeping reforms, but critics called his plans vague and underfunded.",
        "After the storm passed, the exhausted volunteers cleared branches and restored the power.",
        "The startup, founded in a garage in 2015, now employs over 300 people across three cities.",
        "Remember to back up your files before installing the update, because 2.0.1 deleted documents.",
        "The breathtaking view from the summit, snow-capped peaks to the horizon, was worth every step.",
        "The jury deliberated for nine hours before finally reaching a unanimous, unexpected verdict.",
        "He argued, rather convincingly, that renewable energy is a genuinely sound economic investment.",
        "When will the next shipment arrive, and can you guarantee the fragile sensors survive transit?",
        "Despite the rain, thousands of fans sang along to every song until well past midnight tonight.",
        "The old lighthouse, abandoned since 1978, still stands defiantly on the rocky coastal cliff.",
    ];

    // Build a handful of long documents by cycling the pool with a
    // per-document offset so no two documents are identical.
    const N_DOCS: usize = 6;
    const SENTS_PER_DOC: usize = 260;
    let docs: Vec<String> = (0..N_DOCS)
        .map(|d| {
            let mut s = String::new();
            for i in 0..SENTS_PER_DOC {
                if i > 0 {
                    s.push(' ');
                }
                s.push_str(pool[(d * 7 + i) % pool.len()]);
            }
            s
        })
        .collect();

    // Model load + warmup: the first `process` call forces the lazy parse
    // of the embedded weights, so this interval covers the real load cost.
    let t0 = Instant::now();
    let nlp = Nlp::load("en_core_web_sm").unwrap();
    let _ = nlp.process("The model warms up on this one short sentence.");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("model_load_ms {load_ms:.3}");

    // Deterministic token count (used for tokens/sec).
    let total_tokens: usize = docs.iter().map(|d| nlp.process(d).tokens.len()).sum();
    println!("docs {N_DOCS}");
    println!("sentences_per_doc {SENTS_PER_DOC}");
    println!("total_tokens {total_tokens}");

    const ITERS: usize = 5;
    println!("iterations {ITERS}");

    // (a) Full pipeline: Nlp::process per document.
    let mut full_rates = Vec::with_capacity(ITERS);
    let mut full_walls = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t = Instant::now();
        let mut toks = 0usize;
        for d in &docs {
            toks += nlp.process(d).tokens.len();
        }
        let secs = t.elapsed().as_secs_f64();
        full_walls.push(secs);
        full_rates.push(toks as f64 / secs);
    }
    println!(
        "full_pipeline_median_tokens_per_sec {:.1}",
        median(&full_rates)
    );
    println!("full_pipeline_median_wall_sec {:.4}", median(&full_walls));
    println!(
        "full_pipeline_total_wall_sec {:.4}",
        full_walls.iter().sum::<f64>()
    );

    // Precompute the tagger feature rows once (excluded from the timing),
    // exactly as `Nlp::process` builds them internally.
    let feats_per_doc: Vec<Vec<[u64; features::N_FEATURES]>> = docs
        .iter()
        .map(|d| {
            let doc = nlp.process(d);
            doc.tokens
                .iter()
                .map(|t| features::token_features(&t.text, Some(t.norm.as_str()), t.trailing_space))
                .collect()
        })
        .collect();

    // (b) Tagger-only: tok2vec encode + tagger head over the feature rows.
    let tagger = tagger_nn::model();
    let mut tag_rates = Vec::with_capacity(ITERS);
    let mut tag_walls = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t = Instant::now();
        let mut toks = 0usize;
        for feats in &feats_per_doc {
            let hidden = tagger.encode(feats);
            toks += tagger.predict_from_hidden(&hidden).len();
        }
        let secs = t.elapsed().as_secs_f64();
        tag_walls.push(secs);
        tag_rates.push(toks as f64 / secs);
    }
    println!("tagger_only_median_tokens_per_sec {:.1}", median(&tag_rates));
    println!("tagger_only_median_wall_sec {:.4}", median(&tag_walls));
    println!(
        "tagger_only_total_wall_sec {:.4}",
        tag_walls.iter().sum::<f64>()
    );
}
