//! Example: reproduce the moon-landing analysis from textnets.
//!
//! Run with: `cargo run --example moon_landing`

use rusty_textnets::prelude::*;

fn main() {
    // Use a fixed seed for reproducibility.
    params_mut(|p| p.seed = 42);

    println!("=== RustyTextnets: Moon Landing Analysis ===\n");

    let corpus = moon_landing_corpus();
    println!("{corpus}\n");

    // --- Tokenized -----------------------------------------------------
    let tidy = corpus.tokenized();
    println!(
        "Tokenized tidy-text: {} rows, total count = {}",
        tidy.rows.len(),
        tidy.sum_n()
    );

    // --- Noun phrases ----------------------------------------------------
    let np = corpus.noun_phrases().unwrap();
    println!(
        "Noun phrases: {} rows, total count = {}",
        np.rows.len(),
        np.sum_n()
    );

    // --- Build bipartite textnet -----------------------------------------
    let net = Textnet::new(&np, TextnetOptions::default()).unwrap();
    println!("\nTextnet: {} nodes, {} edges", net.vcount(), net.ecount());

    // --- Project to term network ------------------------------------------
    let words = net.project_connected(TERM);
    println!(
        "\nTerm projection: {} nodes, {} edges",
        words.vcount(),
        words.ecount()
    );

    let ev = words.eigenvector_centrality();
    let mut ranked: Vec<(&str, f64)> = words
        .node_ids()
        .iter()
        .zip(ev.iter())
        .map(|(l, &v)| (l.as_str(), v))
        .collect();
    ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("\nTop terms by eigenvector centrality:");
    for (label, score) in ranked.iter().take(10) {
        println!("  {label:<20} {score:.6}");
    }

    // --- Project to document network ---------------------------------------
    let docs = net.project_connected(DOC);
    println!(
        "\nDocument projection: {} nodes, {} edges",
        docs.vcount(),
        docs.ecount()
    );

    let spanning = docs.spanning();
    let mut ranked_docs: Vec<(&str, f64)> = docs
        .node_ids()
        .iter()
        .zip(spanning.iter())
        .map(|(l, &v)| (l.as_str(), v))
        .collect();
    ranked_docs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    println!("\nDocuments by textual spanning:");
    for (label, score) in &ranked_docs {
        println!("  {label:<20} {score:+.4}");
    }

    // --- BiRank centrality on the bipartite graph ---------------------------
    let birank_scores = net.birank();
    println!("\nBiRank scores computed for {} nodes", birank_scores.len());

    println!("\n=== Done ===");
}
