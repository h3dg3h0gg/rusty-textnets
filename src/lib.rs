//! # rusty-textnets
//!
//! A Rust port of the Python [`textnets`](https://github.com/jboynyc/textnets)
//! library by John D. Boy (citation: Boy 2020; functionality based on
//! Bail 2016): automated text analysis with networks.
//!
//! A textnet is a bipartite network of documents and terms, weighted by
//! *tf-idf*, which can be projected into one-mode document-to-document or
//! term-to-term networks for the relational analysis of meanings.
//!
//! ## Quick start
//! ```
//! use rusty_textnets as tn;
//!
//! let corpus = tn::examples::moon_landing_corpus();
//! let tidy = corpus.tokenized();
//! let net = tn::Textnet::new(&tidy, tn::TextnetOptions::default()).unwrap();
//! let words = net.project(tn::TERM);
//! println!("{}", words.summary());
//! ```
//!
//! ## Fidelity
//!
//! The numeric and graph layers (tf-idf, biadjacency construction,
//! projections, BiRank/HITS/CoHITS/BGRM, disparity filter, textual
//! spanning, centralities, save/load) are algorithmically identical to the
//! Python implementation. The English NLP layer executes the actual
//! `en_core_web_sm` pipeline natively — tokenizer rules, lexical
//! attributes, the trained neural POS tagger and dependency parser,
//! attribute ruler, rule lemmatizer, and noun-chunk iterator — validated
//! token-exactly against spaCy outputs. Community detection reimplements
//! the Leiden algorithm (results are structurally comparable, not
//! bit-identical — they are RNG-dependent in Python too). Plotting is out
//! of scope.
//!
//! ## Errors
//!
//! Fallible operations (construction from user data, file I/O, language
//! selection) return [`CorpusError`], [`NetworkError`], or
//! [`LangError`]; the library does not panic on bad input.

pub mod config;
pub mod corpus;
pub mod examples;
pub mod graph;
pub mod lang;
pub mod metrics;
pub mod msg;
pub mod network;
pub mod progress;

pub mod prelude;

pub use config::{ConfigError, Params, init_seed, params, params_mut, set_params};
pub use corpus::{Corpus, CorpusError, LANGS, NounPhraseOptions, TidyRow, TidyText, TokenOptions};
pub use graph::{AttrValue, Graph};
pub use lang::LangError;
pub use progress::{ProgressObserver, Task, clear_observer, set_observer};
pub use network::{
    BiadjacencyMatrix, ClusterNodes, DOC, DocAttrs, NetworkError, NodeType, Normalizer,
    BipartiteRankOptions, ProjectedTextnet, TERM, Textnet, TextnetOptions, bipartite_rank,
    disparity_filter,
    giant_component, matrix_from_tidy_text, textual_spanning,
};

/// Load a corpus from file (mirrors `tn.load_corpus`).
///
/// # Errors
///
/// See [`Corpus::load`].
#[cfg(feature = "persistence")]
pub fn load_corpus(source: impl AsRef<std::path::Path>) -> Result<Corpus, CorpusError> {
    Corpus::load(source)
}

/// Load a textnet from file (mirrors `tn.load_textnet`).
///
/// # Errors
///
/// See [`Textnet::load`].
#[cfg(feature = "persistence")]
pub fn load_textnet(source: impl AsRef<std::path::Path>) -> Result<Textnet, NetworkError> {
    Textnet::load(source)
}

/// Save the last figure (mirrors `tn.savefig`).
///
/// Plotting is not implemented in the Rust port, so this always warns that
/// there is no figure to save — the same behaviour Python exhibits when no
/// plot was drawn.
pub fn savefig(_target: impl AsRef<std::path::Path>) {
    msg::warn("No figure to save.");
}
