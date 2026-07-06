//! Noun-chunk detection from the dependency parse: an exact port of
//! spaCy's English syntax iterator
//! (`spacy/lang/en/syntax_iterators.py::noun_chunks`).

use super::{Pos, Token};

const NP_DEPS: [&str; 10] = [
    "oprd",
    "nsubj",
    "dobj",
    "nsubjpass",
    "pcomp",
    "pobj",
    "dative",
    "appos",
    "attr",
    "ROOT",
];

/// Detect base noun phrases from the dependency parse, as `(start, end)`
/// spans (end exclusive).
pub fn noun_chunks(tokens: &[Token]) -> Vec<(usize, usize)> {
    let mut chunks = Vec::new();
    let mut prev_end: i64 = -1;
    for (i, word) in tokens.iter().enumerate() {
        if !matches!(word.pos, Pos::Noun | Pos::Propn | Pos::Pron) {
            continue;
        }
        // Prevent nested chunks from being produced.
        if (word.left_edge as i64) <= prev_end {
            continue;
        }
        if NP_DEPS.contains(&word.dep.as_str()) {
            prev_end = i as i64;
            chunks.push((word.left_edge, i + 1));
        } else if word.dep == "conj" {
            // Walk up coordinated heads (`while head.dep == conj and
            // head.head.i < head.i`).
            let mut head = word.head;
            while tokens[head].dep == "conj" && tokens[head].head < head {
                head = tokens[head].head;
            }
            // If the head is an NP, and we're coordinated to it, we're an NP.
            if NP_DEPS.contains(&tokens[head].dep.as_str()) {
                prev_end = i as i64;
                chunks.push((word.left_edge, i + 1));
            }
        }
    }
    chunks
}
