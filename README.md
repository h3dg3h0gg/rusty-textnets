# RustyTextnets

A Rust port of [textnets](https://github.com/jboynyc/textnets) (v0.10.4) — automated text analysis with networks, as developed by Bail (2016) and implemented in Python by Boy (2020).

Text network analysis represents a corpus of documents as a **bipartite graph** of documents and terms weighted by *tf-idf*, then **projects** it into one-mode networks (term–term or document–document) for the relational analysis of meaning.

## Fidelity to the Python implementation

This port is validated against golden outputs captured from the actual Python library (textnets 0.10.4, spaCy 3.8.14 / `en_core_web_sm`, python-igraph 1.0.0) running on the same example data. See [tests/golden_test.rs](tests/golden_test.rs).

**Exact** (bit-identical or within float tolerance of the Python outputs):

| Layer | Python | Rust | Validation |
|---|---|---|---|
| Tokenization | spaCy tokenizer | same algorithm + the real `en_core_web_sm` rules ([data/](data/)) | token strings **exact** |
| Lexical flags (`is_punct`, `is_stop`, `like_num`, `like_url`, …) | spaCy lex_attrs | line-for-line port | **exact** |
| **POS tagger** | spaCy neural tok2vec + tagger | **the actual trained weights (6MB), executed natively** | tags **exact** (1,500/1,500 validation tokens) |
| **Dependency parser** | spaCy transition-based arc-eager parser | **the actual trained weights, greedy decode + deprojectivization in Rust** | heads/deps/sentences **exact** (1,500/1,500) |
| Noun chunks | dependency-parse syntax iterator | exact port over the Rust parse | **exact** |
| Rule lemmatizer | spaCy `EnglishLemmatizer` | same algorithm + the real lookup tables | lemmas **exact** (1,500/1,500) |
| Attribute ruler (PTB→UD tag map, morphology) | spaCy patterns | exported patterns, same match semantics | POS/morph **exact** (all 179 patterns incl. `DEP` conditions) |
| tf-idf / tidy text | pandas | [src/corpus.rs](src/corpus.rs) | token counts **exact** (43/67 on the example corpus) |
| Biadjacency matrix, node/edge order | pandas `unstack` + igraph `Biadjacency` | [src/network.rs](src/network.rs) | **exact** |
| One-mode projection | float32 products: sparse (scipy CSR) for terms, dense for docs | same split — sparse postings-order accumulation for terms, so no dense vocabulary² matrix is ever allocated | ≤1e-6 |
| BiRank / HITS / CoHITS / BGRM | numpy | same iteration, full `alpha/beta/max_iter/tolerance` API | ≤1e-9 |
| Disparity filter (backbone) | scipy `quad` | closed-form integral | ≤1e-6 |
| Textual spanning | numpy | same ops incl. `ddof=1` | ≤1e-5 |
| Betweenness / closeness / harmonic / eigenvector | igraph (cost or weight) | igraph conventions (normalized closeness & harmonic, eigenvector scaled to max=1, unnormalized betweenness) | ≤1e-6 |
| Blank-language pipelines (`spacy.blank`) | per-language tokenizer rules, exceptions, stop words, number/ordinal words | same data for all 74 constructible spaCy languages ([data/blank_langs.json](data/blank_langs.json)), incl. zero-width infix splits (French/Italian/Catalan elision) | Czech / Hungarian / Irish corpora **exact**; fr/it/ca elision probes match live spaCy |
| Weighted local transitivity (Barrat), cluster metrics, modularity | igraph | [src/metrics.rs](src/metrics.rs) | ≤1e-6 |
| `Corpus`/`Textnet`/params save & load | pandas `to_sql` (SQLite) | rusqlite, same tables | roundtrip tests |

**Approximated** (by design, not by gap):

1. **Community detection** — Python uses `leidenalg` (C++); the Rust port implements the Leiden algorithm (Traag, Waltman & van Eck 2019) from scratch: queue-based fast local move, randomized refinement with the paper's well-connectedness gates (targets sampled ∝ exp(ΔH/θ), θ = 0.01, zero-gain merges included), the `n_iterations=-1` outer restart loop (the whole procedure repeats from the flat graph until a pass yields no improvement — matching what Python textnets requests), and a final connectivity pass that makes the internally-connected-communities guarantee unconditional. It optimizes the same quality functions as Python: `ModularityVertexPartition` for one-mode networks, and for the bipartite network the exact objective of `la.CPMVertexPartition.Bipartite` (the `[1, −1, −1]` multiplex construction reduces algebraically to a per-community `γ·n_docs·n_terms` penalty). Memberships are structurally comparable, not bit-identical — the RNG stream differs from leidenalg's (they are RNG-dependent in Python too). Seeded runs are reproducible across releases (the RNG is a version-pinned ChaCha12). On the example corpus both implementations find the same 3-cluster structure (sizes 7/3/3) across seeds.
2. **Plotting** — out of scope; `viz.py` has no Rust counterpart. `save_graph` writes GraphML.

The neural pipeline runs the real `en_core_web_sm` weights (MIT-licensed, ~6.3MB embedded at build time). Tagger: 6 Bloom hash-embedding tables → maxout projection → 4 residual CNN blocks (with thinc's `pad=4` sequence padding) → softmax. Parser: the shared tok2vec output → 64-dim projection → `PrecomputableAffine` (8 state-feature slots × 64 hidden × 2 maxout pieces) → hidden→106-move linear, decoded greedily through spaCy's arc-eager transition system (`Shift`/`Reduce`/`LeftArc`/`RightArc`/`Break`, with unshift and pseudo-projective `deprojectivize` post-processing). The dense layers execute as cache-blocked f32 matrix multiplies (nalgebra's `matrixmultiply` GEMM kernel, with tokens carried as columns and the window-1 convolutions fused into three shifted products), not scalar loops. Because both that blocked summation and the spaCy-vs-Rust arithmetic reassociate floating-point sums, predictions can theoretically differ on near-ties; none do across the 1,500-token validation set, and a separate 3,032-token guard ([tests/nn_refactor_guard.rs](tests/nn_refactor_guard.rs)) pins the tagger logits, tags, and the parser's heads and deps against a frozen reference so the vectorization cannot silently drift.

**Bug-for-bug notes** (three upstream issues surface when running the reference suite against python-igraph 1.0.0; the Rust port implements the *intended* semantics in each case):

1. Python textnets stores projection weights as `np.float32`; igraph 1.0.0's `pagerank(weights="weight")` silently ignores float32 attributes and computes the *unweighted* PageRank. The Rust port computes the weighted PageRank the code asks for (matching igraph < 1.0). All other centralities are unaffected.
2. For a `Textnet` built with `connected=True`, the `m` property reconstructs the matrix with `a[a == 1] = self.edges["weight"]`, which assumes the giant-component subgraph enumerates edges in row-major biadjacency order. With igraph 1.0.0 it does not, so `Textnet.save`/`load` scrambles edge weights (the reference `test_textnet_save_and_load` fails on the upstream code itself). The Rust `m()` maps weights through actual edge endpoints, so the roundtrip is lossless.
3. Constructing a `Textnet` whose `min_docs` filter leaves no edges crashes Python textnets (`KeyError: 'Attribute does not exist'` when reading `es["weight"]` from an edgeless igraph graph). The Rust port builds the empty network and saves/loads it fine.

**File compatibility:** `.corpus` / `.textnet` / `.params` files are interchangeable between the Python and Rust implementations in both directions (validated by [tests/xcompat_test.rs](tests/xcompat_test.rs) against Python-written fixtures). `doc_attrs` round-trip losslessly, including list/object values (one caveat: Python's `json.dumps` emits bare `NaN` tokens for float NaN, which is not valid JSON and is rejected on load). Corpora saved by Python with a non-bundled language model cannot be loaded, because this port validates languages eagerly.

## Usage

```rust
use rusty_textnets::prelude::*;

fn main() {
    // Fix the seed for reproducibility
    params_mut(|p| p.seed = 42);

    let corpus = moon_landing_corpus();

    // Tokenize → tidy text table (label, term, n, term_weight)
    let tidy = corpus.tokenized();

    // Build the bipartite textnet
    let net = Textnet::new(
        &tidy,
        TextnetOptions {
            min_docs: Some(1),
            ..Default::default()
        },
    )
    .expect("corpus is not empty");

    // Project to a term–term network (giant component) and rank terms
    let words = net.project_connected(TERM);
    for (term, score) in words.top_eigenvector_centrality(10) {
        println!("{term}: {score:.4}");
    }

    // Bipartite centralities, backbone extraction, clustering…
    let _ranks = net.birank();
    let backbone = words.alpha_cut(0.4);
    let _clusters = backbone.clusters();
}
```

## Error handling

Unlike the Python library (which raises exceptions), every fallible
operation returns a typed error: `CorpusError`, `NetworkError`,
`LangError`, or `ConfigError`. Constructors validate eagerly — an unknown
language code, a malformed CSV (no rows are ever silently dropped), a
label/file count mismatch, or a nonexistent column is an `Err` at
construction, not a crash (or worse, a wrong answer) later. The library
does not panic on user *data*; the few low-level functions with hard
preconditions (`Graph::add_edge` weight validity, `metrics::modularity`
membership length, `textual_spanning` squareness) document their panics
explicitly instead of returning silently wrong numbers.

## Production notes

- Console messages (info/warn) go to stderr and can be silenced with
  `msg::set_quiet(true)`; counters keep working (`msg::counts`,
  `msg::reset`). The global parameter and counter locks are
  poison-tolerant — a panic in one thread cannot brick them.
- NLP runs in parallel across documents (order-preserving,
  deterministic) when the corpus has at least as many documents as
  available cores, mirroring Python's thread pool.
- Long-running operations (the NLP pipeline and backbone extraction)
  report progress through an optional observer hook — implement
  `progress::ProgressObserver` and register it with
  `progress::set_observer` to drive an `indicatif` bar, a log line, or a
  test counter. No rendering dependency is baked into the crate, and the
  `progress_bar` parameter gates emission (Python parity).
- The `cost` edge semantics snapshot `tuning_parameter` at graph/projection
  construction time, exactly like Python's baked-in `cost` attribute —
  changing the parameter afterwards does not retroactively change a built
  network's shortest-path metrics.
- The English model weights (~6.3 MB) and blank-language tables (~5.3 MB)
  are embedded in the binary and parsed lazily on first use; expect a
  one-time first-call cost and that footprint even if you only use one
  language.
- The tagger and parser dense layers run as cache-blocked SIMD matrix
  multiplies (via `nalgebra`), so the neural pipeline sustains tens of
  thousands of tokens per second on top of the across-document
  parallelism. `cargo run --release --example bench_nlp` reports the
  throughput on your machine.

Requires Rust 1.85+ (edition 2024).

Run the included example:

```sh
cargo run --example moon_landing
```

## Tests

```sh
cargo test
```

- [tests/integration.rs](tests/integration.rs) — a 1:1 port of the Python `tests/test_textnets.py` suite (24 tests; the 6 plot tests and the HTML-repr test are omitted with the plotting layer).
- [tests/golden_test.rs](tests/golden_test.rs) — validation against [tests/golden.json](tests/golden.json), generated from the real Python library by [tools/generate_golden.py](tools/generate_golden.py).

## Architecture

```
src/
├── lib.rs          — crate root (mirrors textnets/__init__.py)
├── config.rs       — global params + sqlite save/load   (config.py)
├── corpus.rs       — Corpus, TidyText, tf-idf           (corpus.py)
├── network.rs      — Textnet, ProjectedTextnet, bipartite_rank,
│                     textual_spanning, disparity_filter (network.py)
├── graph.rs        — weighted graph + GraphML           (replaces igraph)
├── metrics.rs      — centralities, transitivity, Leiden (replaces igraph/leidenalg)
├── msg.rs          — counting console messages          (replaces wasabi)
├── examples.rs     — moon_landing, digitalisierung      (examples.py)
└── lang/           — NLP pipeline                       (replaces spaCy)
    ├── tokenizer.rs   — spaCy's tokenizer algorithm + real English rules
    ├── lex_attrs.rs   — is_punct/like_num/like_url/… (line-for-line)
    ├── stop_words.rs  — spaCy stop-word lists for 76 languages
    ├── lemmatizer.rs  — spaCy's rule lemmatizer + real lookup tables
    ├── murmur.rs      — spaCy/thinc hash functions (validated on vectors)
    ├── features.rs    — NORM/PREFIX/SUFFIX/SHAPE feature extraction
    ├── tagger_nn.rs   — the actual en_core_web_sm tagger network
    ├── parser.rs      — the actual en_core_web_sm dependency parser
    │                    (arc-eager transitions + greedy decode)
    ├── attribute_ruler.rs — PTB→UD tag map + morphology patterns
    └── noun_chunks.rs — spaCy's English noun-chunk syntax iterator
data/               — rule tables extracted from en_core_web_sm 3.8
tools/              — scripts to regenerate data/ and tests/golden.json
```

## License

GPL-3.0-only, matching the original `textnets` package.
