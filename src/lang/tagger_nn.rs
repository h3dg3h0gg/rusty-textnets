//! The `en_core_web_sm` part-of-speech tagger: spaCy's HashEmbedCNN
//! (tok2vec) plus a softmax tagger head, running the *actual model weights*
//! exported from the trained pipeline (`data/tagger_weights.bin`).
//!
//! Architecture (thinc layers, ported op-for-op):
//!
//! ```text
//! features (N × 6 u64)                       NORM PREFIX SUFFIX SHAPE SPACY IS_SPACE
//!   → 6 × HashEmbed (Bloom embeddings, 4 murmur-hashed rows summed)
//!   → concat (N × 576)
//!   → Maxout(96, pieces=3) → LayerNorm       projection
//!   → 4 × residual[ seq2col(window=1) → Maxout(96,3) → LayerNorm ]
//!   → Softmax(50 tags)  → argmax
//! ```
//!
//! ## Layout: tokens as columns
//!
//! The dense kernels are nalgebra GEMMs (`DMatrix<f32>` × `DMatrix<f32>`
//! dispatches to the cache-blocked SIMD `matrixmultiply` kernel). Following
//! thinc's `Ops.gemm`, the hidden state is carried as an `nI × N` matrix
//! with **one token per column**, so a layer's forward pass is a single
//! `W · X`. Because the width is 96 and a column is contiguous, a `96 × N`
//! column-major matrix has *exactly* the token-major, row-major byte layout
//! the public API returns (`storage[o + t·96] == flat[t·96 + o]`), so the
//! boundary conversions are reinterpretations, not transposes.
//!
//! `Maxout` weights arrive as `nO × nP × nI` row-major, i.e. already the
//! packed `(nO·nP) × nI` matrix; after `W · X` (mirroring
//! `thinc.layers.maxout`), row `o·nP + p` of the product holds piece `p` of
//! output `o`, so a bias-add + max-over-pieces reduction collapses it to
//! `nO × N`. `seq2col` (window 1) is fused into the GEMM per
//! `thinc.layers.expand_window`: the `3·96`-input block weight splits into
//! `[W_prev | W_self | W_next]` and the windowed product is three GEMMs
//! against column-shifted views of the padded hidden matrix, so the
//! `N × 288` windowed matrix is never materialized.

use std::collections::HashMap;
use std::sync::OnceLock;

use nalgebra::DMatrix;

use super::features::N_FEATURES;
use super::murmur::hash_id;

static WEIGHTS: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/tagger_weights.bin"
));
static MANIFEST: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/tagger_manifest.json"
));

const WIDTH: usize = 96;

struct Embed {
    table: Vec<f32>, // rows × WIDTH
    rows: u64,
    seed: u32,
    column: usize,
}

/// A thinc `Maxout` layer, pre-packed at load into GEMM-ready matrices.
struct MaxoutLayer {
    /// Packed weight `(nO·nP) × nI`, column-major. Row `o·nP + p` is the
    /// weight vector for piece `p` of output `o`.
    w: DMatrix<f32>,
    /// Window-split weights `[W_prev | W_self | W_next]`, each `(nO·nP) ×
    /// WIDTH`, for the `seq2col` CNN blocks (`nI == 3·WIDTH`). Empty for the
    /// projection maxout, which consumes the full embedding concat directly.
    w_win: Vec<DMatrix<f32>>,
    b: Vec<f32>, // nO × nP
    n_o: usize,
    n_p: usize,
    n_i: usize,
}

struct LayerNorm {
    g: Vec<f32>,
    b: Vec<f32>,
}

/// The loaded tagger model.
pub struct TaggerModel {
    embeds: Vec<Embed>,
    maxouts: Vec<MaxoutLayer>, // [0] = projection, [1..5] = CNN blocks
    lns: Vec<LayerNorm>,
    tagger_w: DMatrix<f32>, // n_tags × WIDTH
    tagger_b: Vec<f32>,
    labels: Vec<String>,
}

static MODEL: OnceLock<TaggerModel> = OnceLock::new();

fn read_f32(offset: usize, len: usize) -> Vec<f32> {
    let bytes = &WEIGHTS[offset..offset + len * 4];
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The tagger model, loaded once from the embedded weights.
pub fn model() -> &'static TaggerModel {
    MODEL.get_or_init(|| {
        let manifest: serde_json::Value =
            serde_json::from_str(MANIFEST).expect("parse tagger_manifest.json");
        let mut params: HashMap<String, &serde_json::Value> = HashMap::new();
        for p in manifest["params"].as_array().expect("params") {
            params.insert(p["name"].as_str().unwrap().to_string(), p);
        }
        let load = |name: &str| -> Vec<f32> {
            let p = params[name];
            read_f32(
                p["offset"].as_u64().unwrap() as usize,
                p["len"].as_u64().unwrap() as usize,
            )
        };

        let embeds: Vec<Embed> = manifest["embeds"]
            .as_array()
            .expect("embeds")
            .iter()
            .enumerate()
            .map(|(i, e)| Embed {
                table: load(&format!("embed_{i}_E")),
                rows: e["rows"].as_u64().unwrap(),
                seed: e["seed"].as_u64().unwrap() as u32,
                column: e["column"].as_u64().unwrap() as usize,
            })
            .collect();
        assert_eq!(embeds.len(), N_FEATURES);

        // Pack each maxout once. `from_row_slice` reinterprets the
        // `nO × nP × nI` row-major export as the `(nO·nP) × nI` matrix; the
        // load-time shape checks (symmetrical to the parser's) run on the
        // raw vectors so a mismatched re-export fails here with a clear
        // message instead of panicking on a slice mid-predict.
        let maxouts: Vec<MaxoutLayer> = (0..5)
            .map(|i| {
                let wp = params[&format!("maxout_{i}_W")];
                let n_o = wp["nO"].as_u64().unwrap() as usize;
                let n_p = wp["nP"].as_u64().unwrap() as usize;
                let n_i = wp["nI"].as_u64().unwrap() as usize;
                let w_vec = load(&format!("maxout_{i}_W"));
                let b = load(&format!("maxout_{i}_b"));
                assert_eq!(w_vec.len(), n_o * n_p * n_i, "maxout_{i}_W shape");
                assert_eq!(b.len(), n_o * n_p, "maxout_{i}_b shape");
                let w = DMatrix::from_row_slice(n_o * n_p, n_i, &w_vec);
                // seq2col blocks: split the 3·WIDTH input into the window
                // chunks [prev | self | next] once, so each shifted GEMM
                // operand is a contiguous, standard-layout matrix.
                let w_win = if n_i == 3 * WIDTH {
                    vec![
                        w.columns(0, WIDTH).into_owned(),
                        w.columns(WIDTH, WIDTH).into_owned(),
                        w.columns(2 * WIDTH, WIDTH).into_owned(),
                    ]
                } else {
                    Vec::new()
                };
                MaxoutLayer {
                    w,
                    w_win,
                    b,
                    n_o,
                    n_p,
                    n_i,
                }
            })
            .collect();
        assert_eq!(maxouts[0].n_i, N_FEATURES * WIDTH);
        assert_eq!(maxouts[1].n_i, 3 * WIDTH);

        let lns: Vec<LayerNorm> = (0..5)
            .map(|i| LayerNorm {
                g: load(&format!("ln_{i}_G")),
                b: load(&format!("ln_{i}_b")),
            })
            .collect();

        let labels: Vec<String> = manifest["tagger_labels"]
            .as_array()
            .expect("labels")
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        let n_labels = labels.len();

        let tagger_w_vec = load("tagger_W");
        let tagger_b = load("tagger_b");
        assert_eq!(tagger_w_vec.len(), n_labels * WIDTH, "tagger_W shape");
        assert_eq!(tagger_b.len(), n_labels, "tagger_b shape");
        let tagger_w = DMatrix::from_row_slice(n_labels, WIDTH, &tagger_w_vec);

        let model = TaggerModel {
            embeds,
            maxouts,
            lns,
            tagger_w,
            tagger_b,
            labels,
        };
        // Remaining load-time shape validation on the packed forms.
        for (i, e) in model.embeds.iter().enumerate() {
            assert_eq!(
                e.table.len(),
                e.rows as usize * WIDTH,
                "embed_{i}_E shape"
            );
        }
        for (i, (ln, m)) in model.lns.iter().zip(&model.maxouts).enumerate() {
            assert_eq!(ln.g.len(), m.n_o, "ln_{i}_G shape");
            assert_eq!(ln.b.len(), m.n_o, "ln_{i}_b shape");
        }
        model
    })
}

impl TaggerModel {
    /// Gather the 6 Bloom embeddings into the `nI × N` (nI = N_FEATURES ×
    /// WIDTH) column-major matrix the projection GEMM consumes. This stays a
    /// scalar gather (memory-bound, not a GEMM); it writes straight into the
    /// column-major storage, whose flat index `t·576 + offset + o` matches
    /// the token-major row-major layout of the original.
    fn embed_gather(&self, features: &[[u64; N_FEATURES]]) -> DMatrix<f32> {
        let n = features.len();
        let embed_width = N_FEATURES * WIDTH;
        let mut x = vec![0.0f32; n * embed_width];
        for (e_idx, embed) in self.embeds.iter().enumerate() {
            let offset = e_idx * WIDTH;
            for (t, feats) in features.iter().enumerate() {
                let id = feats[embed.column];
                let keys = hash_id(id, embed.seed);
                let out = &mut x[t * embed_width + offset..t * embed_width + offset + WIDTH];
                for key in keys {
                    let row = (key as u64 % embed.rows) as usize;
                    let src = &embed.table[row * WIDTH..(row + 1) * WIDTH];
                    for (o, s) in out.iter_mut().zip(src) {
                        *o += s;
                    }
                }
            }
        }
        // `from_vec` reads column-major: element (i, t) at index `i + t·576`
        // == `t·576 + i`, exactly the layout just written.
        DMatrix::from_vec(embed_width, n, x)
    }

    /// Embedding + projection stage as a `WIDTH × N` matrix (tokens as
    /// columns). Internal form shared by [`Self::embed_project`] and
    /// [`Self::encode`].
    fn embed_project_col(&self, features: &[[u64; N_FEATURES]]) -> DMatrix<f32> {
        let x = self.embed_gather(features);
        let mut h = maxout(&self.maxouts[0], &x);
        layer_norm(&self.lns[0], &mut h);
        h
    }

    /// The embedding + projection stage output (exposed for validation).
    ///
    /// Flat token-major, row-major (`WIDTH` per token) — the column-major
    /// `WIDTH × N` matrix's own storage.
    pub fn embed_project(&self, features: &[[u64; N_FEATURES]]) -> Vec<f32> {
        self.embed_project_col(features).as_slice().to_vec()
    }

    /// The tok2vec hidden states for a document (exposed for validation).
    ///
    /// The CNN encoder runs inside `with_array(..., pad=4)`: the sequence
    /// is embedded in four zero rows on each side, the residual blocks run
    /// over the padded sequence (the pad rows evolve through the blocks and
    /// influence boundary tokens), and the padding is trimmed afterwards.
    ///
    /// Returns flat token-major, row-major (`WIDTH` per token).
    pub fn encode(&self, features: &[[u64; N_FEATURES]]) -> Vec<f32> {
        const PAD: usize = 4; // encoder `with_array` pad = depth × window
        let n = features.len();
        if n == 0 {
            // Nothing to encode; skip running the CNN over the pad rows.
            return Vec::new();
        }
        let h_doc = self.embed_project_col(features); // WIDTH × n
        // [PAD zero columns, doc columns, PAD zero columns].
        let padded_n = n + 2 * PAD;
        let mut h = DMatrix::<f32>::zeros(WIDTH, padded_n);
        h.columns_mut(PAD, n).copy_from(&h_doc);
        for i in 1..5 {
            let block = self.cnn_block(i, &h);
            h += &block; // residual over the whole padded sequence
        }
        // Trim the pad columns; columns PAD..PAD+n are a contiguous slice of
        // the column-major storage == the token-major row-major hidden.
        h.as_slice()[PAD * WIDTH..(PAD + n) * WIDTH].to_vec()
    }

    /// One residual CNN block: fused `seq2col(window=1)` → `Maxout` →
    /// `LayerNorm`, returning the block output `WIDTH × padded_n` (added to
    /// the running hidden by the caller).
    fn cnn_block(&self, i: usize, h: &DMatrix<f32>) -> DMatrix<f32> {
        let m = &self.maxouts[i];
        let padded_n = h.ncols();
        let (w_prev, w_self, w_next) = (&m.w_win[0], &m.w_win[1], &m.w_win[2]);
        // Windowed maxout pre-activations `(nO·nP) × padded_n`, assembled by
        // three shifted GEMMs instead of an N×288 windowed matrix:
        //   unmaxed[:, t] = W_prev·h[:, t-1] + W_self·h[:, t] + W_next·h[:, t+1]
        // The out-of-range window positions (t-1 at column 0, t+1 at the
        // last column) contribute nothing, exactly matching seq2col's zero
        // padding at the sequence boundary.
        let mut unmaxed = w_self * h;
        if padded_n > 1 {
            // prev: column t (t≥1) gets W_prev · h[:, t-1].
            unmaxed
                .columns_mut(1, padded_n - 1)
                .gemm(1.0, w_prev, &h.columns(0, padded_n - 1), 1.0);
            // next: column t (t<padded_n-1) gets W_next · h[:, t+1].
            unmaxed
                .columns_mut(0, padded_n - 1)
                .gemm(1.0, w_next, &h.columns(1, padded_n - 1), 1.0);
        }
        let mut block = reduce_maxout(&unmaxed, &m.b, m.n_o, m.n_p);
        layer_norm(&self.lns[i], &mut block);
        block
    }

    /// Tagger head logits `n_tags × N` from the hidden matrix `WIDTH × N`:
    /// one `(n_tags × WIDTH) · (WIDTH × N)` GEMM plus the per-tag bias.
    /// Shared by [`Self::scores`] and [`Self::predict_from_hidden`] so the
    /// two never disagree.
    fn tagger_logits(&self, h: &DMatrix<f32>) -> DMatrix<f32> {
        let mut logits = &self.tagger_w * h;
        let n_tags = logits.nrows();
        for mut col in logits.column_iter_mut() {
            for tag in 0..n_tags {
                col[tag] += self.tagger_b[tag];
            }
        }
        logits
    }

    /// Tagger logits per token (exposed for validation).
    pub fn scores(&self, features: &[[u64; N_FEATURES]]) -> Vec<Vec<f32>> {
        let n = features.len();
        let flat = self.encode(features);
        if n == 0 {
            return Vec::new();
        }
        // Reinterpret the token-major row-major hidden as WIDTH × n.
        let h = DMatrix::from_column_slice(WIDTH, n, &flat);
        let logits = self.tagger_logits(&h);
        // Each column is one token's logit vector (contiguous, tag-major).
        logits
            .column_iter()
            .map(|c| c.iter().copied().collect())
            .collect()
    }

    /// Predict fine-grained (Penn Treebank) tags for a document's feature
    /// rows.
    pub fn predict(&self, features: &[[u64; N_FEATURES]]) -> Vec<&str> {
        let h = self.encode(features);
        self.predict_from_hidden(&h)
    }

    /// Predict tags from precomputed tok2vec hidden states (n × 96).
    pub fn predict_from_hidden(&self, h: &[f32]) -> Vec<&str> {
        let n = h.len() / WIDTH;
        if n == 0 {
            return Vec::new();
        }
        let hm = DMatrix::from_column_slice(WIDTH, n, h);
        let logits = self.tagger_logits(&hm);
        // Tagger head: argmax per column (first maximum, like numpy — a
        // strictly greater score wins, ties keep the earlier index).
        let mut tags = Vec::with_capacity(n);
        for col in logits.column_iter() {
            let mut best = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for (tag, &score) in col.iter().enumerate() {
                if score > best_score {
                    best_score = score;
                    best = tag;
                }
            }
            tags.push(self.labels[best].as_str());
        }
        tags
    }
}

/// Maxout over the full input width (projection block): `unmaxed = W · X`
/// then bias-add + max-over-pieces. `x` is `nI × N`, result `nO × N`.
fn maxout(layer: &MaxoutLayer, x: &DMatrix<f32>) -> DMatrix<f32> {
    let unmaxed = &layer.w * x;
    reduce_maxout(&unmaxed, &layer.b, layer.n_o, layer.n_p)
}

/// Collapse maxout pre-activations `(nO·nP) × N` to `nO × N`:
/// `y[o, t] = max_p ( unmaxed[o·nP + p, t] + b[o·nP + p] )` (mirroring
/// `thinc.layers.maxout`'s bias-add before the piecewise max).
fn reduce_maxout(unmaxed: &DMatrix<f32>, b: &[f32], n_o: usize, n_p: usize) -> DMatrix<f32> {
    let n = unmaxed.ncols();
    let mut y = DMatrix::<f32>::zeros(n_o, n);
    for (t, col) in unmaxed.column_iter().enumerate() {
        for o in 0..n_o {
            let mut best = f32::NEG_INFINITY;
            for p in 0..n_p {
                let acc = col[o * n_p + p] + b[o * n_p + p];
                if acc > best {
                    best = acc;
                }
            }
            y[(o, t)] = best;
        }
    }
    y
}

/// LayerNorm (thinc): xhat = (x - mean) / sqrt(var + 1e-8); y = xhat*G + b.
/// Mean/variance are per-token (per-column) population moments.
fn layer_norm(ln: &LayerNorm, h: &mut DMatrix<f32>) {
    let width = h.nrows() as f32;
    for mut col in h.column_iter_mut() {
        let mean: f32 = col.iter().sum::<f32>() / width;
        let var: f32 =
            col.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / width + 1e-8;
        let inv = 1.0 / var.sqrt();
        for (i, v) in col.iter_mut().enumerate() {
            *v = (*v - mean) * inv * ln.g[i] + ln.b[i];
        }
    }
}
