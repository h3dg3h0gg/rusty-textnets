//! The `en_core_web_sm` dependency parser: spaCy's transition-based
//! arc-eager parser running the actual trained weights
//! (`data/parser_weights.bin`).
//!
//! Ported from `spacy/pipeline/_parser_internals/_state.pxd` (parse state),
//! `arc_eager.pyx` (transition system), `ml/parser_model.pyx` +
//! `ml/_precomputable_affine.py` (scoring), and
//! `spacy/tokens/doc.pyx::set_children_from_heads` (edges and sentence
//! starts).
//!
//! Scoring per state: the shared tok2vec output (96) is projected to 64
//! dims per token, pre-multiplied through the `PrecomputableAffine`
//! (8 feature slots × 64 hidden × 2 maxout pieces), then each parse state
//! sums the slabs of its 8 context tokens (a learned `pad` slab standing in
//! for missing tokens), adds the bias, takes the piece-wise maximum, and
//! applies the hidden→moves linear layer. The best-scoring *valid*
//! transition is applied greedily until the state is final.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use nalgebra::DMatrix;

static WEIGHTS: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/parser_weights.bin"
));
static MANIFEST: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/data/parser_manifest.json"
));

const N_FEATS: usize = 8;
const HIDDEN: usize = 64;
const PIECES: usize = 2;
const TOKVEC: usize = 96;
/// Slab size per (token, feature slot): HIDDEN × PIECES.
const SLAB: usize = HIDDEN * PIECES;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoveKind {
    Shift,
    Reduce,
    Left,
    Right,
    Break,
}

struct Move {
    kind: MoveKind,
    /// Dependency label (index into `labels`) for Left/Right arcs.
    label: usize,
    /// Is this the special `subtok` label?
    is_subtok: bool,
}

/// The loaded parser model.
///
/// The two dense pre-passes are pre-packed as `DMatrix<f32>` (tokens as
/// columns) so each is a single nalgebra GEMM; the state-dependent greedy
/// transition loop stays scalar (~16k MACs/token, negligible).
pub struct ParserModel {
    proj_w: DMatrix<f32>,  // HIDDEN × TOKVEC  (64 × 96)
    proj_b: Vec<f32>,      // 64
    lower_w: DMatrix<f32>, // (nF·nO·nP) × nI  (1024 × 64)
    lower_b: Vec<f32>,     // 128 (nO × nP)
    lower_pad: Vec<f32>,   // 8 × 128 (nF, nO, nP)
    upper_w: Vec<f32>,     // n_moves × 64
    upper_b: Vec<f32>,     // n_moves
    moves: Vec<Move>,
    /// Dependency label strings (indexed by `Move::label`).
    pub labels: Vec<String>,
}

static MODEL: OnceLock<ParserModel> = OnceLock::new();

fn read_f32(offset: usize, len: usize) -> Vec<f32> {
    WEIGHTS[offset..offset + len * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The parser model, loaded once from the embedded weights.
pub fn model() -> &'static ParserModel {
    MODEL.get_or_init(|| {
        let manifest: serde_json::Value =
            serde_json::from_str(MANIFEST).expect("embedded parser_manifest.json is valid JSON");
        // The decoder sets unseen-class scores to the batch minimum; this
        // export has none, and the fast path below relies on that. Fail
        // loudly if a future re-export changes it.
        assert!(
            manifest["unseen_classes"]
                .as_array()
                .is_none_or(Vec::is_empty),
            "parser export has unseen classes; the decoder does not handle them"
        );
        let mut params: HashMap<&str, &serde_json::Value> = HashMap::new();
        for p in manifest["params"]
            .as_array()
            .expect("parser manifest lists its params")
        {
            params.insert(p["name"].as_str().unwrap(), p);
        }
        let load = |name: &str| -> Vec<f32> {
            let p = params[name];
            read_f32(
                p["offset"].as_u64().unwrap() as usize,
                p["len"].as_u64().unwrap() as usize,
            )
        };
        let mut labels: Vec<String> = Vec::new();
        let mut label_idx = |s: &str| -> usize {
            if let Some(i) = labels.iter().position(|l| l == s) {
                i
            } else {
                labels.push(s.to_string());
                labels.len() - 1
            }
        };
        let moves: Vec<Move> = manifest["move_names"]
            .as_array()
            .expect("move_names")
            .iter()
            .map(|v| {
                let name = v.as_str().unwrap();
                let (kind, label) = match name {
                    "S" => (MoveKind::Shift, ""),
                    "D" => (MoveKind::Reduce, ""),
                    _ => match name.split_once('-') {
                        Some(("L", l)) => (MoveKind::Left, l),
                        Some(("R", l)) => (MoveKind::Right, l),
                        Some(("B", l)) => (MoveKind::Break, l),
                        _ => panic!("unknown move name: {name}"),
                    },
                };
                Move {
                    kind,
                    label: if label.is_empty() {
                        0
                    } else {
                        label_idx(label)
                    },
                    is_subtok: label == "subtok",
                }
            })
            .collect();
        // Load the raw parameter vectors, then validate the export against
        // the compiled-in network dimensions so a mismatched re-export fails
        // at load with a clear message instead of producing garbage scores
        // or index panics mid-parse. The two dense pre-pass weights are then
        // packed once into GEMM-ready `DMatrix`es (tokens as columns).
        let n_moves = moves.len();
        let proj_w_vec = load("proj_W");
        let proj_b = load("proj_b");
        let lower_w_vec = load("lower_W");
        let lower_b = load("lower_b");
        let lower_pad = load("lower_pad");
        let upper_w = load("upper_W");
        let upper_b = load("upper_b");
        assert_eq!(proj_w_vec.len(), HIDDEN * TOKVEC, "proj_W shape");
        assert_eq!(proj_b.len(), HIDDEN, "proj_b shape");
        assert_eq!(
            lower_w_vec.len(),
            N_FEATS * HIDDEN * PIECES * HIDDEN,
            "lower_W shape"
        );
        assert_eq!(lower_b.len(), SLAB, "lower_b shape");
        assert_eq!(lower_pad.len(), N_FEATS * SLAB, "lower_pad shape");
        assert_eq!(upper_w.len(), n_moves * HIDDEN, "upper_W shape");
        assert_eq!(upper_b.len(), n_moves, "upper_b shape");
        // `proj_W` is (nO, nI) row-major → HIDDEN × TOKVEC directly.
        // `lower_W` is (nF, nO, nP, nI) row-major → the packed
        // (nF·nO·nP) × nI matrix, so row `f·SLAB + o·nP + p` is the weight
        // producing feature slot `f`'s piece-`p` pre-activation of hidden
        // unit `o`. A single `lower_W · t64` fills every token's 8 slabs.
        ParserModel {
            proj_w: DMatrix::from_row_slice(HIDDEN, TOKVEC, &proj_w_vec),
            proj_b,
            lower_w: DMatrix::from_row_slice(N_FEATS * HIDDEN * PIECES, HIDDEN, &lower_w_vec),
            lower_b,
            lower_pad,
            upper_w,
            upper_b,
            moves,
            labels,
        }
    })
}

// ---------------------------------------------------------------------------
// Parse state (port of StateC)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Arc {
    head: i32,
    child: i32,
    label: usize,
}

struct State {
    length: i32,
    heads: Vec<i32>,
    labels: Vec<usize>,
    stack: Vec<i32>,
    rebuffer: Vec<i32>,
    left_arcs: HashMap<i32, Vec<Arc>>,
    right_arcs: HashMap<i32, Vec<Arc>>,
    unshiftable: Vec<bool>,
    sent_starts: HashSet<i32>,
    b_i: i32,
}

impl State {
    fn new(n: usize) -> Self {
        State {
            length: n as i32,
            heads: vec![-1; n],
            labels: vec![0; n],
            stack: Vec::new(),
            rebuffer: Vec::new(),
            left_arcs: HashMap::new(),
            right_arcs: HashMap::new(),
            unshiftable: vec![false; n],
            sent_starts: HashSet::new(),
            b_i: 0,
        }
    }

    fn s(&self, i: i32) -> i32 {
        if i < 0 || i as usize >= self.stack.len() {
            return -1;
        }
        self.stack[self.stack.len() - (i as usize + 1)]
    }

    fn b(&self, i: i32) -> i32 {
        if i < 0 {
            return -1;
        }
        let i = i as usize;
        if i < self.rebuffer.len() {
            self.rebuffer[self.rebuffer.len() - (i + 1)]
        } else {
            let b_i = self.b_i + (i - self.rebuffer.len()) as i32;
            if b_i >= self.length { -1 } else { b_i }
        }
    }

    /// idx-th valid child counted from the end of the arcs vector
    /// (mirrors `nth_child`).
    fn nth_child(arcs_map: &HashMap<i32, Vec<Arc>>, head: i32, idx: i32) -> i32 {
        if idx < 1 {
            return -1;
        }
        let Some(arcs) = arcs_map.get(&head) else {
            return -1;
        };
        let mut child_index = 0;
        for arc in arcs.iter().rev() {
            if arc.child != -1 {
                child_index += 1;
                if child_index == idx {
                    return arc.child;
                }
            }
        }
        -1
    }

    fn l(&self, head: i32, idx: i32) -> i32 {
        Self::nth_child(&self.left_arcs, head, idx)
    }

    fn r(&self, head: i32, idx: i32) -> i32 {
        Self::nth_child(&self.right_arcs, head, idx)
    }

    fn buffer_length(&self) -> i32 {
        (self.length - self.b_i) + self.rebuffer.len() as i32
    }

    fn stack_depth(&self) -> i32 {
        self.stack.len() as i32
    }

    fn eol(&self) -> bool {
        self.buffer_length() == 0
    }

    fn is_final(&self) -> bool {
        self.stack_depth() <= 0 && self.eol()
    }

    fn is_sent_start(&self, word: i32) -> bool {
        // Fresh docs carry no pre-set boundaries; only Break-inserted ones.
        word >= 0 && word < self.length && self.sent_starts.contains(&word)
    }

    fn has_head(&self, child: i32) -> bool {
        self.heads[child as usize] >= 0
    }

    fn h(&self, child: i32) -> i32 {
        if child < 0 || child >= self.length {
            -1
        } else {
            self.heads[child as usize]
        }
    }

    fn is_unshiftable(&self, item: i32) -> bool {
        item >= 0 && (item as usize) < self.unshiftable.len() && self.unshiftable[item as usize]
    }

    fn set_reshiftable(&mut self, item: i32) {
        if item >= 0 && (item as usize) < self.unshiftable.len() {
            self.unshiftable[item as usize] = false;
        }
    }

    fn push(&mut self) {
        let b0 = if let Some(&top) = self.rebuffer.last() {
            self.rebuffer.pop();
            top
        } else {
            let b0 = self.b_i;
            self.b_i += 1;
            b0
        };
        self.stack.push(b0);
    }

    fn pop(&mut self) {
        self.stack.pop();
    }

    fn unshift(&mut self) {
        let s0 = *self.stack.last().unwrap();
        self.unshiftable[s0 as usize] = true;
        self.rebuffer.push(s0);
        self.stack.pop();
    }

    /// Mirrors `map_del_arc`: pop if last, else tombstone in place.
    ///
    /// Quirk: in *compiled* spaCy 3.8.14 the non-last (tombstone) branch is
    /// a no-op — Cython's value semantics mutate a local `ArcC` copy, so
    /// the arc stays visible to the `L()`/`R()` features. This port writes
    /// the tombstone as the source *intends*. The branch is unreachable in
    /// greedy arc-eager decoding (a stack token's head arc is always last
    /// in its head's vector when LeftArc re-attaches), so the two never
    /// observably diverge; if a new transition ever makes it reachable,
    /// revisit this to match the compiled behavior.
    fn map_del_arc(arcs_map: &mut HashMap<i32, Vec<Arc>>, h_i: i32, c_i: i32) {
        let Some(arcs) = arcs_map.get_mut(&h_i) else {
            return;
        };
        if arcs.is_empty() {
            return;
        }
        let last = *arcs.last().unwrap();
        if last.head == h_i && last.child == c_i {
            arcs.pop();
        } else {
            for i in 0..arcs.len() - 1 {
                if arcs[i].head == h_i && arcs[i].child == c_i {
                    arcs[i].head = -1;
                    arcs[i].child = -1;
                    arcs[i].label = 0;
                    break;
                }
            }
        }
    }

    fn del_arc(&mut self, h_i: i32, c_i: i32) {
        if h_i > c_i {
            Self::map_del_arc(&mut self.left_arcs, h_i, c_i);
        } else {
            Self::map_del_arc(&mut self.right_arcs, h_i, c_i);
        }
    }

    fn add_arc(&mut self, head: i32, child: i32, label: usize) {
        if self.has_head(child) {
            self.del_arc(self.h(child), child);
        }
        let arc = Arc { head, child, label };
        if head > child {
            self.left_arcs.entry(head).or_default().push(arc);
        } else {
            self.right_arcs.entry(head).or_default().push(arc);
        }
        self.heads[child as usize] = head;
        self.labels[child as usize] = label;
    }

    /// The 8-feature context template (`set_context_tokens`, n = 8).
    fn context_tokens(&self) -> [i32; N_FEATS] {
        [
            self.b(0),
            self.b(1),
            self.s(0),
            self.s(1),
            self.s(2),
            self.l(self.b(0), 1),
            self.l(self.s(0), 1),
            self.r(self.s(0), 1),
        ]
    }
}

// ---------------------------------------------------------------------------
// Transitions (port of arc_eager.pyx)
// ---------------------------------------------------------------------------

fn is_valid(state: &State, mv: &Move) -> bool {
    match mv.kind {
        MoveKind::Shift => {
            state.stack_depth() == 0
                || (state.buffer_length() >= 2
                    && !state.is_sent_start(state.b(0))
                    && !state.is_unshiftable(state.b(0)))
        }
        // (`cannot_sent_start` is always false on fresh docs.)
        MoveKind::Reduce => state.stack_depth() > 0,
        MoveKind::Left | MoveKind::Right => {
            state.stack_depth() > 0
                && state.buffer_length() > 0
                && !state.is_sent_start(state.b(0))
                && !(mv.is_subtok && state.s(0) != state.b(0) - 1)
        }
        MoveKind::Break => {
            state.buffer_length() >= 2
                && state.b(1) == state.b(0) + 1
                && !state.is_sent_start(state.b(1))
        }
    }
}

fn apply(state: &mut State, mv: &Move) {
    match mv.kind {
        MoveKind::Shift => state.push(),
        MoveKind::Reduce => {
            if state.has_head(state.s(0)) || state.stack_depth() == 1 {
                state.pop();
            } else {
                state.unshift();
            }
        }
        MoveKind::Left => {
            let (b0, s0) = (state.b(0), state.s(0));
            state.add_arc(b0, s0, mv.label);
            state.set_reshiftable(b0);
            state.pop();
        }
        MoveKind::Right => {
            let (s0, b0) = (state.s(0), state.b(0));
            state.add_arc(s0, b0, mv.label);
            state.push();
        }
        MoveKind::Break => {
            let b1 = state.b(1);
            state.sent_starts.insert(b1);
        }
    }
}

// ---------------------------------------------------------------------------
// Parse result and decoding
// ---------------------------------------------------------------------------

/// A dependency parse for one document.
pub struct Parse {
    /// Head token index per token (self-index for roots).
    pub heads: Vec<usize>,
    /// Dependency label per token (`ROOT` for roots).
    pub deps: Vec<String>,
    /// Sentence-start flags (from tree roots' left edges).
    pub sent_starts: Vec<bool>,
    /// Left edge of each token's subtree.
    pub left_edges: Vec<usize>,
}

impl ParserModel {
    /// Parse a document given its tok2vec hidden states (n × 96, from the
    /// shared [`tagger_nn`](super::tagger_nn) encoder).
    pub fn parse(&self, tokvecs: &[f32]) -> Parse {
        let n = tokvecs.len() / TOKVEC;
        if n == 0 {
            return Parse {
                heads: Vec::new(),
                deps: Vec::new(),
                sent_starts: Vec::new(),
                left_edges: Vec::new(),
            };
        }

        // 1. Project tok2vec to 64 dims per token: t64 = proj_W · X + proj_b.
        //    `tokvecs` is token-major row-major (WIDTH per token), which is
        //    exactly a column-major TOKVEC × N matrix (tokens as columns).
        let x = DMatrix::from_column_slice(TOKVEC, n, tokvecs);
        let mut t64 = &self.proj_w * &x; // HIDDEN × N
        for mut col in t64.column_iter_mut() {
            for (o, v) in col.iter_mut().enumerate() {
                *v += self.proj_b[o];
            }
        }

        // 2. Precompute per-token feature slabs (PrecomputableAffine) with a
        //    single GEMM: cache = lower_W(8·64·2, 64) · t64  →  (8·128) × N.
        //    Column-major storage `row + t·1024` == the token-major
        //    row-major `t·1024 + row` the transition loop indexes below (no
        //    bias — `lower_b` is added per state in the loop).
        let cache_width = N_FEATS * SLAB;
        let cache_mat = &self.lower_w * &t64; // (N_FEATS·SLAB) × N
        let cache = cache_mat.as_slice();

        // 3. Greedy transition loop.
        let n_moves = self.moves.len();
        let mut state = State::new(n);
        // Scratch buffer reused across transitions (~2n steps per doc).
        let mut unmaxed = vec![0.0f32; SLAB];
        while !state.is_final() {
            let ids = state.context_tokens();
            // unmaxed = Σ_f slab(ids[f]) + b
            unmaxed.copy_from_slice(&self.lower_b);
            for (f, &id) in ids.iter().enumerate() {
                let slab = if id < 0 {
                    &self.lower_pad[f * SLAB..(f + 1) * SLAB]
                } else {
                    let base = id as usize * cache_width + f * SLAB;
                    &cache[base..base + SLAB]
                };
                for (u, s) in unmaxed.iter_mut().zip(slab) {
                    *u += s;
                }
            }
            // Maxout over pieces.
            let mut hidden = [0.0f32; HIDDEN];
            for (j, h) in hidden.iter_mut().enumerate() {
                let a = unmaxed[j * PIECES];
                let b = unmaxed[j * PIECES + 1];
                *h = if a >= b { a } else { b };
            }
            //

            // Upper layer → move scores; pick best valid (first max).
            let mut best: i32 = -1;
            let mut best_score = f32::NEG_INFINITY;
            for m in 0..n_moves {
                if !is_valid(&state, &self.moves[m]) {
                    continue;
                }
                let wrow = &self.upper_w[m * HIDDEN..(m + 1) * HIDDEN];
                let mut score = self.upper_b[m];
                for (w, v) in wrow.iter().zip(&hidden) {
                    score += w * v;
                }
                if best == -1 || score > best_score {
                    best = m as i32;
                    best_score = score;
                }
            }
            if best < 0 {
                // No valid moves (cannot happen in arc-eager); bail out.
                break;
            }
            apply(&mut state, &self.moves[best as usize]);
        }

        // 4. Annotations (mirrors `ArcEager.set_annotations` +
        //    `set_children_from_heads`).
        let mut heads: Vec<usize> = (0..n).collect();
        let mut deps: Vec<String> = vec!["ROOT".to_string(); n];
        for (child, &head) in state.heads.iter().enumerate() {
            if head >= 0 {
                heads[child] = head as usize;
                deps[child] = self.labels[state.labels[child]].clone();
            }
        }
        // Tokens that ended up self-headed get the ROOT label.
        for i in 0..n {
            if heads[i] == i {
                deps[i] = "ROOT".to_string();
            }
        }
        deprojectivize(&mut heads, &mut deps);
        let (left_edges, _, sent_starts) = set_children_from_heads(&heads);
        Parse {
            heads,
            deps,
            sent_starts,
            left_edges,
        }
    }
}

/// Port of `nonproj.deprojectivize`: reattach arcs with decorated labels
/// (Nivre & Nilsson 2005 HEAD scheme). For each arc labeled `X||Y`, search
/// breadth-first from the token's head for the first descendant labeled
/// `Y`, make it the new head, and relabel the arc `X`.
///
/// spaCy runs `set_children_from_heads` once at deprojectivize entry; the
/// l/r edges it computes go *stale* as arcs are reattached below (spaCy
/// writes raw `TokenC.head` without refreshing edges), and
/// `_find_new_head`'s child enumeration is bounded by those stale windows
/// while comparing *live* heads. Mirrored exactly here — with two or more
/// decorated arcs in one document, a fresh-window search could find heads
/// spaCy misses.
fn deprojectivize(heads: &mut [usize], deps: &mut [String]) {
    let n = heads.len();
    let (l_edge, r_edge, _) = set_children_from_heads(heads);
    for i in 0..n {
        let Some((new_label, head_label)) = deps[i]
            .split_once("||")
            .map(|(a, b)| (a.to_string(), b.to_string()))
        else {
            continue;
        };
        let new_head = find_new_head(heads, deps, &l_edge, &r_edge, i, &head_label);
        heads[i] = new_head;
        deps[i] = new_label;
    }
}

/// Port of `nonproj._find_new_head`: breadth-first over the tree starting
/// from the token's head; children are visited in surface order.
///
/// `Token.children` = `lefts` ∪ `rights`: the positions inside the node's
/// (stale, pre-deprojectivize) `l_edge..=r_edge` window whose *live* head
/// is the node, in ascending surface order. (spaCy also skips space
/// tokens; this port never produces them.)
fn find_new_head(
    heads: &[usize],
    deps: &[String],
    l_edge: &[usize],
    r_edge: &[usize],
    token: usize,
    head_label: &str,
) -> usize {
    let n = heads.len();
    let children = |q: usize| -> Vec<usize> {
        (l_edge[q]..=r_edge[q])
            .filter(|&j| j != q && heads[j] == q)
            .collect()
    };
    let mut queue = vec![heads[token]];
    // spaCy's BFS has no cycle guard (live heads can in principle form a
    // cycle after a reattachment); cap the level count at n so a
    // pathological parse degrades to "keep the old head" instead of
    // hanging.
    for _ in 0..n {
        if queue.is_empty() {
            break;
        }
        let mut next_queue = Vec::new();
        for &qtoken in &queue {
            for child in children(qtoken) {
                if child == token {
                    continue;
                }
                if deps[child] == head_label {
                    return child;
                }
                next_queue.push(child);
            }
        }
        queue = next_queue;
    }
    heads[token]
}

/// Port of `set_children_from_heads`: iterative left/right edge
/// propagation (up to 12 passes for non-projective trees, matching
/// spaCy's `loop_count > 10` post-pass break), then sentence starts at
/// each root's left edge. Returns `(l_edge, r_edge, sent_starts)`.
fn set_children_from_heads(heads: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<bool>) {
    let n = heads.len();
    let mut l_edge: Vec<usize> = (0..n).collect();
    let mut r_edge: Vec<usize> = (0..n).collect();
    for loop_count in 0..=11 {
        // Forward pass: propagate edges to heads.
        for i in 0..n {
            let head = heads[i];
            if l_edge[i] < l_edge[head] {
                l_edge[head] = l_edge[i];
            }
            if r_edge[i] > r_edge[head] {
                r_edge[head] = r_edge[i];
            }
        }
        // Backward pass.
        for i in (0..n).rev() {
            let head = heads[i];
            if r_edge[i] > r_edge[head] {
                r_edge[head] = r_edge[i];
            }
            if l_edge[i] < l_edge[head] {
                l_edge[head] = l_edge[i];
            }
        }
        // Check whether all heads lie within their sentences.
        let mut sent_starts: HashSet<usize> = HashSet::new();
        for i in 0..n {
            if heads[i] == i {
                sent_starts.insert(l_edge[i]);
            }
        }
        let mut ok = true;
        let mut curr_start = 0usize;
        for i in 0..n {
            if (i > 0 && sent_starts.contains(&i)) || i == n - 1 {
                let curr_end = i;
                if heads[curr_start..curr_end]
                    .iter()
                    .any(|&h| h < curr_start || h > curr_end)
                {
                    ok = false;
                }
                if !ok {
                    break;
                }
                curr_start = i;
            }
        }
        if ok || loop_count > 10 {
            break;
        }
    }
    let mut sent_starts = vec![false; n];
    for i in 0..n {
        if heads[i] == i {
            sent_starts[l_edge[i]] = true;
        }
    }
    (l_edge, r_edge, sent_starts)
}
