//! Graph algorithms replacing igraph and leidenalg: centrality measures
//! (with igraph's normalization conventions), weighted local transitivity,
//! modularity, and Leiden community detection (Traag, Waltman & van Eck
//! 2019).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

use indexmap::IndexMap;
use rand::Rng;
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha12Rng;

use crate::config::params;
use crate::graph::Graph;
use crate::network::NodeType;

// ===========================================================================
// Weighted shortest paths (cost = 1 / weight^tuning, like Python's "cost"
// edge attribute)
// ===========================================================================

/// CSR adjacency with precomputed Dijkstra costs (`1 / w^tuning`).
///
/// Built once per metrics call so the `powf` runs once per directed edge
/// instead of once per relaxation, and so the shortest-path hot loops walk
/// contiguous arrays instead of per-node hash maps.
struct CostAdj {
    offsets: Vec<usize>,
    targets: Vec<usize>,
    costs: Vec<f64>,
}

impl CostAdj {
    fn build(g: &Graph, tuning: f64) -> Self {
        let n = g.vcount();
        let m2 = 2 * g.ecount();
        let mut offsets = Vec::with_capacity(n + 1);
        let mut targets = Vec::with_capacity(m2);
        let mut costs = Vec::with_capacity(m2);
        offsets.push(0);
        for v in 0..n {
            for (u, w) in g.neighbors_weighted(v) {
                let cost = 1.0 / w.powf(tuning);
                // `Graph::add_edge` rejects NaN/negative weights, so costs
                // are non-negative and non-NaN (+∞ only for zero weights).
                debug_assert!(!cost.is_nan() && cost >= 0.0, "invalid edge cost {cost}");
                targets.push(u);
                costs.push(cost);
            }
            offsets.push(targets.len());
        }
        Self {
            offsets,
            targets,
            costs,
        }
    }

    fn neighbors(&self, v: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (lo, hi) = (self.offsets[v], self.offsets[v + 1]);
        self.targets[lo..hi]
            .iter()
            .zip(&self.costs[lo..hi])
            .map(|(&u, &c)| (u, c))
    }
}

/// Relative tie tolerance for weighted shortest-path comparisons: scales
/// with the path length so that graphs with tiny edge costs (huge weights)
/// don't spuriously merge distinct path lengths, as a flat absolute epsilon
/// would. Callers must pass a finite `d`.
fn tie_eps(d: f64) -> f64 {
    1e-12 * d.max(1.0)
}

/// Dijkstra distances from `source` into the reusable buffers.
///
/// Heap keys are `f64::to_bits(cost) as u64`: for non-negative, non-NaN
/// floats the IEEE-754 bit pattern (as an unsigned integer) orders exactly
/// like the value, which `CostAdj::build` guarantees. Do not push negative
/// or NaN keys — their bit patterns would sort above +∞.
fn dijkstra_into(
    adj: &CostAdj,
    source: usize,
    dist: &mut [f64],
    visited: &mut [bool],
    heap: &mut BinaryHeap<Reverse<(u64, usize)>>,
) {
    dist.fill(f64::INFINITY);
    visited.fill(false);
    heap.clear();
    dist[source] = 0.0;
    heap.push(Reverse((0f64.to_bits(), source)));
    while let Some(Reverse((_, u))) = heap.pop() {
        if visited[u] {
            continue;
        }
        visited[u] = true;
        for (v, cost) in adj.neighbors(u) {
            if visited[v] {
                continue;
            }
            let alt = dist[u] + cost;
            if alt < dist[v] {
                dist[v] = alt;
                heap.push(Reverse((alt.to_bits(), v)));
            }
        }
    }
}

/// Weighted betweenness centrality (mirrors
/// `graph.betweenness(weights="cost")`, unnormalized, each unordered pair
/// counted once).
pub fn betweenness_centrality(g: &Graph) -> Vec<f64> {
    let n = g.vcount();
    let adj = CostAdj::build(g, g.cost_tuning());
    let mut betweenness = vec![0.0; n];

    // Buffers reused across sources (clearing is O(n); reallocating n
    // vectors per source — especially `preds`' inner vectors — is not).
    let mut dist = vec![f64::INFINITY; n];
    let mut sigma = vec![0.0f64; n];
    let mut delta = vec![0.0f64; n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut visited = vec![false; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();

    for s in 0..n {
        // Brandes' algorithm with Dijkstra.
        dist.fill(f64::INFINITY);
        sigma.fill(0.0);
        visited.fill(false);
        for p in preds.iter_mut() {
            p.clear();
        }
        order.clear();
        heap.clear();

        dist[s] = 0.0;
        sigma[s] = 1.0;
        heap.push(Reverse((0f64.to_bits(), s)));

        while let Some(Reverse((_, u))) = heap.pop() {
            if visited[u] {
                continue;
            }
            visited[u] = true;
            order.push(u);
            for (v, cost) in adj.neighbors(u) {
                if visited[v] {
                    continue;
                }
                let alt = dist[u] + cost;
                if !alt.is_finite() {
                    // Zero-weight edge (cost +∞): unusable, like igraph
                    // treating the endpoint as unreachable via it.
                    continue;
                }
                let dv = dist[v];
                if !dv.is_finite() || alt < dv - tie_eps(dv) {
                    dist[v] = alt;
                    sigma[v] = sigma[u];
                    preds[v].clear();
                    preds[v].push(u);
                    heap.push(Reverse((alt.to_bits(), v)));
                } else if (alt - dv).abs() <= tie_eps(dv) {
                    sigma[v] += sigma[u];
                    preds[v].push(u);
                }
            }
        }

        delta.fill(0.0);
        for &w in order.iter().rev() {
            for &v in &preds[w] {
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w]);
            }
            if w != s {
                betweenness[w] += delta[w];
            }
        }
    }

    // Each unordered pair was counted from both endpoints.
    for b in betweenness.iter_mut() {
        *b /= 2.0;
    }
    betweenness
}

/// Weighted closeness centrality (mirrors `graph.closeness(weights="cost")`
/// with igraph's default normalization: reachable count / distance sum).
/// `NaN` for isolated nodes.
pub fn closeness_centrality(g: &Graph) -> Vec<f64> {
    let n = g.vcount();
    let adj = CostAdj::build(g, g.cost_tuning());
    let mut dist = vec![f64::INFINITY; n];
    let mut visited = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    let mut result = Vec::with_capacity(n);
    for s in 0..n {
        dijkstra_into(&adj, s, &mut dist, &mut visited, &mut heap);
        let mut total = 0.0;
        let mut reachable = 0usize;
        for (i, &d) in dist.iter().enumerate() {
            if i != s && d.is_finite() {
                total += d;
                reachable += 1;
            }
        }
        result.push(if reachable > 0 && total > 0.0 {
            reachable as f64 / total
        } else {
            f64::NAN
        });
    }
    result
}

/// Weighted harmonic centrality (mirrors
/// `graph.harmonic_centrality(weights="cost")`, normalized by n - 1).
/// `NaN` for a single-vertex graph (igraph's 0/0).
pub fn harmonic_centrality(g: &Graph) -> Vec<f64> {
    let n = g.vcount();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        // igraph divides the (empty) sum of inverse distances by n − 1 = 0,
        // yielding NaN for the single vertex.
        return vec![f64::NAN];
    }
    let adj = CostAdj::build(g, g.cost_tuning());
    let mut dist = vec![f64::INFINITY; n];
    let mut visited = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    let mut result = Vec::with_capacity(n);
    for s in 0..n {
        dijkstra_into(&adj, s, &mut dist, &mut visited, &mut heap);
        let sum: f64 = dist
            .iter()
            .enumerate()
            .filter(|&(i, &d)| i != s && d.is_finite() && d > 0.0)
            .map(|(_, &d)| 1.0 / d)
            .sum();
        result.push(sum / (n as f64 - 1.0));
    }
    result
}

/// Weighted eigenvector centrality (mirrors
/// `graph.eigenvector_centrality(weights="weight")`, scaled so the maximum
/// is 1). Zeros for an edgeless graph, matching igraph.
///
/// Uses *shifted* power iteration (on `A + cI`): plain power iteration
/// enters an exact 2-cycle on bipartite graphs, whose spectra satisfy
/// λ_min = −λ_max, and silently returns garbage. The shift breaks the
/// symmetry without changing the dominant eigenvector.
pub fn eigenvector_centrality(g: &Graph) -> Vec<f64> {
    let n = g.vcount();
    if n == 0 {
        return Vec::new();
    }
    let shift = (0..n).map(|v| g.strength(v)).fold(0.0f64, f64::max);
    if shift <= 0.0 {
        // No edges: igraph returns all zeros.
        return vec![0.0; n];
    }
    let mut x = vec![1.0f64; n];
    let mut next = vec![0.0f64; n];
    // Convergence is judged by the L1 distance between successive
    // L2-normalized iterates. Components sit near n^(-1/2), so per-component
    // rounding jitter after normalization is ~2.2e-16·n^(-1/2) and the L1
    // diff floors at ~2.2e-16·√n; the tolerance must scale with √n or it
    // becomes unreachable for n ≳ 2000 and every call burns `max_iter`.
    let tolerance = 1.0e-14 * (n as f64).sqrt();
    let max_iter = 10_000;
    for _ in 0..max_iter {
        for (v, nv) in next.iter_mut().enumerate() {
            *nv = shift * x[v];
            for (u, w) in g.neighbors_weighted(v) {
                *nv += w * x[u];
            }
        }
        let norm = next.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            break;
        }
        for v in next.iter_mut() {
            *v /= norm;
        }
        let diff: f64 = next.iter().zip(&x).map(|(a, b)| (a - b).abs()).sum();
        std::mem::swap(&mut x, &mut next);
        if diff < tolerance {
            break;
        }
    }
    // Scale so max = 1 (igraph's scale=True default).
    let max = x.iter().copied().fold(f64::MIN, f64::max);
    if max > 0.0 {
        for v in x.iter_mut() {
            *v /= max;
        }
    }
    x
}

/// Weighted PageRank (mirrors `graph.pagerank(weights="weight")`, damping
/// 0.85).
pub fn pagerank(g: &Graph) -> Vec<f64> {
    let n = g.vcount();
    if n == 0 {
        return Vec::new();
    }
    let damping = 0.85;
    let tolerance = 1.0e-15;
    let max_iter = 10_000;
    let mut pr = vec![1.0 / n as f64; n];
    let strengths: Vec<f64> = (0..n).map(|v| g.strength(v)).collect();
    for _ in 0..max_iter {
        let mut next = vec![(1.0 - damping) / n as f64; n];
        for v in 0..n {
            if strengths[v] > 0.0 {
                let share = damping * pr[v] / strengths[v];
                for (u, w) in g.neighbors_weighted(v) {
                    next[u] += share * w;
                }
            } else {
                // Dangling node: distribute uniformly.
                let share = damping * pr[v] / n as f64;
                for nv in next.iter_mut() {
                    *nv += share;
                }
            }
        }
        let diff: f64 = next.iter().zip(&pr).map(|(a, b)| (a - b).abs()).sum();
        pr = next;
        if diff < tolerance {
            break;
        }
    }
    pr
}

/// Weighted local clustering coefficient (mirrors
/// `graph.transitivity_local_undirected(weights="weight")`; Barrat et al.
/// 2004). NaN for nodes with degree < 2.
pub fn transitivity_local_weighted(g: &Graph) -> Vec<f64> {
    let n = g.vcount();
    let mut result = vec![f64::NAN; n];
    for (i, r) in result.iter_mut().enumerate() {
        let k = g.degree(i);
        if k < 2 {
            continue;
        }
        let s = g.strength(i);
        let neighbors: Vec<(usize, f64)> = g.neighbors_weighted(i).collect();
        let mut sum = 0.0;
        for (a, &(j, wij)) in neighbors.iter().enumerate() {
            for &(h, wih) in &neighbors[a + 1..] {
                if g.edge_weight(j, h).is_some() {
                    sum += (wij + wih) / 2.0;
                }
            }
        }
        // Barrat: C_i = 1 / (s_i (k_i - 1)) * Σ_{(j,h)} (w_ij + w_ih) / 2 over
        // ordered pairs; the loop covers unordered pairs, so multiply by 2.
        *r = 2.0 * sum / (s * (k as f64 - 1.0));
    }
    result
}

/// Modularity of a partition (mirrors
/// `graph.modularity(membership, weights="weight")`).
///
/// # Panics
///
/// Panics if `membership.len() != g.vcount()`.
pub fn modularity(g: &Graph, membership: &[usize]) -> f64 {
    let n = g.vcount();
    assert_eq!(
        membership.len(),
        n,
        "membership length {} does not match vertex count {n}",
        membership.len()
    );
    if n == 0 {
        return f64::NAN;
    }
    let edges = g.edges();
    let m: f64 = edges.iter().map(|&(_, _, w)| w).sum();
    if m == 0.0 {
        return f64::NAN;
    }
    let n_comms = membership.iter().max().map(|&c| c + 1).unwrap_or(0);
    let mut intra = vec![0.0; n_comms];
    let mut comm_degree = vec![0.0; n_comms];
    for v in 0..n {
        comm_degree[membership[v]] += g.strength(v);
    }
    for &(a, b, w) in &edges {
        if membership[a] == membership[b] {
            intra[membership[a]] += w;
        }
    }
    (0..n_comms)
        .map(|c| intra[c] / m - (comm_degree[c] / (2.0 * m)).powi(2))
        .sum()
}

// ===========================================================================
// Leiden algorithm (Traag, Waltman & van Eck 2019)
// ===========================================================================

/// The quality function optimized by [`leiden_communities`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Objective {
    /// Newman–Girvan modularity, γ = 1 (mirrors
    /// `la.find_partition(graph, la.ModularityVertexPartition, ...)`).
    Modularity,
    /// Bipartite CPM with the global `resolution_parameter` as γ₀₁
    /// (mirrors `la.CPMVertexPartition.Bipartite` optimized as leidenalg's
    /// `[1, −1, −1]` multiplex, which reduces to the per-community penalty
    /// γ·n_docs·n_terms).
    BipartiteCpm,
}

/// Cap on aggregation levels within a single run (`optimise_once`).
const LEIDEN_MAX_ITER: usize = 100;

/// Cap on the outer restart loop (leidenalg's `n_iterations`); it converges
/// in a handful of passes, so this is only a runaway backstop.
const LEIDEN_OUTER_MAX_ITER: usize = 100;

/// Minimum quality improvement for a local move to count.
///
/// Gains are computed in *edge-weight units* for both objectives (the
/// modularity delta is leidenalg's multiplied through by the constant 2m,
/// which preserves ordering), so this absolute threshold stays meaningful
/// on large graphs — a flat epsilon on 1/m- and 1/m²-scaled terms would
/// swallow genuine moves once total weight reaches ~10⁵.
const EPSILON: f64 = 1e-10;

/// Randomness parameter θ of Traag et al. 2019 (the paper's value):
/// refinement merges are sampled with probability ∝ exp(ΔH/θ).
const THETA: f64 = 0.01;

/// Per-node (or per-aggregate-node) class sizes: `[docs, terms]`.
type ClassSize = [f64; 2];

fn class_of(t: NodeType) -> usize {
    match t {
        NodeType::Doc => 0,
        NodeType::Term => 1,
    }
}

struct LeidenState {
    adj: Vec<IndexMap<usize, f64>>,
    /// Internal edge weight of each aggregate node (edges that were
    /// contracted into it); counts twice toward its degree.
    self_loop: Vec<f64>,
    node_weight: Vec<ClassSize>,
    degree: Vec<f64>,
    total_weight: f64,
    /// Community of each (aggregate) node.
    comm: Vec<usize>,
    comm_degree: Vec<f64>,
    comm_size: Vec<ClassSize>,
    objective: Objective,
    resolution: f64,
}

fn add_size(a: &mut ClassSize, b: ClassSize) {
    a[0] += b[0];
    a[1] += b[1];
}

fn sub_size(a: &mut ClassSize, b: ClassSize) {
    a[0] -= b[0];
    a[1] -= b[1];
}

impl LeidenState {
    /// Build a fresh state on the flat graph with every node in its own
    /// community.
    fn new(g: &Graph, objective: Objective, resolution: f64) -> Self {
        let n = g.vcount();
        let mut adj = vec![IndexMap::new(); n];
        for (a, b, w) in g.edges() {
            *adj[a].entry(b).or_insert(0.0) += w;
            *adj[b].entry(a).or_insert(0.0) += w;
        }
        let node_weight: Vec<ClassSize> = g
            .node_types
            .iter()
            .map(|&t| {
                let mut s = [0.0, 0.0];
                s[class_of(t)] = 1.0;
                s
            })
            .collect();
        let degree: Vec<f64> = adj.iter().map(|nbrs| nbrs.values().sum()).collect();
        let total_weight: f64 = degree.iter().sum::<f64>() / 2.0;
        Self {
            adj,
            self_loop: vec![0.0; n],
            degree: degree.clone(),
            total_weight,
            comm: (0..n).collect(),
            comm_degree: degree,
            comm_size: node_weight.clone(),
            node_weight,
            objective,
            resolution,
        }
    }

    /// Replace the (singleton) partition with `membership`, recomputing the
    /// per-community degree and class-size bookkeeping. Used to restart a
    /// run from the partition found by the previous outer iteration
    /// (leidenalg's `n_iterations` behavior).
    fn set_partition(&mut self, membership: &[usize]) {
        let n = self.n();
        debug_assert_eq!(membership.len(), n);
        let mut relabel: HashMap<usize, usize> = HashMap::new();
        let mut comm = Vec::with_capacity(n);
        for &m in membership {
            let next = relabel.len();
            comm.push(*relabel.entry(m).or_insert(next));
        }
        let k = relabel.len();
        let mut comm_degree = vec![0.0; k];
        let mut comm_size = vec![[0.0, 0.0]; k];
        for v in 0..n {
            comm_degree[comm[v]] += self.degree[v];
            add_size(&mut comm_size[comm[v]], self.node_weight[v]);
        }
        self.comm = comm;
        self.comm_degree = comm_degree;
        self.comm_size = comm_size;
    }

    fn n(&self) -> usize {
        self.adj.len()
    }

    /// Gain of adding node `v` (removed from its community) to a community
    /// with edge weight `k_vc`, total degree `c_degree`, and class sizes
    /// `c_size`, in edge-weight units (see [`EPSILON`]). Terms constant
    /// across candidate communities are dropped, so only comparisons are
    /// meaningful; a new empty community always has gain exactly 0.
    fn gain(&self, v: usize, k_vc: f64, c_degree: f64, c_size: ClassSize) -> f64 {
        match self.objective {
            Objective::Modularity => {
                if self.total_weight == 0.0 {
                    0.0
                } else {
                    k_vc - self.resolution * c_degree * self.degree[v] / (2.0 * self.total_weight)
                }
            }
            // Δ(γ · n⁰_c · n¹_c) for adding a block with class sizes
            // (w⁰, w¹) to a community with (s⁰, s¹) is γ(s⁰w¹ + s¹w⁰).
            Objective::BipartiteCpm => {
                let w = self.node_weight[v];
                k_vc - self.resolution * (c_size[0] * w[1] + c_size[1] * w[0])
            }
        }
    }

    /// Well-connectedness bound of Traag et al. 2019 (Alg A.2): a block
    /// with degree `deg` and class sizes `size` inside coarse community `c`
    /// counts as well-connected iff its edge weight to the rest of the
    /// community is at least this. For CPM the paper's bound is
    /// γ‖v‖(‖S‖−‖v‖); with the bipartite penalty γ·n⁰·n¹ the class-aware
    /// analog is γ(w⁰(S¹−w¹) + w¹(S⁰−w⁰)). For modularity we use the degree
    /// analog γ·deg·(deg_S−deg)/(2m).
    fn wc_bound(&self, deg: f64, size: ClassSize, c: usize) -> f64 {
        match self.objective {
            Objective::Modularity => {
                if self.total_weight == 0.0 {
                    0.0
                } else {
                    self.resolution * deg * (self.comm_degree[c] - deg) / (2.0 * self.total_weight)
                }
            }
            Objective::BipartiteCpm => {
                let s = self.comm_size[c];
                self.resolution * (size[0] * (s[1] - size[1]) + size[1] * (s[0] - size[0]))
            }
        }
    }

    /// The fast local-move phase (Traag et al. 2019, Alg A.1,
    /// `MoveNodesFast`): all nodes start in a shuffled queue; when a node
    /// moves, its neighbors outside its new community re-enter the queue;
    /// the loop runs to exhaustion, so the phase ends in a partition that
    /// is locally optimal under single-node moves (a single sweep does
    /// not guarantee that). Returns whether any node moved.
    fn local_move(&mut self, rng: &mut ChaCha12Rng) -> bool {
        let n = self.n();
        if n == 0 {
            return false;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.shuffle(rng);
        let mut queue: VecDeque<usize> = order.into();
        let mut in_queue = vec![true; n];
        let mut improved = false;
        let mut edge_to_comm: IndexMap<usize, f64> = IndexMap::new();
        while let Some(v) = queue.pop_front() {
            in_queue[v] = false;
            let cv = self.comm[v];
            edge_to_comm.clear();
            for (&u, &w) in &self.adj[v] {
                *edge_to_comm.entry(self.comm[u]).or_insert(0.0) += w;
            }
            self.comm_degree[cv] -= self.degree[v];
            sub_size(&mut self.comm_size[cv], self.node_weight[v]);
            let stay = edge_to_comm.get(&cv).copied().unwrap_or(0.0);
            let mut best_c = cv;
            let mut best_gain = self.gain(v, stay, self.comm_degree[cv], self.comm_size[cv]);
            for (&cu, &k_vc) in &edge_to_comm {
                if cu == cv {
                    continue;
                }
                let g = self.gain(v, k_vc, self.comm_degree[cu], self.comm_size[cu]);
                if g > best_gain + EPSILON {
                    best_gain = g;
                    best_c = cu;
                }
            }
            // leidenalg also considers moving v to a new, empty community
            // (gain 0); this frees weakly-attached nodes from communities
            // that only hurt them.
            if best_gain < -EPSILON {
                best_c = self.comm_degree.len();
                self.comm_degree.push(0.0);
                self.comm_size.push([0.0, 0.0]);
            }
            self.comm[v] = best_c;
            self.comm_degree[best_c] += self.degree[v];
            add_size(&mut self.comm_size[best_c], self.node_weight[v]);
            if best_c != cv {
                improved = true;
                // Fast local move: a changed community can make moving v's
                // neighbors profitable, so they must be revisited.
                for &u in self.adj[v].keys() {
                    if self.comm[u] != best_c && !in_queue[u] {
                        in_queue[u] = true;
                        queue.push_back(u);
                    }
                }
            }
        }
        improved
    }

    /// The refinement phase (Traag et al. 2019, Alg A.2,
    /// `MergeNodesSubset`, applied within every community of the local-move
    /// partition): only *singleton* nodes that are *well-connected* within
    /// their coarse community may merge, only into refined communities that
    /// are themselves well-connected, and the target is chosen *randomly*
    /// among the candidates with ΔH ≥ 0 with probability ∝ exp(ΔH/θ).
    /// Zero-gain merges are deliberately possible — that randomness is what
    /// lets later levels escape the coarse partition's local optimum.
    /// Refined communities are internally connected by construction
    /// (merges only follow edges inside the community).
    ///
    /// Known deviation from leidenalg: its `merge_nodes_constrained` is a
    /// greedy argmax without the well-connectedness gates; this follows the
    /// published algorithm instead.
    fn refine(&mut self, rng: &mut ChaCha12Rng) -> Vec<usize> {
        let n = self.n();
        let mut refined: Vec<usize> = (0..n).collect();
        let mut r_degree = self.degree.clone();
        let mut r_size = self.node_weight.clone();
        let mut r_count: Vec<usize> = vec![1; n];
        // E(v, S−v): edge weight from v into the rest of its coarse
        // community S. S is fixed for the whole phase, so this is too.
        let k_subset: Vec<f64> = (0..n)
            .map(|v| {
                let cv = self.comm[v];
                self.adj[v]
                    .iter()
                    .filter(|&(&u, _)| self.comm[u] == cv)
                    .map(|(_, &w)| w)
                    .sum()
            })
            .collect();
        // E(R, S−R) per refined community, maintained under merges:
        // absorbing v into R changes it by E(v, S−v) − 2·E(v, R).
        let mut r_ext = k_subset.clone();
        let mut order: Vec<usize> = (0..n).collect();
        order.shuffle(rng);
        let mut edge_to_r: IndexMap<usize, f64> = IndexMap::new();
        let mut candidates: Vec<(usize, f64)> = Vec::new();
        let mut weights: Vec<f64> = Vec::new();
        for &v in &order {
            // Only nodes still alone in their refined community may merge.
            if r_count[refined[v]] > 1 {
                continue;
            }
            let c_base = self.comm[v];
            // Gate (a): v itself must be well-connected within S.
            if k_subset[v] + EPSILON < self.wc_bound(self.degree[v], self.node_weight[v], c_base) {
                continue;
            }
            edge_to_r.clear();
            for (&u, &w) in &self.adj[v] {
                if self.comm[u] == c_base {
                    *edge_to_r.entry(refined[u]).or_insert(0.0) += w;
                }
            }
            let rv = refined[v];
            r_degree[rv] -= self.degree[v];
            sub_size(&mut r_size[rv], self.node_weight[v]);
            r_count[rv] -= 1;
            // Candidate targets: v's own (now empty) community at ΔH = 0,
            // plus every well-connected refined community with ΔH ≥ 0.
            candidates.clear();
            candidates.push((rv, 0.0));
            for (&ru, &k_vr) in &edge_to_r {
                if ru == rv || r_count[ru] == 0 {
                    continue;
                }
                // Gate (b): the target must be well-connected within S.
                if r_ext[ru] + EPSILON < self.wc_bound(r_degree[ru], r_size[ru], c_base) {
                    continue;
                }
                let g = self.gain(v, k_vr, r_degree[ru], r_size[ru]);
                if g >= -EPSILON {
                    candidates.push((ru, g.max(0.0)));
                }
            }
            let best_r = if candidates.len() == 1 {
                rv
            } else {
                // Sample ∝ exp(ΔH/θ), softmax-stabilized by the max gain so
                // large weight-unit gains cannot overflow `exp`.
                let g_max = candidates
                    .iter()
                    .map(|&(_, g)| g)
                    .fold(f64::NEG_INFINITY, f64::max);
                weights.clear();
                weights.extend(candidates.iter().map(|&(_, g)| ((g - g_max) / THETA).exp()));
                let total: f64 = weights.iter().sum();
                let mut draw = rng.gen_range(0.0..total);
                let mut chosen = candidates[candidates.len() - 1].0;
                for (&(r, _), &w) in candidates.iter().zip(&weights) {
                    if draw < w {
                        chosen = r;
                        break;
                    }
                    draw -= w;
                }
                chosen
            };
            refined[v] = best_r;
            r_degree[best_r] += self.degree[v];
            add_size(&mut r_size[best_r], self.node_weight[v]);
            r_count[best_r] += 1;
            if best_r != rv {
                let k_vr = edge_to_r.get(&best_r).copied().unwrap_or(0.0);
                r_ext[best_r] += k_subset[v] - 2.0 * k_vr;
                r_ext[rv] = 0.0; // dead label; r_count == 0 keeps it excluded
            }
        }
        refined
    }

    /// Aggregate the graph by refined communities. The partition on the
    /// aggregate graph is initialized from the *coarse* (local-move)
    /// partition, as in canonical Leiden — the refined partition defines
    /// the nodes, the coarse partition defines their starting communities.
    /// Returns the old-node → new-node relabeling.
    fn aggregate(&mut self, refined: &[usize]) -> Vec<usize> {
        let n = self.n();
        let mut relabel: Vec<usize> = vec![0; n];
        let mut label_map: HashMap<usize, usize> = HashMap::new();
        // Coarse community of each aggregate node (refinement stays within
        // coarse communities, so any member determines it).
        let mut coarse_of: Vec<usize> = Vec::new();
        for v in 0..n {
            let next = label_map.len();
            match label_map.entry(refined[v]) {
                std::collections::hash_map::Entry::Occupied(e) => relabel[v] = *e.get(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(next);
                    relabel[v] = next;
                    coarse_of.push(self.comm[v]);
                }
            }
        }
        let k = label_map.len();
        let mut new_adj: Vec<IndexMap<usize, f64>> = vec![IndexMap::new(); k];
        let mut new_self_loop: Vec<f64> = vec![0.0; k];
        let mut new_node_weight: Vec<ClassSize> = vec![[0.0, 0.0]; k];
        for v in 0..n {
            add_size(&mut new_node_weight[relabel[v]], self.node_weight[v]);
            new_self_loop[relabel[v]] += self.self_loop[v];
        }
        for v in 0..n {
            let cv = relabel[v];
            for (&u, &w) in &self.adj[v] {
                if u <= v {
                    continue;
                }
                let cu = relabel[u];
                if cv == cu {
                    new_self_loop[cv] += w;
                } else {
                    *new_adj[cv].entry(cu).or_insert(0.0) += w;
                    *new_adj[cu].entry(cv).or_insert(0.0) += w;
                }
            }
        }
        let new_degree: Vec<f64> = new_adj
            .iter()
            .zip(&new_self_loop)
            .map(|(nbrs, &sl)| nbrs.values().sum::<f64>() + 2.0 * sl)
            .collect();
        // Total weight (2m) is invariant under aggregation for modularity
        // purposes: intra-community edges become internal and keep
        // contributing to community degrees in leidenalg's accounting, so
        // recompute community degrees from the *original* degrees.
        let mut old_comm_degree: HashMap<usize, f64> = HashMap::new();
        let mut old_comm_size: HashMap<usize, ClassSize> = HashMap::new();
        for v in 0..n {
            *old_comm_degree.entry(self.comm[v]).or_insert(0.0) += self.degree[v];
            add_size(
                old_comm_size.entry(self.comm[v]).or_insert([0.0, 0.0]),
                self.node_weight[v],
            );
        }
        // Relabel coarse communities contiguously.
        let mut coarse_map: HashMap<usize, usize> = HashMap::new();
        let mut comm: Vec<usize> = Vec::with_capacity(k);
        let mut comm_degree: Vec<f64> = Vec::new();
        let mut comm_size: Vec<ClassSize> = Vec::new();
        for &old_c in &coarse_of {
            let next = coarse_map.len();
            let idx = *coarse_map.entry(old_c).or_insert_with(|| {
                comm_degree.push(old_comm_degree[&old_c]);
                comm_size.push(old_comm_size[&old_c]);
                next
            });
            comm.push(idx);
        }
        self.adj = new_adj;
        self.self_loop = new_self_loop;
        self.node_weight = new_node_weight;
        self.degree = new_degree;
        self.comm = comm;
        self.comm_degree = comm_degree;
        self.comm_size = comm_size;
        relabel
    }
}

/// Leiden community detection with the given [`Objective`], reading the
/// seed (and, for [`Objective::BipartiteCpm`], the resolution) from the
/// global parameters. See [`leiden_communities_with_seed`] for the
/// params-independent variant and the algorithm's fidelity notes.
pub fn leiden_communities(g: &Graph, objective: Objective) -> Vec<usize> {
    let p = params();
    let resolution = match objective {
        // leidenalg's ModularityVertexPartition has no resolution knob.
        Objective::Modularity => 1.0,
        Objective::BipartiteCpm => p.resolution_parameter,
    };
    leiden_communities_with_seed(g, objective, resolution, p.seed)
}

/// Leiden community detection with an explicit resolution and RNG seed,
/// independent of the global parameter store (safe to call concurrently
/// with [`crate::config::set_params`]).
///
/// `resolution` is the γ of the chosen [`Objective`]: pass `1.0` for
/// [`Objective::Modularity`] to mirror leidenalg's
/// `ModularityVertexPartition` (which has no resolution parameter); for
/// [`Objective::BipartiteCpm`] it is the γ₀₁ of the per-community penalty
/// γ·n_docs·n_terms.
///
/// Community labels are contiguous in order of first node appearance, and
/// every community is internally connected: the algorithm maintains this in
/// all but degenerate terminations, and a final split-into-components pass
/// makes it unconditional.
///
/// Fidelity notes (deviations from Python textnets' leidenalg backend):
///
/// * The RNG stream differs from leidenalg's C++ RNG, so seeded runs match
///   leidenalg in structure and quality, never label-for-label.
/// * Refinement follows the published algorithm (well-connectedness gates
///   and randomized merges with θ = 0.01); leidenalg's refinement is a
///   greedy variant without the gates.
/// * Like leidenalg's `find_partition` with `n_iterations=-1` (what Python
///   textnets requests), the whole procedure is repeated from the flat
///   graph — restarting from the partition found so far — until a pass
///   yields no further quality improvement.
pub fn leiden_communities_with_seed(
    g: &Graph,
    objective: Objective,
    resolution: f64,
    seed: u64,
) -> Vec<usize> {
    let n = g.vcount();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    if g.ecount() == 0 {
        return (0..n).collect();
    }
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    // Outer loop = leidenalg's `n_iterations=-1`: each `optimise_once` runs
    // the full local-move → refine → aggregate hierarchy starting from the
    // current partition; individual nodes glued together by a previous run's
    // aggregation can be reassigned when the flat graph is revisited. Every
    // move improves the quality, so the objective is monotone and the loop
    // stops when a pass produces no improvement.
    let mut membership: Vec<usize> = (0..n).collect();
    let mut quality = partition_quality(g, &membership, objective, resolution);
    for _ in 0..LEIDEN_OUTER_MAX_ITER {
        let candidate = optimise_once(g, objective, resolution, &membership, &mut rng);
        let candidate_quality = partition_quality(g, &candidate, objective, resolution);
        let improved = candidate_quality > quality + EPSILON;
        membership = candidate;
        if !improved {
            break;
        }
        quality = candidate_quality;
    }
    split_disconnected_communities(g, &mut membership);
    relabel_contiguous(&mut membership);
    membership
}

/// One full Leiden run on the flat graph `g`, starting from the partition
/// `initial`: local-move → refine → aggregate, repeated up the hierarchy
/// until a level shows no improvement. Returns the flat-graph membership.
fn optimise_once(
    g: &Graph,
    objective: Objective,
    resolution: f64,
    initial: &[usize],
    rng: &mut ChaCha12Rng,
) -> Vec<usize> {
    let n = g.vcount();
    let mut state = LeidenState::new(g, objective, resolution);
    state.set_partition(initial);
    let mut node_map: Vec<usize> = (0..n).collect();
    for _ in 0..LEIDEN_MAX_ITER {
        let improved = state.local_move(rng);
        if !improved {
            break;
        }
        let refined = state.refine(rng);
        let relabel = state.aggregate(&refined);
        for v in node_map.iter_mut() {
            *v = relabel[*v];
        }
    }
    node_map.iter().map(|&v| state.comm[v]).collect()
}

/// The quality of `membership` in the objective's own edge-weight units
/// (the quantity whose per-move delta [`LeidenState::gain`] returns), so the
/// same [`EPSILON`] governs both single moves and outer-loop convergence.
///
/// * Modularity: `H = Σ_c intra_c − γ·Σ_c K_c² / (4m)` (this is `m·Q`).
/// * Bipartite CPM: `H = Σ_c intra_c − γ·Σ_c n⁰_c·n¹_c`.
fn partition_quality(g: &Graph, membership: &[usize], objective: Objective, resolution: f64) -> f64 {
    let n = g.vcount();
    let n_comms = membership.iter().max().map(|&c| c + 1).unwrap_or(0);
    let edges = g.edges();
    let mut intra = vec![0.0; n_comms];
    for &(a, b, w) in &edges {
        if membership[a] == membership[b] {
            intra[membership[a]] += w;
        }
    }
    let intra_total: f64 = intra.iter().sum();
    match objective {
        Objective::Modularity => {
            let m: f64 = edges.iter().map(|&(_, _, w)| w).sum();
            if m == 0.0 {
                return 0.0;
            }
            let mut comm_degree = vec![0.0; n_comms];
            for v in 0..n {
                comm_degree[membership[v]] += g.strength(v);
            }
            let deg_sq: f64 = comm_degree.iter().map(|k| k * k).sum();
            intra_total - resolution * deg_sq / (4.0 * m)
        }
        Objective::BipartiteCpm => {
            let mut size = vec![[0.0f64, 0.0]; n_comms];
            for v in 0..n {
                size[membership[v]][class_of(g.node_types[v])] += 1.0;
            }
            let penalty: f64 = size.iter().map(|s| s[0] * s[1]).sum();
            intra_total - resolution * penalty
        }
    }
}

/// Split any community that is not internally connected on `g` into one
/// community per connected component.
///
/// The main loop terminates when a local-move pass makes no change, which
/// returns the coarse partition from the *previous* level — and a local
/// move can disconnect a community by pulling out a cut vertex. This cheap
/// BFS pass turns the documented connectivity invariant from
/// "overwhelmingly likely" into a guarantee.
fn split_disconnected_communities(g: &Graph, membership: &mut [usize]) {
    let n = g.vcount();
    let orig: Vec<usize> = membership.to_vec();
    let n_comms = orig.iter().max().map(|&c| c + 1).unwrap_or(0);
    let mut label_seen = vec![false; n_comms];
    let mut next_label = n_comms;
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    for s in 0..n {
        if visited[s] {
            continue;
        }
        let c = orig[s];
        // First component found for label c keeps it; later ones get fresh
        // labels (relabel_contiguous compacts them afterwards).
        let label = if label_seen[c] {
            next_label += 1;
            next_label - 1
        } else {
            label_seen[c] = true;
            c
        };
        visited[s] = true;
        membership[s] = label;
        stack.push(s);
        while let Some(v) = stack.pop() {
            for u in g.neighbors(v) {
                if !visited[u] && orig[u] == c {
                    visited[u] = true;
                    membership[u] = label;
                    stack.push(u);
                }
            }
        }
    }
}

fn relabel_contiguous(membership: &mut [usize]) {
    let mut label_map: HashMap<usize, usize> = HashMap::new();
    for m in membership.iter_mut() {
        let next = label_map.len();
        *m = *label_map.entry(*m).or_insert(next);
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::NodeType;

    fn triangle_graph() -> Graph {
        let mut g = Graph::new();
        g.add_node("a", NodeType::Term);
        g.add_node("b", NodeType::Term);
        g.add_node("c", NodeType::Term);
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(0, 2, 1.0);
        g
    }

    #[test]
    fn test_modularity_single_community() {
        let g = triangle_graph();
        let q = modularity(&g, &[0, 0, 0]);
        assert!(q.abs() < 1e-10, "modularity = {q}");
    }

    #[test]
    #[should_panic(expected = "membership length")]
    fn test_modularity_length_mismatch_panics() {
        let g = triangle_graph();
        let _ = modularity(&g, &[0, 0]);
    }

    #[test]
    fn test_eigenvector_triangle() {
        let g = triangle_graph();
        let ev = eigenvector_centrality(&g);
        for v in &ev {
            assert!((v - 1.0).abs() < 1e-6, "ev = {ev:?}");
        }
    }

    #[test]
    fn test_eigenvector_bipartite_path() {
        // Plain power iteration 2-cycles on bipartite graphs; the shifted
        // iteration must converge to igraph's values.
        let mut g = Graph::new();
        for i in 0..3 {
            g.add_node(format!("n{i}"), NodeType::Term);
        }
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        let ev = eigenvector_centrality(&g);
        let expected = [1.0 / 2.0f64.sqrt(), 1.0, 1.0 / 2.0f64.sqrt()];
        for (got, want) in ev.iter().zip(expected) {
            assert!((got - want).abs() < 1e-9, "ev = {ev:?}");
        }
    }

    #[test]
    fn test_eigenvector_edgeless() {
        let mut g = Graph::new();
        g.add_node("a", NodeType::Term);
        g.add_node("b", NodeType::Term);
        assert_eq!(eigenvector_centrality(&g), vec![0.0, 0.0]);
    }

    #[test]
    fn test_pagerank_sum() {
        let g = triangle_graph();
        let pr = pagerank(&g);
        let sum: f64 = pr.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum = {sum}");
    }

    #[test]
    fn test_transitivity_triangle() {
        let g = triangle_graph();
        let cc = transitivity_local_weighted(&g);
        for v in &cc {
            assert!((v - 1.0).abs() < 1e-12, "cc = {cc:?}");
        }
    }

    #[test]
    fn test_harmonic_single_vertex_is_nan() {
        // igraph normalizes by n − 1; for a single vertex that is 0/0.
        let mut g = Graph::new();
        g.add_node("solo", NodeType::Term);
        let h = harmonic_centrality(&g);
        assert_eq!(h.len(), 1);
        assert!(h[0].is_nan(), "harmonic = {h:?}");
        assert!(harmonic_centrality(&Graph::new()).is_empty());
    }

    #[test]
    fn test_betweenness_path() {
        let mut g = Graph::new();
        for i in 0..4 {
            g.add_node(format!("n{i}"), NodeType::Term);
        }
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(2, 3, 1.0);
        let bc = betweenness_centrality(&g);
        // Path graph: interior nodes carry (2 and 2) shortest paths.
        assert_eq!(bc, vec![0.0, 2.0, 2.0, 0.0]);
    }

    #[test]
    fn test_betweenness_splits_equal_paths() {
        // 4-cycle: the two shortest paths between opposite corners are
        // tied, so each midpoint carries half a pair. Unit weights keep the
        // costs tuning-independent.
        let mut g = Graph::new();
        for i in 0..4 {
            g.add_node(format!("n{i}"), NodeType::Term);
        }
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 3, 1.0);
        g.add_edge(3, 2, 1.0);
        g.add_edge(2, 0, 1.0);
        let bc = betweenness_centrality(&g);
        for v in &bc {
            assert!((v - 0.5).abs() < 1e-12, "bc = {bc:?}");
        }
    }

    fn two_cliques_graph() -> Graph {
        let mut g = Graph::new();
        for i in 0..6 {
            g.add_node(format!("n{i}"), NodeType::Term);
        }
        g.add_edge(0, 1, 1.0);
        g.add_edge(0, 2, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(3, 4, 1.0);
        g.add_edge(3, 5, 1.0);
        g.add_edge(4, 5, 1.0);
        g.add_edge(2, 3, 1.0);
        g
    }

    fn communities_are_connected(g: &Graph, membership: &[usize]) -> bool {
        let n_comms = membership.iter().max().map(|&m| m + 1).unwrap_or(1);
        for c in 0..n_comms {
            let members: Vec<usize> = membership
                .iter()
                .enumerate()
                .filter(|&(_, &m)| m == c)
                .map(|(v, _)| v)
                .collect();
            if members.len() <= 1 {
                continue;
            }
            let mut visited = vec![false; g.vcount()];
            let mut stack = vec![members[0]];
            visited[members[0]] = true;
            while let Some(v) = stack.pop() {
                for u in g.neighbors(v) {
                    if !visited[u] && membership[u] == c {
                        visited[u] = true;
                        stack.push(u);
                    }
                }
            }
            if members.iter().any(|&v| !visited[v]) {
                return false;
            }
        }
        true
    }

    fn labels_are_contiguous(membership: &[usize]) -> bool {
        let n_comms = membership.iter().max().map(|&m| m + 1).unwrap_or(0);
        (0..n_comms).all(|c| membership.contains(&c))
    }

    #[test]
    fn test_leiden_finds_two_cliques() {
        let g = two_cliques_graph();
        // The two-triangle split is the unambiguous modularity optimum;
        // any seed must find it.
        for seed in 0..20u64 {
            let membership =
                leiden_communities_with_seed(&g, Objective::Modularity, 1.0, seed);
            let n_comms = membership.iter().max().unwrap() + 1;
            assert_eq!(n_comms, 2, "seed {seed}: membership: {membership:?}");
            assert_eq!(membership[0], membership[1], "seed {seed}");
            assert_eq!(membership[0], membership[2], "seed {seed}");
            assert_eq!(membership[3], membership[4], "seed {seed}");
            assert_eq!(membership[3], membership[5], "seed {seed}");
            assert_ne!(membership[0], membership[3], "seed {seed}");
        }
    }

    #[test]
    fn test_leiden_connectedness_many_seeds() {
        let g = two_cliques_graph();
        for seed in 0..50u64 {
            let membership =
                leiden_communities_with_seed(&g, Objective::Modularity, 1.0, seed);
            assert!(
                communities_are_connected(&g, &membership),
                "seed {seed}: disconnected community: {membership:?}"
            );
            assert!(
                labels_are_contiguous(&membership),
                "seed {seed}: gap in labels: {membership:?}"
            );
        }
    }

    #[test]
    fn test_leiden_single_node_and_empty() {
        let mut g = Graph::new();
        g.add_node("solo", NodeType::Term);
        assert_eq!(
            leiden_communities_with_seed(&g, Objective::Modularity, 1.0, 0),
            vec![0]
        );
        let g = Graph::new();
        assert!(leiden_communities_with_seed(&g, Objective::Modularity, 1.0, 0).is_empty());
    }

    #[test]
    fn test_leiden_params_wrapper() {
        // The params-reading wrapper races other tests mutating the global
        // store, so assert only seed- and resolution-independent facts.
        let g = two_cliques_graph();
        let membership = leiden_communities(&g, Objective::Modularity);
        assert_eq!(membership.len(), g.vcount());
        assert!(labels_are_contiguous(&membership), "{membership:?}");
        assert!(communities_are_connected(&g, &membership), "{membership:?}");
    }

    #[test]
    fn test_leiden_restart_is_deterministic_and_never_worsens() {
        // leidenalg's `n_iterations=-1` restart loop: repeating the run from
        // the flat graph must (a) be deterministic for a fixed seed and (b)
        // never return a partition worse than a single hierarchical pass —
        // the whole point is that later passes can only improve quality.
        let g = two_cliques_graph();
        let singletons: Vec<usize> = (0..g.vcount()).collect();
        for seed in 0..20u64 {
            let full = leiden_communities_with_seed(&g, Objective::Modularity, 1.0, seed);
            // Determinism.
            assert_eq!(
                full,
                leiden_communities_with_seed(&g, Objective::Modularity, 1.0, seed),
                "seed {seed}: non-deterministic"
            );
            // The full run's first pass consumes the same RNG draws as this
            // standalone single pass, then only improves from there.
            let mut rng = ChaCha12Rng::seed_from_u64(seed);
            let single = optimise_once(&g, Objective::Modularity, 1.0, &singletons, &mut rng);
            let full_q = partition_quality(&g, &full, Objective::Modularity, 1.0);
            let single_q = partition_quality(&g, &single, Objective::Modularity, 1.0);
            assert!(
                full_q >= single_q - EPSILON,
                "seed {seed}: restart worsened quality ({full_q} < {single_q})"
            );
        }
    }

    #[test]
    fn test_bipartite_cpm_star_communities() {
        // Two doc-term stars joined by one weak edge. Under the bipartite
        // CPM penalty γ·n⁰·n¹ (γ = 0.1) each star holds together; under a
        // plain all-pairs CPM penalty the communities would shatter.
        let mut g = Graph::new();
        let t0 = g.add_node("t0", NodeType::Term);
        let t1 = g.add_node("t1", NodeType::Term);
        for i in 0..4 {
            let d = g.add_node(format!("d{i}"), NodeType::Doc);
            g.add_edge(t0, d, 1.0);
        }
        for i in 4..8 {
            let d = g.add_node(format!("d{i}"), NodeType::Doc);
            g.add_edge(t1, d, 1.0);
        }
        g.add_edge(t0, 2 + 4, 0.05); // weak cross-link
        for seed in 0..10u64 {
            let membership =
                leiden_communities_with_seed(&g, Objective::BipartiteCpm, 0.1, seed);
            let n_comms = membership.iter().max().unwrap() + 1;
            assert_eq!(n_comms, 2, "seed {seed}: membership: {membership:?}");
            assert!(
                communities_are_connected(&g, &membership),
                "seed {seed}: {membership:?}"
            );
        }
    }

    #[test]
    fn test_split_disconnected_communities() {
        // Path 0–1–2 plus isolated-by-membership node 3: put {0, 2} in one
        // community with 1 elsewhere — {0, 2} is disconnected and must
        // split.
        let mut g = Graph::new();
        for i in 0..4 {
            g.add_node(format!("n{i}"), NodeType::Term);
        }
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(2, 3, 1.0);
        let mut membership = vec![0, 1, 0, 1];
        split_disconnected_communities(&g, &mut membership);
        assert_ne!(membership[0], membership[2], "{membership:?}");
        assert_ne!(membership[1], membership[3], "{membership:?}");
        assert!(communities_are_connected(&g, &membership));
    }
}
