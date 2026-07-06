//! Implements the features relating to networks.
//!
//! Mirrors `textnets.network`: `Textnet`, `ProjectedTextnet`,
//! `bipartite_rank`, `textual_spanning`, `disparity_filter`, and
//! `giant_component`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

use indexmap::IndexMap;
use nalgebra::DMatrix;

use crate::config::params;
use crate::corpus::TidyText;
use crate::graph::{AttrValue, Graph};
use crate::metrics;
use crate::msg;

/// Document attributes: attribute name → (document label → value).
pub type DocAttrs = HashMap<String, HashMap<String, AttrValue>>;

/// An error from textnet construction or I/O.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NetworkError {
    /// The supplied tidy text or matrix contains no data.
    #[error("data is empty")]
    Empty,
    /// `min_docs` exceeds `max_docs`.
    #[error("min_docs ({min_docs}) must be smaller or equal to max_docs ({max_docs})")]
    DocRange {
        /// The requested minimum document count.
        min_docs: usize,
        /// The effective maximum document count.
        max_docs: usize,
    },
    /// A supplied path does not exist.
    #[error("file '{}' does not exist", .0.display())]
    FileNotFound(PathBuf),
    /// A database error while loading or saving.
    #[cfg(feature = "persistence")]
    #[error("database error")]
    Sqlite(#[from] rusqlite::Error),
    /// The `doc_attrs` entry of a save file could not be parsed.
    #[error("malformed doc_attrs in save file")]
    InvalidDocAttrs(#[source] serde_json::Error),
    /// A supplied cluster membership does not have one entry per node.
    #[error("membership has {got} entries for {expected} nodes")]
    MembershipLength {
        /// Entries in the supplied membership.
        got: usize,
        /// Number of nodes in the graph.
        expected: usize,
    },
    /// A supplied cluster membership uses a community label that is out of
    /// range for the graph (labels must be smaller than the node count, so
    /// relabel sparse memberships contiguously before supplying them).
    #[error("membership label {label} out of range for {expected} nodes")]
    MembershipLabel {
        /// The offending (largest) community label.
        label: usize,
        /// Number of nodes in the graph.
        expected: usize,
    },
    /// A metric supplied to `top_cluster_nodes_by` does not have one entry
    /// per node.
    #[error("metric has {got} entries for {expected} nodes")]
    MetricLength {
        /// Entries in the supplied metric.
        got: usize,
        /// Number of nodes in the graph.
        expected: usize,
    },
}

// ---------------------------------------------------------------------------
// NodeType
// ---------------------------------------------------------------------------

/// Flag to distinguish node types (mirrors `NodeType` / `TERM` / `DOC`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeType {
    /// Document node type.
    Doc,
    /// Term node type.
    Term,
}

/// Document node type (mirrors `tn.DOC`).
pub const DOC: NodeType = NodeType::Doc;
/// Term node type (mirrors `tn.TERM`).
pub const TERM: NodeType = NodeType::Term;

impl NodeType {
    /// The `type` vertex-attribute string ("doc" / "term").
    pub fn as_str(&self) -> &'static str {
        match self {
            NodeType::Doc => "doc",
            NodeType::Term => "term",
        }
    }

    /// Truthiness, mirroring the Python `Flag` (TERM=True, DOC=False).
    pub fn as_bool(&self) -> bool {
        matches!(self, NodeType::Term)
    }
}

// ---------------------------------------------------------------------------
// BiadjacencyMatrix
// ---------------------------------------------------------------------------

/// Matrix relating documents to terms (mirrors `BiadjacencyMatrix`).
///
/// Rows are documents (sorted by label), columns are terms (sorted).
#[derive(Debug, Clone)]
pub struct BiadjacencyMatrix {
    /// The dense weight matrix (docs × terms).
    pub m: DMatrix<f64>,
    /// Row labels (document labels).
    pub doc_labels: Vec<String>,
    /// Column labels (terms).
    pub term_labels: Vec<String>,
}

impl BiadjacencyMatrix {
    /// Is the matrix empty?
    pub fn is_empty(&self) -> bool {
        self.m.nrows() == 0 || self.m.ncols() == 0
    }

    /// The matrix in `float32`, mirroring `LiteFrame.to_array` (used for
    /// projection weights).
    pub fn to_array_f32(&self) -> DMatrix<f32> {
        self.m.map(|v| v as f32)
    }
}

/// Mirrors `_matrix_from_tidy_text`.
///
/// Duplicate `(label, term)` rows keep the *first* non-NaN weight, matching
/// pandas `groupby(["label", "term"]).first()`.
///
/// # Errors
///
/// Returns [`NetworkError::DocRange`] if `min_docs` exceeds `max_docs`
/// (Python raises `ValueError`).
pub fn matrix_from_tidy_text(
    tidy_text: &TidyText,
    min_docs: usize,
    max_docs: Option<usize>,
) -> Result<BiadjacencyMatrix, NetworkError> {
    let unique_labels: HashSet<&str> = tidy_text.rows.iter().map(|r| r.label.as_str()).collect();
    let max_docs = max_docs.unwrap_or(unique_labels.len());
    if min_docs > max_docs {
        return Err(NetworkError::DocRange { min_docs, max_docs });
    }
    // count = tidy_text.groupby("term").count()["n"] — rows per term.
    let mut count: HashMap<&str, usize> = HashMap::new();
    for row in &tidy_text.rows {
        *count.entry(row.term.as_str()).or_insert(0) += 1;
    }
    let kept: HashSet<&str> = count
        .iter()
        .filter(|&(_, &c)| c >= min_docs && c <= max_docs)
        .map(|(&t, _)| t)
        .collect();
    // unstack: rows = sorted labels present in the filtered data, columns =
    // sorted terms.
    let mut doc_labels: Vec<String> = tidy_text
        .rows
        .iter()
        .filter(|r| kept.contains(r.term.as_str()))
        .map(|r| r.label.clone())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    doc_labels.sort();
    let mut term_labels: Vec<String> = kept.iter().map(|t| t.to_string()).collect();
    term_labels.sort();

    let doc_idx: HashMap<&str, usize> = doc_labels
        .iter()
        .enumerate()
        .map(|(i, l)| (l.as_str(), i))
        .collect();
    let term_idx: HashMap<&str, usize> = term_labels
        .iter()
        .enumerate()
        .map(|(i, t)| (t.as_str(), i))
        .collect();

    // NaN marks "not yet written": pandas `.first()` keeps the first
    // non-null value per (label, term) group, and absent cells become 0
    // (`unstack(fill_value=0)`).
    let mut m = DMatrix::<f64>::from_element(doc_labels.len(), term_labels.len(), f64::NAN);
    for row in &tidy_text.rows {
        if let (Some(&di), Some(&tj)) = (
            doc_idx.get(row.label.as_str()),
            term_idx.get(row.term.as_str()),
        ) {
            if m[(di, tj)].is_nan() {
                m[(di, tj)] = row.term_weight;
            }
        }
    }
    for v in m.iter_mut() {
        if v.is_nan() {
            *v = 0.0;
        }
    }
    Ok(BiadjacencyMatrix {
        m,
        doc_labels,
        term_labels,
    })
}

/// Mirrors `_graph_from_matrix` (`ig.Graph.Biadjacency`): document nodes
/// first, then term nodes; edges in row-major matrix order.
fn graph_from_matrix(m: &BiadjacencyMatrix) -> Graph {
    let n_docs = m.m.nrows();
    let n_terms = m.m.ncols();
    let mut g = Graph::with_capacity(n_docs + n_terms);
    // Python bakes `cost = 1/w^tuning` into edge attributes here; snapshot
    // the parameter so later metric calls see construction-time semantics.
    g.set_tuning(params().tuning_parameter);
    for label in &m.doc_labels {
        g.add_node(label.clone(), NodeType::Doc);
    }
    for label in &m.term_labels {
        g.add_node(label.clone(), NodeType::Term);
    }
    for di in 0..n_docs {
        for tj in 0..n_terms {
            let w = m.m[(di, tj)];
            if w != 0.0 {
                g.add_edge(di, n_docs + tj, w);
            }
        }
    }
    g
}

// ---------------------------------------------------------------------------
// Textnet
// ---------------------------------------------------------------------------

/// Options for constructing a [`Textnet`] (mirrors `Textnet.__init__`
/// keyword arguments).
#[derive(Debug, Clone, Default)]
pub struct TextnetOptions {
    /// Minimum number of documents a term must appear in (default: 2).
    pub min_docs: Option<usize>,
    /// Maximum number of documents a term can appear in (default: any).
    pub max_docs: Option<usize>,
    /// Keep only the largest connected component of the network.
    pub connected: bool,
    /// Remove edges with weights far below average.
    pub remove_weak_edges: bool,
    /// Additional attributes of document nodes.
    pub doc_attrs: Option<DocAttrs>,
}

/// Textnet for the relational analysis of meanings (mirrors `Textnet`).
///
/// A bipartite network of documents and terms, weighted by *tf-idf*.
pub struct Textnet {
    matrix: BiadjacencyMatrix,
    connected: bool,
    doc_attrs: Option<DocAttrs>,
    graph_cache: OnceLock<Graph>,
    m_cache: OnceLock<BiadjacencyMatrix>,
    hits_cache: OnceLock<Vec<f64>>,
    cohits_cache: OnceLock<Vec<f64>>,
    birank_cache: OnceLock<Vec<f64>>,
    clusters_cache: RwLock<Option<Vec<usize>>>,
}

impl Textnet {
    /// Build a textnet from a [`TidyText`] (mirrors `Textnet(data, ...)`).
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::Empty`] for empty data and
    /// [`NetworkError::DocRange`] if `min_docs > max_docs` (Python raises
    /// `ValueError` for both).
    pub fn new(data: &TidyText, opts: TextnetOptions) -> Result<Self, NetworkError> {
        if data.is_empty() {
            return Err(NetworkError::Empty);
        }
        let matrix = matrix_from_tidy_text(data, opts.min_docs.unwrap_or(2), opts.max_docs)?;
        Ok(Self::from_matrix_opts(matrix, opts))
    }

    /// Build a textnet from a bipartite adjacency matrix (mirrors passing a
    /// `BiadjacencyMatrix` to `Textnet`).
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::Empty`] for an empty matrix.
    pub fn from_matrix(
        matrix: BiadjacencyMatrix,
        opts: TextnetOptions,
    ) -> Result<Self, NetworkError> {
        if matrix.is_empty() {
            return Err(NetworkError::Empty);
        }
        Ok(Self::from_matrix_opts(matrix, opts))
    }

    fn from_matrix_opts(mut matrix: BiadjacencyMatrix, opts: TextnetOptions) -> Self {
        if opts.remove_weak_edges {
            matrix = remove_weak_edges(matrix);
        }
        Self {
            matrix,
            connected: opts.connected,
            doc_attrs: opts.doc_attrs,
            graph_cache: OnceLock::new(),
            m_cache: OnceLock::new(),
            hits_cache: OnceLock::new(),
            cohits_cache: OnceLock::new(),
            birank_cache: OnceLock::new(),
            clusters_cache: RwLock::new(None),
        }
    }

    /// Direct access to the underlying graph (cached, like the Python
    /// `graph` cached property).
    pub fn graph(&self) -> &Graph {
        self.graph_cache.get_or_init(|| {
            let mut g = graph_from_matrix(&self.matrix);
            if let Some(doc_attrs) = &self.doc_attrs {
                for (name, attr) in doc_attrs {
                    let values: Vec<AttrValue> = g
                        .node_ids
                        .iter()
                        .map(|id| attr.get(id).cloned().unwrap_or(AttrValue::Null))
                        .collect();
                    g.node_attrs.insert(name.clone(), values);
                }
            }
            if self.connected {
                giant_component(&g)
            } else {
                g
            }
        })
    }

    /// Weighted bipartite adjacency matrix of the bipartite graph (mirrors
    /// the `m` cached property). When `connected` was requested, this is
    /// reconstructed from the giant component; the reconstruction is cached
    /// (like Python's `cached_property`) and cloned on each call.
    pub fn m(&self) -> BiadjacencyMatrix {
        if !self.connected {
            return self.matrix.clone();
        }
        self.m_cache.get_or_init(|| self.reconstruct_m()).clone()
    }

    /// Rebuild the biadjacency matrix from the (giant-component) graph,
    /// mirroring Python's `a[a == 1] = self.edges["weight"]` trick.
    fn reconstruct_m(&self) -> BiadjacencyMatrix {
        let g = self.graph();
        let doc_labels: Vec<String> = g
            .node_ids
            .iter()
            .zip(&g.node_types)
            .filter(|(_, t)| **t == NodeType::Doc)
            .map(|(l, _)| l.clone())
            .collect();
        let term_labels: Vec<String> = g
            .node_ids
            .iter()
            .zip(&g.node_types)
            .filter(|(_, t)| **t == NodeType::Term)
            .map(|(l, _)| l.clone())
            .collect();
        let doc_pos: HashMap<usize, usize> = g
            .node_types
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == NodeType::Doc)
            .map(|(old, _)| old)
            .enumerate()
            .map(|(new, old)| (old, new))
            .collect();
        let term_pos: HashMap<usize, usize> = g
            .node_types
            .iter()
            .enumerate()
            .filter(|(_, t)| **t == NodeType::Term)
            .map(|(old, _)| old)
            .enumerate()
            .map(|(new, old)| (old, new))
            .collect();
        let mut m = DMatrix::<f64>::zeros(doc_labels.len(), term_labels.len());
        for (a, b, w) in g.edges() {
            if let (Some(&di), Some(&tj)) = (doc_pos.get(&a), term_pos.get(&b)) {
                m[(di, tj)] = w;
            } else if let (Some(&di), Some(&tj)) = (doc_pos.get(&b), term_pos.get(&a)) {
                m[(di, tj)] = w;
            }
        }
        BiadjacencyMatrix {
            m,
            doc_labels,
            term_labels,
        }
    }

    /// Number of vertices (mirrors `vcount()`).
    pub fn vcount(&self) -> usize {
        self.graph().vcount()
    }

    /// Number of edges (mirrors `ecount()`).
    pub fn ecount(&self) -> usize {
        self.graph().ecount()
    }

    /// Summary of the underlying graph.
    pub fn summary(&self) -> String {
        self.graph().summary()
    }

    /// Node labels, in graph order.
    pub fn node_ids(&self) -> &[String] {
        &self.graph().node_ids
    }

    /// Node types (mirrors the `node_types` property).
    pub fn node_types(&self) -> &[NodeType] {
        &self.graph().node_types
    }

    /// Unweighted node degree, indexed like `node_ids` (mirrors `degree`).
    pub fn degree(&self) -> Vec<usize> {
        let g = self.graph();
        (0..g.vcount()).map(|v| g.degree(v)).collect()
    }

    /// Weighted node degree (mirrors `strength`).
    pub fn strength(&self) -> Vec<f64> {
        let g = self.graph();
        (0..g.vcount()).map(|v| g.strength(v)).collect()
    }

    /// Save the underlying graph in GraphML format (mirrors `save_graph`).
    ///
    /// Unlike Python, which infers the format from the file suffix and
    /// supports many formats, this always writes GraphML regardless of the
    /// target's extension. The `cost` edge attribute uses the
    /// `tuning_parameter` snapshotted when the graph was built (mirroring
    /// Python's stored `cost` attribute), not the current global parameter.
    pub fn save_graph(&self, target: impl AsRef<Path>) -> std::io::Result<()> {
        self.graph().write_graphml(target)
    }

    /// Project to one-mode network (mirrors `Textnet.project` with
    /// `connected=False`).
    ///
    /// Weights are float32 dot products, like Python. The TERM projection
    /// reproduces scipy's sparse accumulation order exactly; the DOC
    /// projection uses a dense float32 matrix product whose accumulation
    /// order may differ from numpy's BLAS in the last float32 ulp
    /// (agreement within ~1e-6 relative, never worse).
    pub fn project(&self, node_type: NodeType) -> ProjectedTextnet {
        self.project_impl(node_type, false)
    }

    /// Project to one-mode network, keeping only the giant component
    /// (mirrors `Textnet.project` with `connected=True`).
    pub fn project_connected(&self, node_type: NodeType) -> ProjectedTextnet {
        self.project_impl(node_type, true)
    }

    fn project_impl(&self, node_type: NodeType, connected: bool) -> ProjectedTextnet {
        let g = self.graph();

        // igraph bipartite_projection: nodes of the requested type, edges
        // between nodes sharing at least one neighbor.
        let type_nodes: Vec<usize> = (0..g.vcount())
            .filter(|&v| g.node_types[v] == node_type)
            .collect();
        let pos: HashMap<usize, usize> = type_nodes
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new))
            .collect();
        let mut proj = Graph::with_capacity(type_nodes.len());
        // Python re-bakes `cost` at projection time from the then-current
        // tuning parameter.
        proj.set_tuning(params().tuning_parameter);
        for &v in &type_nodes {
            proj.add_node(g.node_ids[v].clone(), node_type);
        }
        // Projection weights in float32, mirroring Python's per-type split:
        // the TERM projection uses the *sparse* product
        // (`to_sparse_array().T @ to_sparse_array()`), the DOC projection
        // the dense `to_array() @ to_array().T`. The split matters twice
        // over — terms are the dimension where a dense n² Gram matrix
        // explodes, and float32 accumulation order differs between the two,
        // so each side must mirror its Python counterpart.
        let dense: Option<DMatrix<f32>> = match node_type {
            NodeType::Term => None,
            NodeType::Doc => {
                let a32 = self.m().to_array_f32();
                Some(&a32 * a32.transpose())
            }
        };
        for &v in &type_nodes {
            // Sparse row of f32 dot products with v's co-neighbors,
            // accumulated by scanning its neighbors' adjacency lists in
            // ascending-postings order — the same accumulation scipy's CSR
            // matmul performs. Work and memory are proportional to the
            // number of co-occurring pairs.
            let mut row: IndexMap<usize, f32> = IndexMap::new();
            for (u, wu) in g.neighbors_weighted(v) {
                let wu = wu as f32;
                for (w, ww) in g.neighbors_weighted(u) {
                    if w == v || g.node_types[w] != node_type {
                        continue;
                    }
                    *row.entry(w).or_insert(0.0) += wu * ww as f32;
                }
            }
            // Each pair is first discovered at its smaller-index endpoint
            // (both endpoints see it, and the smaller one is scanned
            // first), so inserting only larger-index partners — in
            // first-encounter order — adds every edge exactly once.
            let vi = pos[&v];
            for (w, weight) in row {
                if w > v {
                    let wi = pos[&w];
                    let weight = match &dense {
                        Some(m) => f64::from(m[(vi, wi)]),
                        None => f64::from(weight),
                    };
                    proj.add_edge(vi, wi, weight);
                }
            }
        }
        let proj = if connected {
            giant_component(&proj)
        } else {
            proj
        };
        ProjectedTextnet::from_graph(proj)
    }

    /// HITS rank of nodes (mirrors the `hits` cached property; computed
    /// once, cloned on each call).
    pub fn hits(&self) -> Vec<f64> {
        self.hits_cache
            .get_or_init(|| {
                bipartite_rank(self, Normalizer::Hits, BipartiteRankOptions::default())
            })
            .clone()
    }

    /// CoHITS rank of nodes (mirrors the `cohits` cached property; computed
    /// once, cloned on each call).
    pub fn cohits(&self) -> Vec<f64> {
        self.cohits_cache
            .get_or_init(|| {
                bipartite_rank(self, Normalizer::Cohits, BipartiteRankOptions::default())
            })
            .clone()
    }

    /// BiRank of nodes (mirrors the `birank` cached property; computed
    /// once, cloned on each call).
    pub fn birank(&self) -> Vec<f64> {
        self.birank_cache
            .get_or_init(|| {
                bipartite_rank(self, Normalizer::Birank, BipartiteRankOptions::default())
            })
            .clone()
    }

    /// Unweighted bipartite clustering coefficient (mirrors `bipartite_cc`;
    /// Latapy et al. 2008).
    ///
    /// The second-order neighborhood is accumulated in ascending node
    /// order, so results are bit-for-bit reproducible across runs (Python
    /// iterates a set of vertices, whose float summation order is
    /// arbitrary, so agreement with Python is within rounding only).
    pub fn bipartite_cc(&self) -> Vec<f64> {
        let g = self.graph();
        let n = g.vcount();
        let mut ccs = Vec::with_capacity(n);
        for node in 0..n {
            let fon: HashSet<usize> = g.neighbors(node).collect();
            let mut son: HashSet<usize> = HashSet::new();
            for &nbr in &fon {
                for nn in g.neighbors(nbr) {
                    son.insert(nn);
                }
            }
            son.remove(&node);
            // Sort for a fixed float-accumulation order.
            let mut son: Vec<usize> = son.into_iter().collect();
            son.sort_unstable();
            let mut cc: f64 = 0.0;
            for &nn in &son {
                let nnn: HashSet<usize> = g.neighbors(nn).collect();
                let inter = nnn.intersection(&fon).count() as f64;
                let union = nnn.union(&fon).count() as f64;
                cc += inter / union;
            }
            if cc > 0.0 {
                cc /= son.len() as f64;
            }
            ccs.push(cc);
        }
        ccs
    }

    /// Graph partition via bipartite CPM Leiden (mirrors the `clusters`
    /// property; can be overridden with [`set_clusters`](Self::set_clusters)).
    ///
    /// The Leiden algorithm is a reimplementation of leidenalg's bipartite
    /// CPM multiplex setup: same objective, but a different RNG and move
    /// order, so partitions are comparable to Python's — not identical —
    /// even with the same `seed` parameter.
    pub fn clusters(&self) -> Vec<usize> {
        if let Some(c) = read_lock(&self.clusters_cache).as_ref() {
            return c.clone();
        }
        let membership =
            metrics::leiden_communities(self.graph(), metrics::Objective::BipartiteCpm);
        *write_lock(&self.clusters_cache) = Some(membership.clone());
        membership
    }

    /// Supply a custom partition (mirrors the `clusters` setter).
    ///
    /// Unlike Python, which also accepts clustering/dendrogram objects and
    /// dicts, only a flat membership vector (one community label per node,
    /// in node order) is supported.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::MembershipLength`] unless the membership has
    /// exactly one entry per node, and [`NetworkError::MembershipLabel`] if
    /// any community label is `>=` the node count (relabel sparse
    /// memberships contiguously first; this bounds internal allocations).
    pub fn set_clusters(&self, membership: Vec<usize>) -> Result<(), NetworkError> {
        validate_membership(&membership, self.vcount())?;
        *write_lock(&self.clusters_cache) = Some(membership);
        Ok(())
    }

    /// Reset the partition (mirrors the `clusters` deleter).
    pub fn del_clusters(&self) {
        *write_lock(&self.clusters_cache) = None;
    }

    /// Modularity based on the graph partition (mirrors `modularity`).
    pub fn modularity(&self) -> f64 {
        metrics::modularity(self.graph(), &self.clusters())
    }

    /// Weighted node degree within each cluster's subgraph (mirrors
    /// `cluster_strength`).
    pub fn cluster_strength(&self) -> Vec<f64> {
        cluster_strength(self.graph(), &self.clusters())
    }

    /// Weighted local clustering coefficient within each cluster's subgraph
    /// (mirrors `cluster_local_cc`). NaN for nodes with degree < 2.
    pub fn cluster_local_cc(&self) -> Vec<f64> {
        cluster_local_cc(self.graph(), &self.clusters())
    }

    /// Show top nodes per cluster, ranked by cluster strength (mirrors
    /// `top_cluster_nodes` with the default `rank_nodes_by`). Empty
    /// clusters are omitted, like pandas `groupby`.
    pub fn top_cluster_nodes(&self, n: usize) -> Vec<ClusterNodes> {
        top_cluster_nodes(self.graph(), &self.clusters(), &self.cluster_strength(), n)
    }

    /// Show top nodes per cluster, ranked by a caller-supplied metric
    /// (mirrors `top_cluster_nodes(rank_nodes_by=...)`), one value per node
    /// in node order. Empty clusters are omitted.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::MetricLength`] unless the metric has exactly
    /// one entry per node.
    pub fn top_cluster_nodes_by(
        &self,
        n: usize,
        metric: &[f64],
    ) -> Result<Vec<ClusterNodes>, NetworkError> {
        if metric.len() != self.vcount() {
            return Err(NetworkError::MetricLength {
                got: metric.len(),
                expected: self.vcount(),
            });
        }
        Ok(top_cluster_nodes(self.graph(), &self.clusters(), metric, n))
    }

    /// Save a textnet to file (mirrors `Textnet.save`).
    ///
    /// The on-disk layout matches Python's (`textnet_im` has one column per
    /// document), so SQLite's default 2000-column limit applies: saving a
    /// textnet with more than 1999 documents fails with a database error —
    /// the same limit pandas `to_sql` runs into.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::Sqlite`] if the file cannot be written.
    #[cfg(feature = "persistence")]
    pub fn save(&self, target: impl AsRef<Path>) -> Result<(), NetworkError> {
        let mut conn = rusqlite::Connection::open(target.as_ref())?;
        let m = self.m();
        let tx = conn.transaction()?;
        // textnet_im: index "term", one column per document label (m.T).
        tx.execute("DROP TABLE IF EXISTS textnet_im", [])?;
        let mut cols: Vec<String> = vec!["term TEXT".to_string()];
        cols.extend(
            m.doc_labels
                .iter()
                .map(|l| format!("\"{}\" REAL", l.replace('"', "\"\""))),
        );
        tx.execute(
            &format!("CREATE TABLE textnet_im ({})", cols.join(", ")),
            [],
        )?;
        let placeholders: Vec<String> = (0..=m.doc_labels.len())
            .map(|i| format!("?{}", i + 1))
            .collect();
        {
            let mut stmt = tx.prepare(&format!(
                "INSERT INTO textnet_im VALUES ({})",
                placeholders.join(", ")
            ))?;
            for (tj, term) in m.term_labels.iter().enumerate() {
                let mut values: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(term.clone())];
                for di in 0..m.doc_labels.len() {
                    values.push(Box::new(m.m[(di, tj)]));
                }
                let refs: Vec<&dyn rusqlite::ToSql> = values.iter().map(Box::as_ref).collect();
                stmt.execute(refs.as_slice())?;
            }
        }
        tx.execute("DROP TABLE IF EXISTS textnet_meta", [])?;
        tx.execute("CREATE TABLE textnet_meta (keys TEXT, \"values\" TEXT)", [])?;
        tx.execute(
            "INSERT INTO textnet_meta VALUES ('connected', ?1)",
            [if self.connected { "1" } else { "0" }],
        )?;
        let doc_attrs_json =
            serde_json::to_string(&self.doc_attrs).expect("doc_attrs serialize to JSON");
        tx.execute(
            "INSERT INTO textnet_meta VALUES ('doc_attrs', ?1)",
            [doc_attrs_json],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Load a textnet from file (mirrors `Textnet.load`).
    ///
    /// Files written by Python textnets load too, including `doc_attrs`
    /// with nested lists/objects. One caveat: Python's `json.dumps` spells
    /// float NaN/Infinity attribute values as bare `NaN`/`Infinity` tokens,
    /// which are not standard JSON and fail to parse here
    /// ([`NetworkError::InvalidDocAttrs`]).
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::FileNotFound`] if the path does not exist,
    /// [`NetworkError::Sqlite`] for malformed files (no cells are ever
    /// silently zeroed), and [`NetworkError::InvalidDocAttrs`] when the
    /// stored document attributes cannot be parsed.
    #[cfg(feature = "persistence")]
    pub fn load(source: impl AsRef<Path>) -> Result<Self, NetworkError> {
        let source = source.as_ref();
        if !source.exists() {
            return Err(NetworkError::FileNotFound(source.to_path_buf()));
        }
        let conn = rusqlite::Connection::open(source)?;
        let mut stmt = conn.prepare("SELECT * FROM textnet_im")?;
        let headers: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let doc_labels: Vec<String> = headers.iter().skip(1).cloned().collect();
        let mut term_labels: Vec<String> = Vec::new();
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut query = stmt.query([])?;
        while let Some(row) = query.next()? {
            term_labels.push(row.get(0)?);
            let mut vals = Vec::with_capacity(doc_labels.len());
            for i in 1..headers.len() {
                vals.push(row.get::<_, f64>(i)?);
            }
            rows.push(vals);
        }
        drop(query);
        drop(stmt);
        // m read as term × doc, transpose to doc × term.
        let mut m = DMatrix::<f64>::zeros(doc_labels.len(), term_labels.len());
        for (tj, vals) in rows.iter().enumerate() {
            for (di, &v) in vals.iter().enumerate() {
                m[(di, tj)] = v;
            }
        }
        let connected: String = conn.query_row(
            "SELECT \"values\" FROM textnet_meta WHERE keys = 'connected'",
            [],
            |r| r.get(0),
        )?;
        let doc_attrs_json: String = conn.query_row(
            "SELECT \"values\" FROM textnet_meta WHERE keys = 'doc_attrs'",
            [],
            |r| r.get(0),
        )?;
        let doc_attrs: Option<DocAttrs> =
            serde_json::from_str(&doc_attrs_json).map_err(NetworkError::InvalidDocAttrs)?;
        Self::from_matrix(
            BiadjacencyMatrix {
                m,
                doc_labels,
                term_labels,
            },
            TextnetOptions {
                connected: connected == "1",
                doc_attrs,
                ..TextnetOptions::default()
            },
        )
    }
}

/// Mirrors `Textnet.__init__`'s `remove_weak_edges` step.
fn remove_weak_edges(matrix: BiadjacencyMatrix) -> BiadjacencyMatrix {
    let weights: Vec<f64> = matrix.m.iter().filter(|&&w| w > 0.0).copied().collect();
    if weights.is_empty() {
        return matrix;
    }
    let mut sorted = weights;
    sorted.sort_by(f64::total_cmp);
    let q1 = percentile(&sorted, 0.25);
    let q3 = percentile(&sorted, 0.75);
    let median = percentile(&sorted, 0.50);
    let iqr = q3 - q1;
    let cutoff = median - 1.5 * iqr;
    if cutoff <= 0.0 {
        return matrix;
    }
    // self._matrix[self._matrix > cutoff].dropna(how="all").fillna(0)
    let BiadjacencyMatrix {
        mut m,
        doc_labels,
        term_labels,
    } = matrix;
    for v in m.iter_mut() {
        if *v <= cutoff {
            *v = 0.0;
        }
    }
    let kept_rows: Vec<usize> = (0..m.nrows())
        .filter(|&r| m.row(r).iter().any(|&w| w != 0.0))
        .collect();
    if kept_rows.len() == m.nrows() {
        return BiadjacencyMatrix {
            m,
            doc_labels,
            term_labels,
        };
    }
    let mut pruned = DMatrix::<f64>::zeros(kept_rows.len(), m.ncols());
    for (new_r, &old_r) in kept_rows.iter().enumerate() {
        for c in 0..m.ncols() {
            pruned[(new_r, c)] = m[(old_r, c)];
        }
    }
    BiadjacencyMatrix {
        m: pruned,
        doc_labels: kept_rows.iter().map(|&r| doc_labels[r].clone()).collect(),
        term_labels,
    }
}

/// Linear-interpolation percentile (pandas `quantile` default).
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = idx - lo as f64;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

// ---------------------------------------------------------------------------
// ProjectedTextnet
// ---------------------------------------------------------------------------

/// One-mode projection of a textnet (mirrors `ProjectedTextnet`).
pub struct ProjectedTextnet {
    graph: Graph,
    clusters_cache: RwLock<Option<Vec<usize>>>,
}

impl ProjectedTextnet {
    pub(crate) fn from_graph(graph: Graph) -> Self {
        Self {
            graph,
            clusters_cache: RwLock::new(None),
        }
    }

    /// Direct access to the underlying graph.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Number of vertices.
    pub fn vcount(&self) -> usize {
        self.graph.vcount()
    }

    /// Number of edges.
    pub fn ecount(&self) -> usize {
        self.graph.ecount()
    }

    /// Summary of the underlying graph.
    pub fn summary(&self) -> String {
        self.graph.summary()
    }

    /// Node labels.
    pub fn node_ids(&self) -> &[String] {
        &self.graph.node_ids
    }

    /// Node types.
    pub fn node_types(&self) -> &[NodeType] {
        &self.graph.node_types
    }

    /// Weighted adjacency matrix (mirrors the `m` property).
    pub fn m(&self) -> DMatrix<f64> {
        let n = self.graph.vcount();
        let mut m = DMatrix::<f64>::zeros(n, n);
        for (a, b, w) in self.graph.edges() {
            m[(a, b)] = w;
            m[(b, a)] = w;
        }
        m
    }

    /// Unweighted degree.
    pub fn degree(&self) -> Vec<usize> {
        (0..self.graph.vcount())
            .map(|v| self.graph.degree(v))
            .collect()
    }

    /// Weighted degree.
    pub fn strength(&self) -> Vec<f64> {
        (0..self.graph.vcount())
            .map(|v| self.graph.strength(v))
            .collect()
    }

    /// Weighted betweenness centrality (cost weights).
    ///
    /// Costs are `1 / weight^tuning_parameter` with the tuning value
    /// snapshotted at projection time, mirroring Python's stored `cost`
    /// edge attribute; changing the global parameter afterwards has no
    /// effect.
    pub fn betweenness(&self) -> Vec<f64> {
        metrics::betweenness_centrality(&self.graph)
    }

    /// Weighted closeness centrality (cost weights).
    ///
    /// Costs use the tuning value snapshotted at projection time (see
    /// [`betweenness`](Self::betweenness)).
    pub fn closeness(&self) -> Vec<f64> {
        metrics::closeness_centrality(&self.graph)
    }

    /// Weighted harmonic centrality (cost weights).
    ///
    /// Costs use the tuning value snapshotted at projection time (see
    /// [`betweenness`](Self::betweenness)).
    pub fn harmonic(&self) -> Vec<f64> {
        metrics::harmonic_centrality(&self.graph)
    }

    /// Weighted eigenvector centrality.
    pub fn eigenvector_centrality(&self) -> Vec<f64> {
        metrics::eigenvector_centrality(&self.graph)
    }

    /// Weighted PageRank centrality.
    pub fn pagerank(&self) -> Vec<f64> {
        metrics::pagerank(&self.graph)
    }

    /// Textual spanning measure (mirrors the `spanning` property).
    pub fn spanning(&self) -> Vec<f64> {
        if self.node_types().iter().any(|t| t.as_bool()) {
            msg::warn("Textual spanning is only defined for document nodes.");
        }
        if !self.graph.is_connected() {
            msg::warn(
                "Graph is disconnected. The textual spanning measure is not \
                 effective on disconnected graphs.",
            );
        }
        textual_spanning(&self.m(), 1.0)
    }

    /// Return graph backbone (mirrors `alpha_cut`).
    ///
    /// Removes edges with an alpha significance value at or above the
    /// threshold, then keeps the giant component. Significance scores are
    /// recomputed on every call and never persisted (Python attaches an
    /// `alpha` edge attribute to the original graph, visible in later
    /// `save_graph` output; due to a bug in its cache check it recomputes
    /// each call too).
    pub fn alpha_cut(&self, alpha: f64) -> ProjectedTextnet {
        let alphas = disparity_filter(&self.graph);
        let mut pruned = self.graph.clone();
        let edges = self.graph.edges();
        for ((a, b, _), &al) in edges.iter().zip(&alphas) {
            if al >= alpha {
                pruned.remove_edge(*a, *b);
            }
        }
        ProjectedTextnet::from_graph(giant_component(&pruned))
    }

    /// Graph partition via modularity Leiden (mirrors `_partition_graph`).
    ///
    /// The Leiden algorithm is a reimplementation of leidenalg's modularity
    /// setup: same objective, but a different RNG and move order, so
    /// partitions are comparable to Python's — not identical — even with
    /// the same `seed` parameter.
    pub fn clusters(&self) -> Vec<usize> {
        if let Some(c) = read_lock(&self.clusters_cache).as_ref() {
            return c.clone();
        }
        let membership = metrics::leiden_communities(&self.graph, metrics::Objective::Modularity);
        *write_lock(&self.clusters_cache) = Some(membership.clone());
        membership
    }

    /// Supply a custom partition (mirrors the `clusters` setter).
    ///
    /// Unlike Python, which also accepts clustering/dendrogram objects and
    /// dicts, only a flat membership vector (one community label per node,
    /// in node order) is supported.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::MembershipLength`] unless the membership has
    /// exactly one entry per node, and [`NetworkError::MembershipLabel`] if
    /// any community label is `>=` the node count (relabel sparse
    /// memberships contiguously first; this bounds internal allocations).
    pub fn set_clusters(&self, membership: Vec<usize>) -> Result<(), NetworkError> {
        validate_membership(&membership, self.vcount())?;
        *write_lock(&self.clusters_cache) = Some(membership);
        Ok(())
    }

    /// Reset the partition.
    pub fn del_clusters(&self) {
        *write_lock(&self.clusters_cache) = None;
    }

    /// Modularity based on the graph partition.
    pub fn modularity(&self) -> f64 {
        metrics::modularity(&self.graph, &self.clusters())
    }

    /// Weighted node degree within each cluster's subgraph.
    pub fn cluster_strength(&self) -> Vec<f64> {
        cluster_strength(&self.graph, &self.clusters())
    }

    /// Weighted local clustering coefficient within each cluster's subgraph.
    pub fn cluster_local_cc(&self) -> Vec<f64> {
        cluster_local_cc(&self.graph, &self.clusters())
    }

    /// Show top nodes per cluster, ranked by cluster strength. Empty
    /// clusters are omitted, like pandas `groupby`.
    pub fn top_cluster_nodes(&self, n: usize) -> Vec<ClusterNodes> {
        top_cluster_nodes(&self.graph, &self.clusters(), &self.cluster_strength(), n)
    }

    /// Show top nodes per cluster, ranked by a caller-supplied metric
    /// (mirrors `top_cluster_nodes(rank_nodes_by=...)`), one value per node
    /// in node order. Empty clusters are omitted.
    ///
    /// # Errors
    ///
    /// Returns [`NetworkError::MetricLength`] unless the metric has exactly
    /// one entry per node.
    pub fn top_cluster_nodes_by(
        &self,
        n: usize,
        metric: &[f64],
    ) -> Result<Vec<ClusterNodes>, NetworkError> {
        if metric.len() != self.vcount() {
            return Err(NetworkError::MetricLength {
                got: metric.len(),
                expected: self.vcount(),
            });
        }
        Ok(top_cluster_nodes(&self.graph, &self.clusters(), metric, n))
    }

    /// Save the underlying graph in GraphML format.
    ///
    /// Always GraphML regardless of the target's extension (Python infers
    /// the format from the suffix). The `cost` edge attribute uses the
    /// tuning value snapshotted at projection time.
    pub fn save_graph(&self, target: impl AsRef<Path>) -> std::io::Result<()> {
        self.graph.write_graphml(target)
    }
}

/// Read a poisoned-tolerant lock: the cached membership stays usable even
/// if another thread panicked while holding the lock.
fn read_lock<T>(lock: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Write counterpart of [`read_lock`].
fn write_lock<T>(lock: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Validate a user-supplied cluster membership: one entry per node, all
/// labels `< expected` (so `max_label + 1` allocations stay bounded).
fn validate_membership(membership: &[usize], expected: usize) -> Result<(), NetworkError> {
    if membership.len() != expected {
        return Err(NetworkError::MembershipLength {
            got: membership.len(),
            expected,
        });
    }
    if let Some(&max) = membership.iter().max() {
        if max >= expected {
            return Err(NetworkError::MembershipLabel {
                label: max,
                expected,
            });
        }
    }
    Ok(())
}

/// Descending order with NaN last (pandas `sort_values(ascending=False)`
/// semantics, `na_position="last"`). A total order, so sorting never
/// panics and NaN scores (e.g. isolated-node closeness) sink to the end.
fn rank_desc_nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => b.total_cmp(&a),
    }
}

/// Rank nodes by a metric, descending, and keep the top `n` (mirrors the
/// `top_*` methods created by `_make_top`).
///
/// The sort is stable, so tied nodes keep node order — deterministic,
/// whereas Python's pandas `sort_values` uses an unstable quicksort whose
/// tied ordering is arbitrary. With ties at the cutoff, the selected nodes
/// can therefore differ from Python's.
fn top_nodes(ids: &[String], values: &[f64], n: usize) -> Vec<(String, f64)> {
    let mut pairs: Vec<(String, f64)> = ids.iter().cloned().zip(values.iter().copied()).collect();
    pairs.sort_by(|a, b| rank_desc_nan_last(a.1, b.1));
    pairs.truncate(n);
    pairs
}

impl Textnet {
    /// Show nodes sorted by unweighted degree (mirrors `top_degree`).
    /// Ties keep node order (stable sort; see [`top_strength`](Self::top_strength)).
    pub fn top_degree(&self, n: usize) -> Vec<(String, f64)> {
        let deg: Vec<f64> = self.degree().iter().map(|&d| d as f64).collect();
        top_nodes(self.node_ids(), &deg, n)
    }

    /// Show nodes sorted by weighted degree (mirrors `top_strength`).
    ///
    /// All `top_*` rankings sort stably, so tied nodes keep node order —
    /// deterministic, unlike Python's pandas quicksort, whose tied
    /// ordering (and thus the selection at the cutoff) is arbitrary.
    pub fn top_strength(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.strength(), n)
    }

    /// Show nodes sorted by HITS rank (mirrors `top_hits`).
    /// Ties keep node order (stable sort).
    pub fn top_hits(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.hits(), n)
    }

    /// Show nodes sorted by CoHITS rank (mirrors `top_cohits`).
    /// Ties keep node order (stable sort).
    pub fn top_cohits(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.cohits(), n)
    }

    /// Show nodes sorted by BiRank (mirrors `top_birank`).
    /// Ties keep node order (stable sort).
    pub fn top_birank(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.birank(), n)
    }

    /// Show nodes sorted by bipartite clustering coefficient (mirrors
    /// `top_bipartite_cc`). Ties keep node order (stable sort).
    pub fn top_bipartite_cc(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.bipartite_cc(), n)
    }
}

impl ProjectedTextnet {
    /// Show nodes sorted by unweighted degree (mirrors `top_degree`).
    /// Ties keep node order (stable sort; see [`top_strength`](Self::top_strength)).
    pub fn top_degree(&self, n: usize) -> Vec<(String, f64)> {
        let deg: Vec<f64> = self.degree().iter().map(|&d| d as f64).collect();
        top_nodes(self.node_ids(), &deg, n)
    }

    /// Show nodes sorted by weighted degree (mirrors `top_strength`).
    ///
    /// All `top_*` rankings sort stably, so tied nodes keep node order —
    /// deterministic, unlike Python's pandas quicksort, whose tied
    /// ordering (and thus the selection at the cutoff) is arbitrary.
    pub fn top_strength(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.strength(), n)
    }

    /// Show nodes sorted by betweenness (mirrors `top_betweenness`).
    /// Ties keep node order (stable sort).
    pub fn top_betweenness(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.betweenness(), n)
    }

    /// Show nodes sorted by closeness (mirrors `top_closeness`).
    /// Ties keep node order (stable sort); NaN (isolated nodes) sorts last.
    pub fn top_closeness(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.closeness(), n)
    }

    /// Show nodes sorted by harmonic centrality (mirrors `top_harmonic`).
    /// Ties keep node order (stable sort).
    pub fn top_harmonic(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.harmonic(), n)
    }

    /// Show nodes sorted by PageRank centrality (mirrors `top_pagerank`).
    /// Ties keep node order (stable sort).
    pub fn top_pagerank(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.pagerank(), n)
    }

    /// Show nodes sorted by eigenvector centrality (mirrors
    /// `top_eigenvector_centrality`). Ties keep node order (stable sort).
    pub fn top_eigenvector_centrality(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.eigenvector_centrality(), n)
    }

    /// Alias for [`top_eigenvector_centrality`](Self::top_eigenvector_centrality)
    /// (mirrors `top_ev`).
    pub fn top_ev(&self, n: usize) -> Vec<(String, f64)> {
        self.top_eigenvector_centrality(n)
    }

    /// Show nodes sorted by textual spanning (mirrors `top_spanning`).
    /// Ties keep node order (stable sort).
    pub fn top_spanning(&self, n: usize) -> Vec<(String, f64)> {
        top_nodes(self.node_ids(), &self.spanning(), n)
    }
}

// ---------------------------------------------------------------------------
// Cluster metrics (shared between Textnet and ProjectedTextnet)
// ---------------------------------------------------------------------------

/// One row of [`Textnet::top_cluster_nodes`] /
/// [`ProjectedTextnet::top_cluster_nodes`] output.
#[derive(Debug, Clone)]
pub struct ClusterNodes {
    /// Cluster id.
    pub cluster: usize,
    /// Top node labels, ranked by the chosen metric.
    pub nodes: Vec<String>,
    /// Cluster size.
    pub size: usize,
}

fn clusters_as_lists(membership: &[usize]) -> Vec<Vec<usize>> {
    let n_comms = membership.iter().max().map(|&m| m + 1).unwrap_or(0);
    let mut out = vec![Vec::new(); n_comms];
    for (v, &c) in membership.iter().enumerate() {
        out[c].push(v);
    }
    out
}

fn cluster_strength(g: &Graph, membership: &[usize]) -> Vec<f64> {
    let mut result = vec![f64::NAN; g.vcount()];
    for cluster in clusters_as_lists(membership) {
        let sub = g.subgraph(&cluster);
        for (i, &v) in cluster.iter().enumerate() {
            result[v] = sub.strength(i);
        }
    }
    result
}

fn cluster_local_cc(g: &Graph, membership: &[usize]) -> Vec<f64> {
    let mut result = vec![f64::NAN; g.vcount()];
    for cluster in clusters_as_lists(membership) {
        let sub = g.subgraph(&cluster);
        let ccs = metrics::transitivity_local_weighted(&sub);
        for (i, &v) in cluster.iter().enumerate() {
            result[v] = ccs[i];
        }
    }
    result
}

fn top_cluster_nodes(
    g: &Graph,
    membership: &[usize],
    metric: &[f64],
    n: usize,
) -> Vec<ClusterNodes> {
    let mut order: Vec<usize> = (0..g.vcount()).collect();
    order.sort_by(|&a, &b| rank_desc_nan_last(metric[a], metric[b]));
    let n_comms = membership.iter().max().map(|&m| m + 1).unwrap_or(0);
    let mut result: Vec<ClusterNodes> = (0..n_comms)
        .map(|c| ClusterNodes {
            cluster: c,
            nodes: Vec::new(),
            size: 0,
        })
        .collect();
    for &v in &order {
        let c = membership[v];
        result[c].size += 1;
        if result[c].nodes.len() < n {
            result[c].nodes.push(g.node_ids[v].clone());
        }
    }
    // pandas groupby only emits groups that occur; drop empty cluster ids.
    result.retain(|c| c.size > 0);
    result
}

// ---------------------------------------------------------------------------
// Free functions from network.py
// ---------------------------------------------------------------------------

/// Return the subgraph corresponding to the giant component (mirrors
/// `giant_component`). On ties, the first largest component wins, like
/// Python. For an empty graph this returns an empty graph, where Python
/// raises `ValueError` (`max()` of an empty sequence).
pub fn giant_component(g: &Graph) -> Graph {
    g.giant_component()
}

/// Bipartite centrality normalizer (mirrors the `normalizer` parameter of
/// `bipartite_rank`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalizer {
    /// HITS (Kleinberg).
    Hits,
    /// CoHITS.
    Cohits,
    /// BGRM.
    Bgrm,
    /// BiRank (He et al. 2017).
    Birank,
}

/// Tuning parameters for [`bipartite_rank`] (mirrors its Python keyword
/// arguments).
///
/// [`Default`] gives Python's defaults — `alpha = beta = 0.85`, iterate
/// until convergence, `tolerance = 1e-4` — so the common case is
/// `BipartiteRankOptions::default()`, and any subset can be overridden with
/// struct-update syntax:
///
/// ```
/// use rusty_textnets::BipartiteRankOptions;
/// let opts = BipartiteRankOptions { alpha: 0.7, ..Default::default() };
/// ```
///
/// Naming the damping factors this way removes the transposition hazard of
/// two positional `f64`s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BipartiteRankOptions {
    /// Damping factor for the primary (term) vector update.
    pub alpha: f64,
    /// Damping factor for the secondary (document) vector update.
    pub beta: f64,
    /// Maximum number of iterations. `None` iterates until both L1 errors
    /// drop below `tolerance` (Python's `max_iter = -1`); `Some(0)` returns
    /// the uniform initial vectors without iterating (Python raises
    /// `UnboundLocalError` in that case).
    pub max_iter: Option<u64>,
    /// L1 error tolerance for the convergence check.
    pub tolerance: f64,
}

impl Default for BipartiteRankOptions {
    fn default() -> Self {
        Self {
            alpha: 0.85,
            beta: 0.85,
            max_iter: None,
            tolerance: 1.0e-4,
        }
    }
}

/// Calculate centralities of nodes in the bipartite network (mirrors
/// `bipartite_rank`). Returns scores aligned with the graph's node order
/// (documents first, then terms). See [`BipartiteRankOptions`] for the
/// tuning parameters and their defaults.
///
/// The normalization matrices are computed with numpy's exact association
/// order (reciprocals first, then multiplication), so entries match
/// Python's bit for bit.
pub fn bipartite_rank(
    net: &Textnet,
    normalizer: Normalizer,
    opts: BipartiteRankOptions,
) -> Vec<f64> {
    let BipartiteRankOptions {
        alpha,
        beta,
        max_iter,
        tolerance,
    } = opts;
    let m = net.m();
    let w = &m.m;
    let nd = w.nrows();
    let np_ = w.ncols();

    let mut kd: Vec<f64> = (0..nd).map(|i| w.row(i).sum()).collect();
    let mut kp: Vec<f64> = (0..np_).map(|j| w.column(j).sum()).collect();
    for v in kd.iter_mut() {
        if *v == 0.0 {
            *v += 1.0;
        }
    }
    for v in kp.iter_mut() {
        if *v == 0.0 {
            *v += 1.0;
        }
    }

    // Python forms diagonal matrices of *reciprocals* (`np.diagflat(1/Kd)`)
    // and multiplies; mirror that arithmetic (reciprocal, then products in
    // matmul association order) rather than dividing, for bit-identical
    // entries.
    let inv_kd: Vec<f64> = kd.iter().map(|&v| 1.0 / v).collect();
    let inv_kp: Vec<f64> = kp.iter().map(|&v| 1.0 / v).collect();

    let wt = w.transpose();
    let (sp, sd): (DMatrix<f64>, DMatrix<f64>) = match normalizer {
        Normalizer::Hits => (wt.clone(), w.clone()),
        Normalizer::Cohits => {
            // Sp = W.T · Kd_ ; Sd = W · Kp_
            let mut sp = DMatrix::<f64>::zeros(np_, nd);
            for i in 0..np_ {
                for j in 0..nd {
                    sp[(i, j)] = wt[(i, j)] * inv_kd[j];
                }
            }
            let mut sd = DMatrix::<f64>::zeros(nd, np_);
            for i in 0..nd {
                for j in 0..np_ {
                    sd[(i, j)] = w[(i, j)] * inv_kp[j];
                }
            }
            (sp, sd)
        }
        Normalizer::Bgrm => {
            // Sp = (Kp_ · W.T) · Kd_ ; Sd = Sp.T
            let mut sp = DMatrix::<f64>::zeros(np_, nd);
            for i in 0..np_ {
                for j in 0..nd {
                    sp[(i, j)] = (inv_kp[i] * wt[(i, j)]) * inv_kd[j];
                }
            }
            let sd = sp.transpose();
            (sp, sd)
        }
        Normalizer::Birank => {
            // Sp = (Kp_bi · W.T) · Kd_bi ; Sd = Sp.T, with
            // K*_bi = diagflat(1 / sqrt(K*)).
            let inv_sqrt_kd: Vec<f64> = kd.iter().map(|&v| 1.0 / v.sqrt()).collect();
            let inv_sqrt_kp: Vec<f64> = kp.iter().map(|&v| 1.0 / v.sqrt()).collect();
            let mut sp = DMatrix::<f64>::zeros(np_, nd);
            for i in 0..np_ {
                for j in 0..nd {
                    sp[(i, j)] = (inv_sqrt_kp[i] * wt[(i, j)]) * inv_sqrt_kd[j];
                }
            }
            let sd = sp.transpose();
            (sp, sd)
        }
    };

    let p0 = nalgebra::DVector::<f64>::repeat(np_, 1.0 / np_ as f64);
    let d0 = nalgebra::DVector::<f64>::repeat(nd, 1.0 / nd as f64);
    let mut p_last = p0.clone();
    let mut d_last = d0.clone();

    // `None` iterates to convergence; `Some(m)` caps at `m` iterations
    // (`Some(0)` runs zero and returns the initial vectors). Mirrors
    // Python's `iter_count < max_iter or max_iter < 0`.
    let should_continue = |count: u64| max_iter.is_none_or(|m| count < m);
    let mut iter_count: u64 = 0;
    let mut continue_iter = should_continue(iter_count);
    while continue_iter {
        let mut p = alpha * (&sp * &d_last) + (1.0 - alpha) * &p0;
        let mut d = beta * (&sd * &p_last) + (1.0 - beta) * &d0;
        if normalizer == Normalizer::Hits {
            let ps = p.sum();
            let ds = d.sum();
            p /= ps;
            d /= ds;
        }
        let err_p: f64 = (&p - &p_last).abs().sum();
        let err_d: f64 = (&d - &d_last).abs().sum();
        iter_count += 1;
        if err_p < tolerance && err_d < tolerance {
            continue_iter = false;
        } else {
            continue_iter = should_continue(iter_count);
        }
        p_last = p;
        d_last = d;
    }

    let mut result: Vec<f64> = d_last.iter().copied().collect();
    result.extend(p_last.iter().copied());
    result
}

/// Calculate textual spanning of documents in a similarity matrix (mirrors
/// `textual_spanning`; Stoltz & Taylor 2019).
///
/// # Panics
///
/// Panics if `m` is not square (it must be a document similarity matrix).
pub fn textual_spanning(m: &DMatrix<f64>, alpha: f64) -> Vec<f64> {
    assert_eq!(
        m.nrows(),
        m.ncols(),
        "textual_spanning requires a square similarity matrix, got {}x{}",
        m.nrows(),
        m.ncols()
    );
    let n = m.nrows();
    let mut m = m.clone();
    m.fill_diagonal(0.0);

    // k = np.sum(m != 0, axis=1)
    let k: Vec<f64> = (0..n)
        .map(|i| m.row(i).iter().filter(|&&v| v != 0.0).count() as f64)
        .collect();
    // den = k * (m.sum(axis=1) / k ** alpha)
    let den: Vec<f64> = (0..n)
        .map(|i| k[i] * (m.row(i).sum() / k[i].powf(alpha)))
        .collect();
    // ps = m.T / den[:, np.newaxis] → ps[j, i] = m[i, j] / den[j]
    let mut ps = DMatrix::<f64>::zeros(n, n);
    for j in 0..n {
        for i in 0..n {
            ps[(j, i)] = m[(i, j)] / den[j];
        }
    }
    // eps[ps > 0] = ps[ps > 0] ** -1
    let mut eps = DMatrix::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if ps[(i, j)] > 0.0 {
                eps[(i, j)] = 1.0 / ps[(i, j)];
            }
        }
    }
    // ps2 = eps @ ps ; sp = (ps + ps2) ** 2 ; csp = sp.sum(axis=1)
    let ps2 = &eps * &ps;
    let sp = (&ps + &ps2).map(|v| v * v);
    let csp: Vec<f64> = (0..n).map(|i| sp.row(i).sum()).collect();
    // ((csp - csp.mean()) / csp.std(ddof=1)) * -1
    let mean = csp.iter().sum::<f64>() / n as f64;
    let var = csp.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n as f64 - 1.0);
    let std = var.sqrt();
    csp.iter().map(|&v| -((v - mean) / std)).collect()
}

/// Compute significance scores of edge weights (mirrors `disparity_filter`;
/// Serrano et al. 2009). Returns one alpha per edge, in `Graph::edges`
/// order.
pub fn disparity_filter(graph: &Graph) -> Vec<f64> {
    let edges = graph.edges();
    let reporter = crate::progress::reporter(crate::progress::Task::Backbone, edges.len());
    edges
        .iter()
        .enumerate()
        .map(|(i, &(s, t, w))| {
            let sig = edge_significance(graph, s, t, w);
            if let Some(r) = &reporter {
                r.advance(i + 1);
            }
            sig
        })
        .collect()
}

/// Mirrors `_edge_significance`.
fn edge_significance(g: &Graph, source: usize, target: usize, weight: f64) -> f64 {
    let degree_t = g.degree(target) as f64;
    let degree_s = g.degree(source) as f64;
    let sum_weights_s = g.strength(source);
    let norm_weight_s = weight / sum_weights_s;
    let sum_weights_t = g.strength(target);
    let norm_weight_t = weight / sum_weights_t;
    let integral_s = disparity_filter_integral(norm_weight_s, degree_s);
    let integral_t = disparity_filter_integral(norm_weight_t, degree_t);
    (1.0 - (degree_s - 1.0) * integral_s).min(1.0 - (degree_t - 1.0) * integral_t)
}

/// Closed form of `quad(integrand, 0, norm_weight, args=(degree))` where
/// `integrand = (1 - x) ** (degree - 2)`:
///
/// ∫₀ʷ (1-x)^(d-2) dx = (1 - (1-w)^(d-1)) / (d-1)   for d ≠ 1.
///
/// Evaluated as `-expm1((d-1)·ln1p(-w)) / (d-1)`, which avoids the
/// catastrophic cancellation of `1 - (1-w)^(d-1)` when `w` is tiny (the
/// disparity filter's main regime: weak edges on high-degree hubs).
fn disparity_filter_integral(norm_weight: f64, degree: f64) -> f64 {
    let exponent = degree - 1.0;
    if exponent.abs() < 1e-12 {
        // d = 1: the prefactor (degree - 1) is zero, so the value is unused;
        // return 0 to avoid NaN from 0 * inf.
        return 0.0;
    }
    // (1-w)^(d-1) = exp((d-1)·ln(1-w)); 1 - that = -expm1(...). For w = 1
    // this yields ln1p(-1) = -inf → expm1(-inf) = -1 → 1/(d-1), the exact
    // integral value.
    -f64::exp_m1(exponent * f64::ln_1p(-norm_weight)) / exponent
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{TidyRow, TidyText};

    fn tidy(rows: &[(&str, &str, f64)]) -> TidyText {
        TidyText {
            rows: rows
                .iter()
                .map(|&(label, term, term_weight)| TidyRow {
                    label: label.to_string(),
                    term: term.to_string(),
                    n: 1,
                    term_weight,
                })
                .collect(),
        }
    }

    /// Complete 2×2 bipartite textnet: docs [d1, d2] × terms [t1, t2].
    fn two_by_two(opts: TextnetOptions) -> Textnet {
        let tt = tidy(&[
            ("d1", "t1", 0.5),
            ("d1", "t2", 0.4),
            ("d2", "t1", 0.3),
            ("d2", "t2", 0.2),
        ]);
        Textnet::new(
            &tt,
            TextnetOptions {
                min_docs: Some(1),
                ..opts
            },
        )
        .expect("2x2 textnet")
    }

    #[test]
    fn duplicate_rows_first_wins() {
        // pandas groupby(["label", "term"]).first() keeps the first weight.
        // (The term count is per row — the duplicate counts toward
        // max_docs, like Python — so "apple" has 4 rows and needs 4 unique
        // labels to stay within the default max_docs.)
        let tt = tidy(&[
            ("d1", "apple", 5.0),
            ("d1", "apple", 9.0),
            ("d2", "apple", 1.0),
            ("d3", "apple", 2.0),
            ("d4", "pear", 7.0),
        ]);
        let m = matrix_from_tidy_text(&tt, 1, None).expect("matrix");
        assert_eq!(m.doc_labels, vec!["d1", "d2", "d3", "d4"]);
        assert_eq!(m.term_labels, vec!["apple", "pear"]);
        assert_eq!(m.m[(0, 0)], 5.0, "first duplicate weight wins");
        assert_eq!(m.m[(1, 0)], 1.0);
        assert_eq!(m.m[(2, 0)], 2.0);
        assert_eq!(m.m[(3, 0)], 0.0, "absent cell filled with 0");
        assert_eq!(m.m[(3, 1)], 7.0);
    }

    #[test]
    fn doc_attrs_round_trip_with_json_values() {
        let mut tags: HashMap<String, AttrValue> = HashMap::new();
        tags.insert(
            "d1".to_string(),
            AttrValue::Json(serde_json::json!(["a", "b"])),
        );
        tags.insert("d2".to_string(), AttrValue::Str("plain".to_string()));
        let mut doc_attrs: DocAttrs = HashMap::new();
        doc_attrs.insert("tags".to_string(), tags);
        let net = two_by_two(TextnetOptions {
            doc_attrs: Some(doc_attrs.clone()),
            ..TextnetOptions::default()
        });
        let path = std::env::temp_dir().join(format!(
            "rusty_textnets_doc_attrs_{}.db",
            std::process::id()
        ));
        net.save(&path).expect("save");
        let loaded = Textnet::load(&path);
        std::fs::remove_file(&path).ok();
        let loaded = loaded.expect("load");
        // The list-valued attribute survives the SQLite round trip intact.
        assert_eq!(loaded.doc_attrs, Some(doc_attrs));
        assert_eq!(loaded.matrix.doc_labels, net.matrix.doc_labels);
        assert_eq!(loaded.matrix.term_labels, net.matrix.term_labels);
        assert_eq!(loaded.matrix.m, net.matrix.m);
    }

    #[test]
    fn cluster_membership_validation_and_empty_cluster_omission() {
        let net = two_by_two(TextnetOptions::default());
        assert!(matches!(
            net.set_clusters(vec![0, 1]),
            Err(NetworkError::MembershipLength { got: 2, expected: 4 })
        ));
        assert!(matches!(
            net.set_clusters(vec![0, 0, 4, 0]),
            Err(NetworkError::MembershipLabel { label: 4, expected: 4 })
        ));
        // Valid membership with a gap: cluster 1 is empty and omitted.
        net.set_clusters(vec![0, 0, 2, 2]).expect("set_clusters");
        let top = net.top_cluster_nodes(10);
        assert_eq!(top.len(), 2);
        assert_eq!((top[0].cluster, top[0].size), (0, 2));
        assert_eq!((top[1].cluster, top[1].size), (2, 2));
        // Caller-supplied metric: length is validated, ranking is honored.
        assert!(matches!(
            net.top_cluster_nodes_by(5, &[1.0]),
            Err(NetworkError::MetricLength { got: 1, expected: 4 })
        ));
        let by = net
            .top_cluster_nodes_by(1, &[3.0, 4.0, 2.0, 1.0])
            .expect("top_cluster_nodes_by");
        assert_eq!(by[0].nodes, vec!["d2".to_string()]);
        assert_eq!(by[1].nodes, vec!["t1".to_string()]);
    }

    #[test]
    fn bipartite_rank_zero_iterations_returns_initial_vectors() {
        // Python raises UnboundLocalError for max_iter=0; we return the
        // uniform starting vectors.
        let net = two_by_two(TextnetOptions::default());
        let r = bipartite_rank(
            &net,
            Normalizer::Birank,
            BipartiteRankOptions {
                max_iter: Some(0),
                ..Default::default()
            },
        );
        assert_eq!(r, vec![0.5, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn bipartite_cc_complete_bipartite_and_deterministic() {
        let net = two_by_two(TextnetOptions::default());
        let cc = net.bipartite_cc();
        assert_eq!(cc.len(), 4);
        for v in &cc {
            assert!((v - 1.0).abs() < 1e-12, "cc = {cc:?}");
        }
        // Fixed accumulation order → bit-identical repeat runs.
        assert_eq!(cc, net.bipartite_cc());
    }

    #[test]
    fn ranks_and_matrix_are_cached() {
        let net = two_by_two(TextnetOptions {
            connected: true,
            ..TextnetOptions::default()
        });
        assert_eq!(net.m().m, net.m().m);
        assert_eq!(net.hits(), net.hits());
        assert_eq!(net.cohits(), net.cohits());
        assert_eq!(net.birank(), net.birank());
    }

    #[test]
    #[should_panic(expected = "square")]
    fn textual_spanning_rejects_non_square() {
        let m = DMatrix::<f64>::zeros(2, 3);
        let _ = textual_spanning(&m, 1.0);
    }

    #[test]
    fn disparity_integral_closed_form() {
        // d = 2: the integrand is 1, so the integral is w.
        assert!((disparity_filter_integral(0.3, 2.0) - 0.3).abs() < 1e-15);
        // w = 1: the full integral is exactly 1 / (d - 1).
        assert_eq!(disparity_filter_integral(1.0, 5.0), 0.25);
        // d = 1: prefactor is zero; the value must be finite.
        assert_eq!(disparity_filter_integral(1.0, 1.0), 0.0);
        // Tiny w on a high-degree hub: integral ≈ w without cancellation.
        let w = 1e-12;
        let v = disparity_filter_integral(w, 101.0);
        assert!((v / w - 1.0).abs() < 1e-9, "v = {v:e}");
    }
}
