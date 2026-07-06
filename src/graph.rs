//! A weighted undirected graph, replacing `igraph.Graph`.
//!
//! Nodes carry a string `id`, a type (`"doc"` / `"term"`), and typed
//! attributes. Edge order matches igraph's for graphs built via
//! `Graph.Biadjacency` (row-major over the biadjacency matrix).
//! Self-loops are not supported (the library never creates any).

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use indexmap::IndexMap;

use crate::network::NodeType;

/// A node-attribute value: any JSON value a document attribute can
/// round-trip through save files as. Scalars get typed GraphML columns;
/// arbitrary JSON (lists, objects) is preserved verbatim and exported as a
/// JSON string.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(untagged)]
pub enum AttrValue {
    /// A missing value (JSON `null`).
    Null,
    /// A boolean.
    Bool(bool),
    /// An integer.
    Int(i64),
    /// A floating-point number.
    Float(f64),
    /// A string.
    Str(String),
    /// Any other JSON value (list or object), preserved as-is so that
    /// save files written by Python textnets (where `doc_attrs` values can
    /// be arbitrary JSON) round-trip losslessly.
    Json(serde_json::Value),
}

impl AttrValue {
    /// Is this the missing value?
    pub fn is_null(&self) -> bool {
        matches!(self, AttrValue::Null)
    }
}

impl std::fmt::Display for AttrValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AttrValue::Null => Ok(()),
            AttrValue::Bool(b) => write!(f, "{b}"),
            AttrValue::Int(i) => write!(f, "{i}"),
            AttrValue::Float(x) => write!(f, "{x}"),
            AttrValue::Str(s) => f.write_str(s),
            AttrValue::Json(v) => f.write_str(&v.to_string()),
        }
    }
}

/// A weighted undirected graph.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    /// Node labels (the `id` vertex attribute), in insertion order.
    pub node_ids: Vec<String>,
    /// Node types, parallel to `node_ids`.
    pub node_types: Vec<NodeType>,
    /// Additional node attributes (name → values), parallel to `node_ids`.
    pub node_attrs: HashMap<String, Vec<AttrValue>>,
    /// Adjacency: neighbor → edge weight, insertion-ordered.
    adj: Vec<IndexMap<usize, f64>>,
    /// Snapshot of the `tuning_parameter` taken when the graph was built,
    /// mirroring Python's `cost` edge attribute (which is baked in at graph
    /// construction / projection time, not at metric-call time). `None`
    /// means "no snapshot" — consumers fall back to the current global
    /// parameter.
    tuning: Option<f64>,
}

impl Graph {
    /// Create an empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty graph with reserved capacity.
    pub fn with_capacity(n: usize) -> Self {
        let mut g = Self::new();
        g.node_ids.reserve(n);
        g.node_types.reserve(n);
        g.adj.reserve(n);
        g
    }

    /// Add a node, returning its index.
    pub fn add_node(&mut self, id: impl Into<String>, node_type: NodeType) -> usize {
        let idx = self.node_ids.len();
        self.node_ids.push(id.into());
        self.node_types.push(node_type);
        self.adj.push(IndexMap::new());
        idx
    }

    /// Set the `tuning_parameter` snapshot used for `cost` computations
    /// (mirrors Python baking `cost = 1/w^tuning` into edge attributes at
    /// graph-construction time).
    pub(crate) fn set_tuning(&mut self, tuning: f64) {
        self.tuning = Some(tuning);
    }

    /// The `tuning_parameter` in effect for this graph's cost weights: the
    /// snapshot taken at construction if one exists, else the current
    /// global parameter.
    pub fn cost_tuning(&self) -> f64 {
        self.tuning
            .unwrap_or_else(|| crate::config::params().tuning_parameter)
    }

    /// Add (or overwrite) an undirected weighted edge.
    ///
    /// # Panics
    ///
    /// Panics on out-of-range indices, self-loops (`a == b`), or an invalid
    /// weight (NaN, infinite, or negative — igraph likewise rejects
    /// negative weights for the metrics this graph feeds). Zero weights are
    /// allowed; their `cost` is +∞, matching numpy's `1/0.0`.
    pub fn add_edge(&mut self, a: usize, b: usize, weight: f64) {
        assert!(
            a < self.adj.len() && b < self.adj.len(),
            "node index out of range ({a}, {b}) for graph with {} nodes",
            self.adj.len()
        );
        assert_ne!(a, b, "self-loops are not supported");
        assert!(
            weight.is_finite() && weight >= 0.0,
            "edge weight must be finite and non-negative, got {weight}"
        );
        self.adj[a].insert(b, weight);
        self.adj[b].insert(a, weight);
    }

    /// Remove an undirected edge.
    pub fn remove_edge(&mut self, a: usize, b: usize) {
        if a < self.adj.len() {
            self.adj[a].shift_remove(&b);
        }
        if b < self.adj.len() {
            self.adj[b].shift_remove(&a);
        }
    }

    /// Number of nodes.
    pub fn vcount(&self) -> usize {
        self.node_ids.len()
    }

    /// Number of edges.
    pub fn ecount(&self) -> usize {
        self.adj.iter().map(IndexMap::len).sum::<usize>() / 2
    }

    /// Unweighted degree of node `v`.
    pub fn degree(&self, v: usize) -> usize {
        self.adj[v].len()
    }

    /// Weighted degree (strength) of node `v`.
    pub fn strength(&self, v: usize) -> f64 {
        self.adj[v].values().sum()
    }

    /// Neighbors of node `v`.
    pub fn neighbors(&self, v: usize) -> impl Iterator<Item = usize> + '_ {
        self.adj[v].keys().copied()
    }

    /// Neighbors of node `v` with edge weights.
    pub fn neighbors_weighted(&self, v: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.adj[v].iter().map(|(&n, &w)| (n, w))
    }

    /// Weight of edge (a, b), if present.
    pub fn edge_weight(&self, a: usize, b: usize) -> Option<f64> {
        self.adj[a].get(&b).copied()
    }

    /// All edges as (source, target, weight) with source < target, ordered by
    /// (source, insertion order of the neighbor).
    pub fn edges(&self) -> Vec<(usize, usize, f64)> {
        let mut result = Vec::with_capacity(self.ecount());
        for (a, nbrs) in self.adj.iter().enumerate() {
            for (&b, &w) in nbrs {
                if a < b {
                    result.push((a, b, w));
                }
            }
        }
        result
    }

    /// Is the graph connected? (Trivially true for the empty graph.)
    pub fn is_connected(&self) -> bool {
        if self.vcount() == 0 {
            return true;
        }
        let mut visited = vec![false; self.vcount()];
        let mut stack = vec![0];
        visited[0] = true;
        let mut count = 1;
        while let Some(v) = stack.pop() {
            for n in self.neighbors(v) {
                if !visited[n] {
                    visited[n] = true;
                    count += 1;
                    stack.push(n);
                }
            }
        }
        count == self.vcount()
    }

    /// Connected components, ordered by smallest contained node index
    /// (mirrors igraph's component ordering).
    pub fn components(&self) -> Vec<Vec<usize>> {
        let mut visited = vec![false; self.vcount()];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for start in 0..self.vcount() {
            if visited[start] {
                continue;
            }
            let mut comp = Vec::new();
            let mut stack = vec![start];
            visited[start] = true;
            while let Some(v) = stack.pop() {
                comp.push(v);
                for n in self.neighbors(v) {
                    if !visited[n] {
                        visited[n] = true;
                        stack.push(n);
                    }
                }
            }
            comp.sort_unstable();
            comps.push(comp);
        }
        comps
    }

    /// The subgraph of the largest connected component. Mirrors
    /// `giant_component` in `network.py`: on ties, the *first* largest
    /// component wins (`list.index(max)` semantics).
    pub fn giant_component(&self) -> Graph {
        let comps = self.components();
        let max_size = comps.iter().map(Vec::len).max().unwrap_or(0);
        let giant = comps
            .iter()
            .find(|c| c.len() == max_size)
            .cloned()
            .unwrap_or_default();
        self.subgraph(&giant)
    }

    /// Extract the subgraph induced by the given node indices (order
    /// preserved, like igraph's `subgraph`).
    pub fn subgraph(&self, nodes: &[usize]) -> Graph {
        let mut node_map: HashMap<usize, usize> = HashMap::new();
        let mut g = Graph::with_capacity(nodes.len());
        g.tuning = self.tuning;
        for &old_idx in nodes {
            let new_idx = g.add_node(self.node_ids[old_idx].clone(), self.node_types[old_idx]);
            node_map.insert(old_idx, new_idx);
        }
        for (name, values) in &self.node_attrs {
            let new_values: Vec<AttrValue> = nodes
                .iter()
                .map(|&old| values.get(old).cloned().unwrap_or(AttrValue::Null))
                .collect();
            g.node_attrs.insert(name.clone(), new_values);
        }
        for &old_a in nodes {
            for (&old_b, &w) in &self.adj[old_a] {
                if old_a < old_b {
                    if let (Some(&na), Some(&nb)) = (node_map.get(&old_a), node_map.get(&old_b)) {
                        g.add_edge(na, nb, w);
                    }
                }
            }
        }
        g
    }

    /// Summary string (mirrors `igraph.Graph.summary()`).
    pub fn summary(&self) -> String {
        let attrs = "+ attr: id (v), type (v), cost (e), weight (e)";
        format!(
            "IGRAPH U-W- {} {} -- \n{}",
            self.vcount(),
            self.ecount(),
            attrs
        )
    }

    /// Write the graph in GraphML format (igraph-compatible), used by
    /// `save_graph`. Node attributes are exported alongside `id` and
    /// `type`; each attribute's GraphML type is inferred from its values.
    /// The `cost` column uses the tuning parameter snapshotted at graph
    /// construction (see [`cost_tuning`](Self::cost_tuning)), like Python's
    /// stored `cost` edge attribute.
    ///
    /// # Errors
    ///
    /// Returns any I/O error from writing the file.
    pub fn write_graphml(&self, target: impl AsRef<Path>) -> std::io::Result<()> {
        let tuning = self.cost_tuning();
        let mut f = std::io::BufWriter::new(std::fs::File::create(target)?);
        writeln!(f, r#"<?xml version="1.0" encoding="UTF-8"?>"#)?;
        writeln!(
            f,
            r#"<graphml xmlns="http://graphml.graphdrawing.org/xmlns" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd">"#
        )?;
        writeln!(
            f,
            r#"  <key id="v_id" for="node" attr.name="id" attr.type="string"/>"#
        )?;
        writeln!(
            f,
            r#"  <key id="v_type" for="node" attr.name="type" attr.type="string"/>"#
        )?;
        // Extra node attributes, in sorted order for a stable output.
        let mut attr_names: Vec<&String> = self.node_attrs.keys().collect();
        attr_names.sort();
        for (i, name) in attr_names.iter().enumerate() {
            let ty = graphml_type(&self.node_attrs[name.as_str()]);
            writeln!(
                f,
                r#"  <key id="v_a{i}" for="node" attr.name="{}" attr.type="{ty}"/>"#,
                xml_escape(name)
            )?;
        }
        writeln!(
            f,
            r#"  <key id="e_weight" for="edge" attr.name="weight" attr.type="double"/>"#
        )?;
        writeln!(
            f,
            r#"  <key id="e_cost" for="edge" attr.name="cost" attr.type="double"/>"#
        )?;
        writeln!(f, r#"  <graph id="G" edgedefault="undirected">"#)?;
        for (i, id) in self.node_ids.iter().enumerate() {
            writeln!(f, r#"    <node id="n{i}">"#)?;
            writeln!(f, r#"      <data key="v_id">{}</data>"#, xml_escape(id))?;
            writeln!(
                f,
                r#"      <data key="v_type">{}</data>"#,
                self.node_types[i].as_str()
            )?;
            for (a, name) in attr_names.iter().enumerate() {
                if let Some(value) = self.node_attrs[name.as_str()].get(i) {
                    if !value.is_null() {
                        let text = match value {
                            AttrValue::Float(x) => xsd_double(*x),
                            other => other.to_string(),
                        };
                        writeln!(
                            f,
                            r#"      <data key="v_a{a}">{}</data>"#,
                            xml_escape(&text)
                        )?;
                    }
                }
            }
            writeln!(f, r#"    </node>"#)?;
        }
        for (a, b, w) in self.edges() {
            writeln!(f, r#"    <edge source="n{a}" target="n{b}">"#)?;
            writeln!(f, r#"      <data key="e_weight">{}</data>"#, xsd_double(w))?;
            writeln!(
                f,
                r#"      <data key="e_cost">{}</data>"#,
                xsd_double(1.0 / w.powf(tuning))
            )?;
            writeln!(f, r#"    </edge>"#)?;
        }
        writeln!(f, r#"  </graph>"#)?;
        writeln!(f, r#"</graphml>"#)?;
        f.flush()
    }
}

/// Format an `f64` in the `xsd:double` lexical space: Rust's `Display`
/// covers finite values, but the non-finite spellings differ (`inf` vs
/// `INF`).
fn xsd_double(v: f64) -> String {
    if v.is_nan() {
        "NaN".to_string()
    } else if v == f64::INFINITY {
        "INF".to_string()
    } else if v == f64::NEG_INFINITY {
        "-INF".to_string()
    } else {
        v.to_string()
    }
}

/// The narrowest GraphML attribute type covering all present values.
fn graphml_type(values: &[AttrValue]) -> &'static str {
    let mut ty = None;
    for v in values {
        let this = match v {
            AttrValue::Null => continue,
            AttrValue::Bool(_) => "boolean",
            AttrValue::Int(_) => "long",
            AttrValue::Float(_) => "double",
            AttrValue::Str(_) | AttrValue::Json(_) => "string",
        };
        ty = match (ty, this) {
            (None, t) => Some(t),
            (Some(a), b) if a == b => Some(a),
            (Some("long"), "double") | (Some("double"), "long") => Some("double"),
            _ => Some("string"),
        };
    }
    ty.unwrap_or("string")
}

/// Escape a string for XML content/attribute position. C0 control
/// characters other than tab/newline/carriage-return are illegal in XML
/// 1.0 even as character references, so they are stripped.
fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\t' | '\n' | '\r' => out.push(c),
            c if (c as u32) < 0x20 => {} // illegal in XML 1.0: strip
            c => out.push(c),
        }
    }
    out
}
