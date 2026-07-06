"""Capture golden outputs from Python textnets for Rust validation.

All outputs are deterministic (no RNG-dependent cluster memberships except
via explicitly-set fixed memberships).
"""
import importlib.metadata as _md
_orig = _md.version
_md.version = lambda name: "0.10.4" if name == "textnets" else _orig(name)

import matplotlib
matplotlib.use("Agg")
import sys
sys.path.insert(0, "D:/Projects/RustyTextnets/textnets-reference")

import json
import numpy as np
import pandas as pd
import textnets as tn
from textnets import examples
from textnets.network import bipartite_rank, disparity_filter, textual_spanning

golden = {}

c = tn.Corpus(examples.moon_landing)

# --- tokenizer-level golden: spaCy tokens + flags per doc -------------------
tok_docs = {}
for label, doc in c.nlp.items():
    tok_docs[label] = [
        {
            "text": t.text,
            "lemma": t.lemma_,
            "pos": t.pos_,
            "is_stop": bool(t.is_stop),
            "like_num": bool(t.like_num),
            "is_punct": bool(t.is_punct),
            "is_bracket": bool(t.is_bracket),
            "is_quote": bool(t.is_quote),
            "like_url": bool(t.like_url),
            "like_email": bool(t.like_email),
        }
        for t in doc
    ]
golden["spacy_tokens"] = tok_docs

# --- tidy text golden -------------------------------------------------------
def tt_rows(tt):
    df = tt._df.reset_index()
    return [
        {"label": r["label"], "term": r["term"], "n": int(r["n"]),
         "term_weight": float(r["term_weight"])}
        for _, r in df.iterrows()
    ]

tok = c.tokenized()
golden["tokenized"] = tt_rows(tok)
golden["tokenized_sum_n"] = int(tok.sum().n)

ng = c.ngrams(3)
golden["ngrams3"] = tt_rows(ng)
golden["ngrams3_sum_n"] = int(ng.sum().n)

np_ = c.noun_phrases()
golden["noun_phrases_sum_n"] = int(np_.sum().n)
golden["noun_phrases"] = tt_rows(np_)

nsl = c.tokenized(sublinear=False)
golden["tokenized_sublinear_false"] = tt_rows(nsl)

# --- graph layer: driven from the tokenized tidy text -----------------------
def graph_dump(g):
    return {
        "node_ids": list(g.vs["id"]),
        "node_types": list(g.vs["type"]) if "type" in g.vertex_attributes() else None,
        "edges": [
            {"s": g.vs[e.source]["id"], "t": g.vs[e.target]["id"],
             "weight": float(e["weight"]),
             "cost": float(e["cost"]) if "cost" in g.edge_attributes() else None}
            for e in g.es
        ],
    }

# min_docs=1 keeps everything; deterministic
net = tn.Textnet(tok, min_docs=1)
golden["textnet_min1"] = graph_dump(net.graph)

net2 = tn.Textnet(tok)  # min_docs=2 default
golden["textnet_min2"] = graph_dump(net2.graph)

netc = tn.Textnet(tok, min_docs=1, connected=True)
golden["textnet_min1_connected"] = graph_dump(netc.graph)

netw = tn.Textnet(tok, min_docs=1, remove_weak_edges=True)
golden["textnet_min1_weak_removed"] = graph_dump(netw.graph)

# projections
docs_proj = net.project(node_type=tn.DOC)
terms_proj = net.project(node_type=tn.TERM)
golden["doc_projection"] = graph_dump(docs_proj.graph)
golden["term_projection"] = graph_dump(terms_proj.graph)

# centralities on doc projection
golden["doc_betweenness"] = {k: float(v) for k, v in docs_proj.betweenness.items()}
golden["doc_closeness"] = {k: float(v) for k, v in docs_proj.closeness.items()}
golden["doc_harmonic"] = {k: float(v) for k, v in docs_proj.harmonic.items()}
golden["doc_eigenvector"] = {k: float(v) for k, v in docs_proj.eigenvector_centrality.items()}
golden["doc_pagerank"] = {k: float(v) for k, v in docs_proj.pagerank.items()}
golden["doc_spanning"] = {k: float(v) for k, v in docs_proj.spanning.items()}
golden["doc_degree"] = {k: int(v) for k, v in docs_proj.degree.items()}
golden["doc_strength"] = {k: float(v) for k, v in docs_proj.strength.items()}

golden["term_betweenness"] = {k: float(v) for k, v in terms_proj.betweenness.items()}
golden["term_pagerank"] = {k: float(v) for k, v in terms_proj.pagerank.items()}

# bipartite ranks
for norm in ["HITS", "CoHITS", "BGRM", "BiRank"]:
    r = bipartite_rank(net, normalizer=norm)
    golden[f"bipartite_{norm}"] = {k: float(v) for k, v in r.items()}

golden["bipartite_cc"] = {k: float(v) for k, v in net.bipartite_cc.items()}

# disparity filter alphas on term projection (order = igraph edge order)
alphas = list(disparity_filter(terms_proj.graph))
golden["term_disparity_alphas"] = [
    {"s": terms_proj.graph.vs[e.source]["id"], "t": terms_proj.graph.vs[e.target]["id"],
     "alpha": float(a)}
    for e, a in zip(terms_proj.graph.es, alphas)
]

# modularity + cluster metrics with FIXED membership on doc projection
n_docs = docs_proj.graph.vcount()
fixed_membership = [i % 2 for i in range(n_docs)]
docs_proj.clusters = fixed_membership
golden["doc_fixed_membership"] = fixed_membership
golden["doc_modularity_fixed"] = float(docs_proj.modularity)
golden["doc_cluster_strength_fixed"] = {
    k: (None if pd.isna(v) else float(v)) for k, v in docs_proj.cluster_strength.items()
}
golden["doc_cluster_local_cc_fixed"] = {
    k: (None if pd.isna(v) else float(v)) for k, v in docs_proj.cluster_local_cc.items()
}

# alpha_cut on term projection
cut = terms_proj.alpha_cut(0.5)
golden["term_alpha_cut_05"] = graph_dump(cut.graph)

# noun-phrase-driven textnet (default params like the tests)
np_net = tn.Textnet(np_)
golden["np_textnet"] = graph_dump(np_net.graph)
np_docs = np_net.project(node_type=tn.DOC)
golden["np_doc_projection"] = graph_dump(np_docs.graph)
# test_textnet_matrix: crossprod
crossprod = (np_net.m @ np_net.m.T)
np.fill_diagonal(crossprod.values, 0)
golden["np_crossprod"] = {
    "index": list(crossprod.index),
    "values": [[float(x) for x in row] for row in crossprod.values],
}

with open("D:/Projects/RustyTextnets/tests/golden.json", "w", encoding="utf-8") as f:
    json.dump(golden, f, ensure_ascii=False, indent=1)

print("golden.json written")
print("keys:", list(golden.keys()))
