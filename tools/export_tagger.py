"""Export the en_core_web_sm tok2vec + tagger weights and supporting tables
for the Rust port.

Outputs (in data/):
- tagger_weights.bin   — raw little-endian f32 blob of all parameters
- tagger_manifest.json — layer shapes/offsets, hashembed seeds/columns,
                         feature attrs, tagger labels
- attribute_ruler.json — TAG(+context) → POS/MORPH mapping patterns
- lexeme_norm.json     — lexeme norm exceptions table
- tokenizer_norms.json — NORM values for tokenizer special-case pieces
- hash_vectors.json    — murmur test vectors (string→hash64, id→hash128)
- tagger_golden.json   — per-token text/norm/features/tag/pos/morph/lemma
                         for validation texts
"""
import json
import struct

import numpy as np
import spacy
from spacy.attrs import ORTH, NORM

nlp = spacy.load("en_core_web_sm", exclude=["ner", "textcat"])
out_dir = "D:/Projects/RustyTextnets/data"

# ---------------------------------------------------------------------------
# 1. Weights
# ---------------------------------------------------------------------------
t2v = nlp.get_pipe("tok2vec").model
tagger = nlp.get_pipe("tagger").model


def find_layers(m, name, out):
    if m.name == name:
        out.append(m)
    for c in m.layers:
        find_layers(c, name, out)


blob = bytearray()
manifest = {"params": []}


def add_param(name, arr):
    arr = np.ascontiguousarray(arr, dtype="float32")
    manifest["params"].append({
        "name": name,
        "shape": list(arr.shape),
        "offset": len(blob),
        "len": arr.size,
    })
    blob.extend(arr.tobytes())


# Hash embedding tables (order = model tree order)
hashembeds = []
find_layers(t2v, "hashembed", hashembeds)
embed_info = []
for i, h in enumerate(hashembeds):
    E = h.get_param("E")
    add_param(f"embed_{i}_E", E)
    embed_info.append({
        "seed": int(h.attrs["seed"]),
        "column": int(h.attrs["column"]),
        "rows": int(E.shape[0]),
        "width": int(E.shape[1]),
    })
manifest["embeds"] = embed_info

# Feature attrs (columns of the extracted feature matrix)
extractors = []
find_layers(t2v, "extract_features", extractors)
manifest["feature_attrs"] = [str(a) for a in extractors[0].attrs["columns"]]

# Maxout + layernorm layers, in order: first the projection (nI=576), then 4 CNN blocks
maxouts = []
find_layers(t2v, "maxout", maxouts)
lns = []
find_layers(t2v, "layernorm", lns)
for i, m in enumerate(maxouts):
    add_param(f"maxout_{i}_W", m.get_param("W"))
    add_param(f"maxout_{i}_b", m.get_param("b"))
    manifest["params"][-2]["nO"] = int(m.get_dim("nO"))
    manifest["params"][-2]["nP"] = int(m.get_dim("nP"))
    manifest["params"][-2]["nI"] = int(m.get_dim("nI"))
for i, ln in enumerate(lns):
    add_param(f"ln_{i}_G", ln.get_param("G"))
    add_param(f"ln_{i}_b", ln.get_param("b"))

# Tagger softmax
sms = []
find_layers(tagger, "softmax", sms)
add_param("tagger_W", sms[0].get_param("W"))
add_param("tagger_b", sms[0].get_param("b"))
manifest["tagger_labels"] = list(nlp.get_pipe("tagger").labels)

with open(f"{out_dir}/tagger_weights.bin", "wb") as f:
    f.write(bytes(blob))
json.dump(manifest, open(f"{out_dir}/tagger_manifest.json", "w", encoding="utf-8"))
print(f"weights: {len(blob)} bytes, {len(manifest['params'])} params")
print("feature attrs:", manifest["feature_attrs"])
print("embeds:", embed_info)

# ---------------------------------------------------------------------------
# 2. Attribute ruler patterns
# ---------------------------------------------------------------------------
ar = nlp.get_pipe("attribute_ruler")
json.dump(ar.patterns, open(f"{out_dir}/attribute_ruler.json", "w", encoding="utf-8"),
          ensure_ascii=False, default=str)
print("attribute_ruler patterns:", len(ar.patterns))

# ---------------------------------------------------------------------------
# 3. Norm tables
# ---------------------------------------------------------------------------
norm_tables = {}
for tname in ("lexeme_norm",):
    if nlp.vocab.lookups.has_table(tname):
        norm_tables[tname] = dict(nlp.vocab.lookups.get_table(tname))
json.dump(norm_tables.get("lexeme_norm", {}),
          open(f"{out_dir}/lexeme_norm.json", "w", encoding="utf-8"), ensure_ascii=False)
print("lexeme_norm entries:", len(norm_tables.get("lexeme_norm", {})))

# Tokenizer special-case NORMs: orth -> [norm per piece]
tok_norms = {}
for k, v in nlp.tokenizer.rules.items():
    norms = []
    has_norm = False
    for d in v:
        orth = d[ORTH]
        if NORM in d:
            norms.append(d[NORM])
            has_norm = True
        else:
            norms.append(None)
    if has_norm:
        tok_norms[k] = norms
json.dump(tok_norms, open(f"{out_dir}/tokenizer_norms.json", "w", encoding="utf-8"),
          ensure_ascii=False)
print("special cases with NORM overrides:", len(tok_norms))

# ---------------------------------------------------------------------------
# 4. Hash test vectors
# ---------------------------------------------------------------------------
from spacy.strings import get_string_id
from thinc.api import NumpyOps
ops = NumpyOps()

strings = ["moon", "Moon", "the", "3:56", "don't", "'s", "café", "東京",
           "a", "", "xx", "supercalifragilistic", ":-)", "n't"]
str_vectors = {s: int(get_string_id(s)) for s in strings if s}

ids = np.array([get_string_id(s) for s in strings if s], dtype="uint64")
hashed = {}
for seed in [0, 1, 2, 3, 4, 5]:
    h = ops.hash(ids, seed)  # (n, 4) uint32
    hashed[str(seed)] = [[int(x) for x in row] for row in h]
json.dump({"string_ids": str_vectors,
           "ids": [int(i) for i in ids],
           "hash128": hashed},
          open(f"{out_dir}/hash_vectors.json", "w", encoding="utf-8"))
print("hash vectors written")

# ---------------------------------------------------------------------------
# 5. Golden per-token tagger outputs for validation
# ---------------------------------------------------------------------------
texts = [t["text"] for t in json.load(open(
    "D:/Projects/RustyTextnets/tests/tokenizer_fuzz.json", encoding="utf-8"))]
from textwrap import shorten
import importlib.metadata as _md
_orig = _md.version
_md.version = lambda n: "0.10.4" if n == "textnets" else _orig(n)
from spacy.attrs import NORM as NORM_A, PREFIX, SUFFIX, SHAPE

golden = []
moon = [
    "3:56 am: Man Steps On to the Moon",
    "Men Walk on Moon -- Astronauts Land on Plain, Collect Rocks, Plant Flag",
    "Man Walks on Moon",
    'Armstrong and Aldrich "Take One Small Step for Man" on the Moon',
    "The Eagle Has Landed -- Two Men Walk on the Moon",
    "Giant Leap for Mankind -- Armstrong Takes 1st Step on Moon",
    "Walk on Moon -- That's One Small Step for Man, One Giant Leap for Mankind",
]
attr_cols = [a for a in manifest["feature_attrs"]]
from spacy import attrs as A
col_ids = [getattr(A, a) for a in attr_cols]
for text in moon + texts:
    doc = nlp(" ".join(text.split()))
    feats = doc.to_array(col_ids)
    golden.append({
        "text": " ".join(text.split()),
        "tokens": [t.text for t in doc],
        "norms": [t.norm_ for t in doc],
        "features": [[int(x) for x in row] for row in feats],
        "tags": [t.tag_ for t in doc],
        "pos": [t.pos_ for t in doc],
        "morph": [str(t.morph) for t in doc],
        "lemmas": [t.lemma_ for t in doc],
    })
json.dump(golden, open("D:/Projects/RustyTextnets/tests/tagger_golden.json", "w",
                       encoding="utf-8"), ensure_ascii=False)
print("golden cases:", len(golden))
