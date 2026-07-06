"""Export the en_core_web_sm dependency parser weights and golden parses.

Outputs:
- data/parser_weights.bin + data/parser_manifest.json
  (tok2vec→64 linear, PrecomputableAffine W/b/pad, upper linear W/b,
   move names, unseen classes)
- tests/parser_golden.json (heads/deps/sent starts/noun chunks per text)
"""
import json

import numpy as np
import spacy

nlp = spacy.load("en_core_web_sm", exclude=["ner", "textcat"])
out_dir = "D:/Projects/RustyTextnets/data"

parser = nlp.get_pipe("parser")
model = parser.model
print("model layers:", [l.name for l in model.layers])

blob = bytearray()
manifest = {"params": []}


def add_param(name, arr, **extra):
    arr = np.ascontiguousarray(arr, dtype="float32")
    entry = {"name": name, "shape": list(arr.shape), "offset": len(blob), "len": int(arr.size)}
    entry.update(extra)
    manifest["params"].append(entry)
    blob.extend(arr.tobytes())


def find(m, name, out):
    if m.name == name:
        out.append(m)
    for c in m.layers:
        find(c, name, out)


# 1. tok2vec projection: tok2vec-listener >> list2array >> linear (96 → 64)
linears = []
find(model, "linear", linears)
print("linear layers:", [(l.get_dim('nO'), l.get_dim('nI')) for l in linears])
# First linear = projection (nI=96); second = upper (nI=64)
proj = [l for l in linears if l.get_dim("nI") == 96][0]
upper = [l for l in linears if l.get_dim("nI") != 96][0]
add_param("proj_W", proj.get_param("W"))   # (64, 96)
add_param("proj_b", proj.get_param("b"))   # (64,)

# 2. PrecomputableAffine (lower)
lowers = []
find(model, "precomputable_affine", lowers)
lower = lowers[0]
nF, nO, nP, nI = (lower.get_dim(d) for d in ("nF", "nO", "nP", "nI"))
print("lower dims: nF", nF, "nO", nO, "nP", nP, "nI", nI)
add_param("lower_W", lower.get_param("W"), nF=nF, nO=nO, nP=nP, nI=nI)  # (nF,nO,nP,nI)
add_param("lower_b", lower.get_param("b"))     # (nO, nP)
add_param("lower_pad", lower.get_param("pad")) # (1, nF, nO, nP)

# 3. Upper linear (hidden → moves)
add_param("upper_W", upper.get_param("W"))  # (nMoves, nO)
add_param("upper_b", upper.get_param("b"))

manifest["move_names"] = list(parser.move_names)
print("n moves:", len(parser.move_names), "| sample:", parser.move_names[:8])
unseen = sorted(model.attrs.get("unseen_classes", set()))
manifest["unseen_classes"] = unseen
print("unseen classes:", unseen)

with open(f"{out_dir}/parser_weights.bin", "wb") as f:
    f.write(bytes(blob))
json.dump(manifest, open(f"{out_dir}/parser_manifest.json", "w", encoding="utf-8"))
print(f"weights: {len(blob)} bytes")

# ---------------------------------------------------------------------------
# Golden parses
# ---------------------------------------------------------------------------
texts = [t["text"] for t in json.load(open(
    "D:/Projects/RustyTextnets/tests/tokenizer_fuzz.json", encoding="utf-8"))]
moon = [
    "3:56 am: Man Steps On to the Moon",
    "Men Walk on Moon -- Astronauts Land on Plain, Collect Rocks, Plant Flag",
    "Man Walks on Moon",
    'Armstrong and Aldrich "Take One Small Step for Man" on the Moon',
    "The Eagle Has Landed -- Two Men Walk on the Moon",
    "Giant Leap for Mankind -- Armstrong Takes 1st Step on Moon",
    "Walk on Moon -- That's One Small Step for Man, One Giant Leap for Mankind",
]
golden = []
for text in moon + texts:
    doc = nlp(" ".join(text.split()))
    golden.append({
        "text": " ".join(text.split()),
        "tokens": [t.text for t in doc],
        "heads": [t.head.i for t in doc],
        "deps": [t.dep_ for t in doc],
        "sent_starts": [bool(t.is_sent_start) for t in doc],
        "left_edges": [t.left_edge.i for t in doc],
        "noun_chunks": [[c.start, c.end] for c in doc.noun_chunks],
        "pos": [t.pos_ for t in doc],
        "morph": [str(t.morph) for t in doc],
        "lemmas": [t.lemma_ for t in doc],
    })
json.dump(golden, open("D:/Projects/RustyTextnets/tests/parser_golden.json", "w",
                       encoding="utf-8"), ensure_ascii=False)
print("golden cases:", len(golden))
