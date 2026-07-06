"""Export per-language blank-tokenizer data for every spaCy language that
can be constructed without extra dependencies:

- prefix/suffix/infix pattern strings (languages customize these),
- tokenizer special cases with NORM overrides,
- number words for `like_num` where the language module defines them.

Output: data/blank_langs.json  { lang: {prefix, suffix, infix, exceptions,
norms, num_words} } — only languages that DIFFER from the base config are
stored in full; identical fields are omitted to keep the file small.
"""
import importlib
import json
import pkgutil

import spacy
import spacy.lang
from spacy.attrs import NORM, ORTH

base = spacy.blank("en")  # reference config for deduplication
base_patterns = {
    "prefix": base.tokenizer.prefix_search.__self__.pattern,
    "suffix": base.tokenizer.suffix_search.__self__.pattern,
    "infix": base.tokenizer.infix_finditer.__self__.pattern,
}

out = {}
skipped = []
for mod in pkgutil.iter_modules(spacy.lang.__path__):
    if not mod.ispkg:
        continue
    lang = mod.name
    try:
        nlp = spacy.blank(lang)
    except Exception as e:
        skipped.append((lang, type(e).__name__))
        continue
    tok = nlp.tokenizer
    entry = {}
    try:
        pats = {
            "prefix": tok.prefix_search.__self__.pattern if tok.prefix_search else None,
            "suffix": tok.suffix_search.__self__.pattern if tok.suffix_search else None,
            "infix": tok.infix_finditer.__self__.pattern if tok.infix_finditer else None,
        }
    except Exception:
        skipped.append((lang, "patterns"))
        continue
    for key, val in pats.items():
        if val != base_patterns[key]:
            entry[key] = val
    # token_match / url_match presence differs for some languages
    if tok.token_match is not None:
        entry["token_match"] = tok.token_match.__self__.pattern
    # special cases (with NORM overrides)
    rules = tok.rules or {}
    if rules:
        exceptions = {}
        norms = {}
        for k, v in rules.items():
            exceptions[k] = [d[ORTH] for d in v]
            ns = [d.get(NORM) for d in v]
            if any(n is not None for n in ns):
                norms[k] = ns
        entry["exceptions"] = exceptions
        if norms:
            entry["norms"] = norms
    # number words, where defined as module data
    try:
        lex = importlib.import_module(f"spacy.lang.{lang}.lex_attrs")
        for attr in ("_num_words", "NUM_WORDS"):
            if hasattr(lex, attr):
                words = getattr(lex, attr)
                if isinstance(words, (list, set, tuple)):
                    entry["num_words"] = sorted({w.lower() for w in words})
                    break
        for attr in ("_ordinal_words", "ORDINAL_WORDS"):
            if hasattr(lex, attr):
                words = getattr(lex, attr)
                if isinstance(words, (list, set, tuple)):
                    entry["ordinal_words"] = sorted({w.lower() for w in words})
                    break
    except Exception:
        pass
    if entry:
        out[lang] = entry

json.dump(out, open("D:/Projects/RustyTextnets/data/blank_langs.json", "w",
                    encoding="utf-8"), ensure_ascii=False)
size = sum(len(json.dumps(v)) for v in out.values())
print(f"languages with custom data: {len(out)}; approx size {size//1024}KB")
print("skipped:", skipped)
custom_pat = [l for l, e in out.items() if "prefix" in e or "suffix" in e or "infix" in e]
print("custom punctuation:", custom_pat)
with_exc = [l for l, e in out.items() if e.get("exceptions")]
print(f"with exceptions: {len(with_exc)}")
