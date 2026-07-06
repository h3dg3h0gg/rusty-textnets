"""Extract spaCy English tokenizer rule data for the Rust port."""
import json
import spacy
from spacy.attrs import ORTH

nlp = spacy.load("en_core_web_sm", exclude=["ner", "textcat"])
tok = nlp.tokenizer

out_dir = "D:/Projects/RustyTextnets/data"

# 1. Special-case rules (tokenizer exceptions): string -> list of piece orths
rules = {}
for k, v in tok.rules.items():
    rules[k] = [d[ORTH] for d in v]
print("special cases:", len(rules))
json.dump(rules, open(out_dir + "/tokenizer_exceptions.json", "w", encoding="utf-8"), ensure_ascii=False)

# 2. Prefix / suffix / infix compiled pattern strings (full alternation w/ anchors)
patterns = {
    "prefix": tok.prefix_search.__self__.pattern,
    "suffix": tok.suffix_search.__self__.pattern,
    "infix": tok.infix_finditer.__self__.pattern,
    "url_match": tok.url_match.__self__.pattern if tok.url_match else None,
    "token_match": tok.token_match.__self__.pattern if tok.token_match else None,
}
json.dump(patterns, open(out_dir + "/tokenizer_patterns.json", "w", encoding="utf-8"), ensure_ascii=False)
for k, v in patterns.items():
    print(k, "len", len(v) if v else 0)

# 3. num words for like_num
from spacy.lang.en.lex_attrs import _num_words, _ordinal_words
json.dump({"num_words": _num_words, "ordinal_words": _ordinal_words},
          open(out_dir + "/num_words.json", "w", encoding="utf-8"), ensure_ascii=False)
print("num_words", len(_num_words), "ordinals", len(_ordinal_words))

# 4. quote / bracket char sets (used by is_quote / is_bracket)
import spacy.lang.lex_attrs as lex
quotes = list('\'"`‘’‚‛“”„‟‹›«»「」『』〝〞〟＂⹂‵‶‷⁗')
# Extract from spaCy source to be exact:
import inspect
src = inspect.getsource(lex)
json.dump({"is_quote_src": [l for l in src.splitlines() if "quote" in l.lower()][:20],
           "is_bracket_src": [l for l in src.splitlines() if "bracket" in l.lower()][:20]},
          open(out_dir + "/charsets_src.json", "w", encoding="utf-8"), ensure_ascii=False)
print("charsets src saved")

# 5. LIKE_EMAIL regex from spaCy
for name in dir(lex):
    if "email" in name.lower():
        print("email attr:", name)
try:
    print("like_email pattern:", lex._like_email.pattern[:100])
except Exception as e:
    print("no _like_email:", e)
