# Third-party notices

RustyTextnets is licensed under GPL-3.0-only (see [LICENSE](LICENSE)). It is a
Rust port of the Python [textnets](https://github.com/jboynyc/textnets)
library by John D. Boy, also GPL-3.0-only.

The `data/` directory redistributes material derived from the following
MIT-licensed projects:

## spaCy `en_core_web_sm` (Explosion AI)

`data/tagger_weights.bin`, `data/parser_weights.bin`,
`data/tagger_manifest.json`, `data/parser_manifest.json`,
`data/attribute_ruler.json`, `data/tokenizer_*.json`, `data/norms.json`, and
`data/symbols.json` contain trained weights and rule tables exported from the
[`en_core_web_sm`](https://github.com/explosion/spacy-models) model
(version 3.8), released by Explosion AI under the MIT license.

## spacy-lookups-data (Explosion AI)

`data/lemma_rules.json`, `data/lemma_index.json`, and `data/lemma_exc.json`
are derived from
[`spacy-lookups-data`](https://github.com/explosion/spacy-lookups-data),
released by Explosion AI under the MIT license.

## spaCy language data (Explosion AI)

`data/stop_words_all.json` and `data/blank_langs.json` contain stop-word
lists, tokenizer rules, and number words exported from
[spaCy](https://github.com/explosion/spaCy)'s per-language data modules,
released by Explosion AI under the MIT license.

---

MIT license text covering the Explosion AI material above:

```
The MIT License (MIT)

Copyright (C) 2016-2024 ExplosionAI GmbH, 2016 spaCy GmbH, 2015 Matthew Honnibal

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
