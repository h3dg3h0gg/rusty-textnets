//! The language-processing layer, replacing spaCy.
//!
//! The English pipeline executes the full `en_core_web_sm` 3.8 pipeline
//! natively, using data and trained weights exported from the actual model:
//!
//! - the tokenizer algorithm with the real English special-case rules and
//!   prefix/suffix/infix patterns,
//! - the lexical attributes and per-language stop words,
//! - the part-of-speech tagger and the arc-eager dependency parser,
//!   running **the actual trained tok2vec/tagger/parser weights**
//!   ([`tagger_nn`], [`parser`]),
//! - the attribute ruler (PTB→UD tag map + morphology rules),
//! - the English rule lemmatizer with the real lookup tables,
//! - the dependency-parse noun-chunk iterator ([`noun_chunks`]).
//!
//! Other language codes yield "blank" pipelines (tokenizer + stop words)
//! built from per-language rules exported from spaCy, mirroring
//! `spacy.blank(lang)`. Note the caveats on [`Nlp::load`]: languages that
//! need an external segmenter (e.g. `zh`, `ja`, `ko`, `th`) are not
//! available, and multi-word tokenizer exceptions are not yet matched.
//!
//! One deliberate simplification: whitespace runs never become tokens (the
//! caller is expected to normalize whitespace first, which is what
//! [`Corpus`](crate::corpus::Corpus) does, mirroring textnets itself);
//! spaCy emits whitespace tokens for irregular separators. On
//! *un-normalized* text this can change more than the token list: spaCy's
//! `_SP` tokens sit inside the tagger's CNN context windows and its
//! trailing-`SPACY` flag is a tagger feature, so the tags of neighboring
//! (non-space) tokens can also differ. The same applies to a text ending
//! in whitespace: spaCy sets the `SPACY` flag on the final token, this
//! port does not.
//!
//! # Performance and memory
//!
//! All model data (~13.7 MB: 6.3 MB tagger weights, 5.3 MB blank-language
//! rules, ~2 MB lookup tables) is embedded in the binary at compile time —
//! nothing is read from disk at run time. The blank-language data is
//! embedded even if only English is used (gating it behind a cargo
//! feature is possible future work). Each table is parsed lazily exactly
//! once, on first use: the first English `process` call parses ~1.7 MB of
//! JSON and copies the 6.6 MB of weights from the binary's read-only data
//! into heap `Vec<f32>`s (so the weights are resident twice), typically
//! tens of milliseconds; the first blank-language `load` parses the
//! 5.3 MB blank-language JSON. Subsequent calls hit `OnceLock` caches.

pub mod attribute_ruler;
pub mod features;
pub mod lemmatizer;
pub mod lex_attrs;
pub mod murmur;
pub mod noun_chunks;
pub mod parser;
pub mod stop_words;
pub mod tagger_nn;
pub mod tokenizer;

use std::collections::BTreeMap;

/// Universal part-of-speech tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pos {
    /// Adjective.
    Adj,
    /// Adposition (preposition/postposition).
    Adp,
    /// Adverb.
    Adv,
    /// Auxiliary verb.
    Aux,
    /// Coordinating conjunction.
    Cconj,
    /// Determiner.
    Det,
    /// Interjection.
    Intj,
    /// Noun.
    Noun,
    /// Numeral.
    Num,
    /// Particle.
    Part,
    /// Pronoun.
    Pron,
    /// Proper noun.
    Propn,
    /// Punctuation.
    Punct,
    /// Subordinating conjunction.
    Sconj,
    /// Whitespace.
    Space,
    /// Symbol.
    Sym,
    /// Verb.
    Verb,
    /// Other / unknown.
    X,
}

impl Pos {
    /// Lower-case universal POS name, as used by the lemmatizer table keys.
    pub fn as_lower_str(&self) -> &'static str {
        match self {
            Pos::Adj => "adj",
            Pos::Adp => "adp",
            Pos::Adv => "adv",
            Pos::Aux => "aux",
            Pos::Cconj => "cconj",
            Pos::Det => "det",
            Pos::Intj => "intj",
            Pos::Noun => "noun",
            Pos::Num => "num",
            Pos::Part => "part",
            Pos::Pron => "pron",
            Pos::Propn => "propn",
            Pos::Punct => "punct",
            Pos::Sconj => "sconj",
            Pos::Space => "space",
            Pos::Sym => "sym",
            Pos::Verb => "verb",
            Pos::X => "x",
        }
    }

    /// Upper-case universal POS name (mirrors `Token.pos_`).
    pub fn as_upos(&self) -> &'static str {
        match self {
            Pos::Adj => "ADJ",
            Pos::Adp => "ADP",
            Pos::Adv => "ADV",
            Pos::Aux => "AUX",
            Pos::Cconj => "CCONJ",
            Pos::Det => "DET",
            Pos::Intj => "INTJ",
            Pos::Noun => "NOUN",
            Pos::Num => "NUM",
            Pos::Part => "PART",
            Pos::Pron => "PRON",
            Pos::Propn => "PROPN",
            Pos::Punct => "PUNCT",
            Pos::Sconj => "SCONJ",
            Pos::Space => "SPACE",
            Pos::Sym => "SYM",
            Pos::Verb => "VERB",
            Pos::X => "X",
        }
    }

    /// Parse an upper-case UPOS string.
    pub fn from_upos(s: &str) -> Pos {
        match s {
            "ADJ" => Pos::Adj,
            "ADP" => Pos::Adp,
            "ADV" => Pos::Adv,
            "AUX" => Pos::Aux,
            "CCONJ" => Pos::Cconj,
            "DET" => Pos::Det,
            "INTJ" => Pos::Intj,
            "NOUN" => Pos::Noun,
            "NUM" => Pos::Num,
            "PART" => Pos::Part,
            "PRON" => Pos::Pron,
            "PROPN" => Pos::Propn,
            "PUNCT" => Pos::Punct,
            "SCONJ" => Pos::Sconj,
            "SPACE" => Pos::Space,
            "SYM" => Pos::Sym,
            "VERB" => Pos::Verb,
            _ => Pos::X,
        }
    }
}

/// Morphological features (Universal Dependencies FEATS), mirroring
/// `Token.morph`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Morph {
    feats: BTreeMap<String, String>,
}

impl Morph {
    /// Parse a FEATS string like `"Number=Sing|Person=3"`.
    pub fn parse(s: &str) -> Morph {
        let mut feats = BTreeMap::new();
        for part in s.split('|') {
            if let Some((k, v)) = part.split_once('=') {
                feats.insert(k.to_string(), v.to_string());
            }
        }
        Morph { feats }
    }

    /// Get a feature value (mirrors `token.morph.to_dict().get(key)`).
    pub fn get(&self, key: &str) -> Option<&str> {
        self.feats.get(key).map(|s| s.as_str())
    }

    /// Are there no features?
    pub fn is_empty(&self) -> bool {
        self.feats.is_empty()
    }

    /// FEATS string, features sorted by name (mirrors `str(token.morph)`).
    pub fn as_feats(&self) -> String {
        self.feats
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("|")
    }
}

/// A processed token with its lexical attributes (mirrors `spacy.tokens.Token`).
#[derive(Debug, Clone)]
pub struct Token {
    /// Verbatim token text.
    pub text: String,
    /// NORM (mirrors `Token.norm_`).
    pub norm: String,
    /// Lemma (word stem).
    pub lemma: String,
    /// Fine-grained (Penn Treebank) tag from the neural tagger.
    pub tag: String,
    /// Universal POS tag (from the attribute ruler).
    pub pos: Pos,
    /// Morphological features (from the attribute ruler).
    pub morph: Morph,
    /// Dependency label (mirrors `Token.dep_`; `ROOT` for roots).
    pub dep: String,
    /// Head token index (mirrors `Token.head.i`; self-index for roots).
    pub head: usize,
    /// Left edge of this token's subtree (mirrors `Token.left_edge.i`).
    pub left_edge: usize,
    /// Does this token start a sentence?
    pub sent_start: bool,
    /// Is the token followed by whitespace? (mirrors the `SPACY` attribute)
    pub trailing_space: bool,
    /// Is the token a stop word? (checked against the lowercase form)
    pub is_stop: bool,
    /// Does the token resemble a number?
    pub like_num: bool,
    /// Is the token punctuation?
    pub is_punct: bool,
    /// Is the token a bracket?
    pub is_bracket: bool,
    /// Is the token a quotation mark?
    pub is_quote: bool,
    /// Does the token resemble a URL?
    pub like_url: bool,
    /// Does the token resemble an email address?
    pub like_email: bool,
}

impl Token {
    /// Lowercase form (mirrors `Token.lower_`).
    pub fn lower(&self) -> String {
        self.text.to_lowercase()
    }
}

/// A processed document (mirrors `spacy.tokens.Doc`).
#[derive(Debug, Clone)]
pub struct Doc {
    /// The tokens.
    pub tokens: Vec<Token>,
    /// Noun chunks as `(start, end)` token spans (end exclusive).
    pub noun_chunks: Vec<(usize, usize)>,
}

impl Doc {
    /// Number of tokens (mirrors `len(doc)`).
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Is the document empty?
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// An error from the language layer.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum LangError {
    /// A trained-model name other than the bundled English model.
    #[error(
        "language model '{0}' is not bundled with this crate; \
         only 'en_core_web_sm' ships with it"
    )]
    UnsupportedModel(String),
    /// A language code for which spaCy defines no constructible blank
    /// pipeline (unknown codes, and languages that require an external
    /// segmenter such as `zh`, `ja`, `ko`, `th`).
    #[error("no blank spaCy pipeline is available for language code '{0}'")]
    UnknownLanguage(String),
    /// The requested operation needs a pipeline component this language
    /// does not have (mirrors spaCy's E894).
    #[error(
        "[E894] the 'noun_chunks' syntax iterator is not implemented \
         for language '{0}'"
    )]
    MissingComponent(String),
    /// The language's bundled tokenizer data failed to load (e.g. one of
    /// its regex patterns is not supported by the regex engine). Detected
    /// at load time so that `process` cannot panic on it later.
    #[error("failed to load tokenizer data for language '{0}': {1}")]
    InvalidLanguageData(String, String),
}

/// A language pipeline (mirrors `spacy.Language`).
///
/// `Nlp::load("en_core_web_sm")` gives the full English pipeline with the
/// neural tagger and parser, attribute ruler, rule lemmatizer, and
/// noun-chunk detection. Any other known language code yields a "blank"
/// pipeline (tokenizer + stop words), mirroring `spacy.blank(lang)`.
pub struct Nlp {
    /// Language model name or ISO code.
    pub lang: String,
    english: bool,
    /// Stop-word set for this language.
    stop_set: Option<&'static std::collections::HashSet<String>>,
}

impl Nlp {
    /// Load a pipeline for the given model name or language code.
    ///
    /// # Errors
    ///
    /// Returns [`LangError::UnsupportedModel`] for trained-model names
    /// other than `en_core_web_sm`, and [`LangError::UnknownLanguage`] for
    /// language codes spaCy has no constructible blank pipeline for.
    pub fn load(lang: &str) -> Result<Self, LangError> {
        let english = lang == "en_core_web_sm" || lang == "en";
        if !english {
            if lang.contains('_') {
                return Err(LangError::UnsupportedModel(lang.to_string()));
            }
            // Compile the language's tokenizer regexes now, so pattern
            // problems surface here as an error rather than as a panic on
            // the first `process` call.
            match tokenizer::ensure_blank(lang) {
                Ok(true) => {}
                Ok(false) => return Err(LangError::UnknownLanguage(lang.to_string())),
                Err(e) => return Err(LangError::InvalidLanguageData(lang.to_string(), e)),
            }
        }
        let stop_set = if english {
            Some(stop_words::stop_words())
        } else {
            stop_words::stop_words_for(lang)
        };
        Ok(Self {
            lang: lang.to_string(),
            english,
            stop_set,
        })
    }

    /// Pipeline component names (mirrors `Language.pipe_names`).
    pub fn pipe_names(&self) -> Vec<&'static str> {
        if self.english {
            vec![
                "tok2vec",
                "tagger",
                "parser",
                "attribute_ruler",
                "lemmatizer",
            ]
        } else {
            vec![]
        }
    }

    /// Whether this pipeline includes a lemmatizer.
    pub fn has_lemmatizer(&self) -> bool {
        self.english
    }

    /// Process a text into a [`Doc`].
    pub fn process(&self, text: &str) -> Doc {
        let pieces = if self.english {
            tokenizer::english().tokenize_pieces(text)
        } else {
            tokenizer::blank(&self.lang).tokenize_pieces(text)
        };

        let (num_words, ordinal_words) = if self.english {
            (None, None)
        } else {
            (
                tokenizer::blank_num_words(&self.lang),
                tokenizer::blank_ordinal_words(&self.lang),
            )
        };
        let mut tokens: Vec<Token> = pieces
            .into_iter()
            .map(|piece| {
                // Lowercase once per token; is_stop / like_num / norm all
                // consult it.
                let lower = piece.text.to_lowercase();
                let like_num = if self.english {
                    lex_attrs::like_num_en(&piece.text)
                } else {
                    // Base digit logic plus the language's number and
                    // ordinal words where spaCy defines them. (Language-
                    // specific suffix logic, e.g. Dutch "8e", is not
                    // replicated — a documented approximation.)
                    lex_attrs::like_num(&piece.text)
                        || num_words.is_some_and(|w| w.contains(&lower))
                        || ordinal_words.is_some_and(|w| w.contains(&lower))
                };
                let norm = if self.english {
                    features::norm(&piece.text, piece.norm.as_deref())
                } else {
                    // Blank pipelines have no lexeme_norm table: lowercase.
                    piece.norm.clone().unwrap_or_else(|| lower.clone())
                };
                Token {
                    is_stop: self
                        .stop_set
                        .map(|set| set.contains(&lower))
                        .unwrap_or(false),
                    like_num,
                    is_punct: lex_attrs::is_punct(&piece.text),
                    is_bracket: lex_attrs::is_bracket(&piece.text),
                    is_quote: lex_attrs::is_quote(&piece.text),
                    like_url: lex_attrs::like_url(&piece.text),
                    like_email: lex_attrs::like_email(&piece.text),
                    lemma: piece.text.clone(),
                    norm,
                    tag: String::new(),
                    pos: Pos::X,
                    morph: Morph::default(),
                    dep: String::new(),
                    head: 0,
                    left_edge: 0,
                    sent_start: false,
                    trailing_space: piece.trailing_space,
                    text: piece.text,
                }
            })
            .collect();

        let noun_chunks = if self.english {
            // Shared tok2vec encoding on the real model weights.
            let feats: Vec<[u64; features::N_FEATURES]> = tokens
                .iter()
                .map(|t| features::token_features(&t.text, Some(t.norm.as_str()), t.trailing_space))
                .collect();
            let tagger = tagger_nn::model();
            let hidden = tagger.encode(&feats);
            // Neural tagger.
            let tags = tagger.predict_from_hidden(&hidden);
            for (tok, tag) in tokens.iter_mut().zip(tags) {
                tok.tag = tag.to_string();
            }
            // Neural dependency parser (arc-eager, greedy).
            let parse = parser::model().parse(&hidden);
            for (i, tok) in tokens.iter_mut().enumerate() {
                tok.head = parse.heads[i];
                tok.dep = parse.deps[i].clone();
                tok.left_edge = parse.left_edges[i];
                tok.sent_start = parse.sent_starts[i];
            }
            // Attribute ruler: POS, MORPH, and lemma overrides.
            let lemma_overrides = attribute_ruler::apply(&mut tokens);
            // Rule lemmatizer (overwrite=False: ruler lemmas win).
            for (tok, over) in tokens.iter_mut().zip(lemma_overrides) {
                tok.lemma = match over {
                    Some(lemma) => lemma,
                    None => lemmatizer::lemmatize(&tok.text, tok.pos, &tok.morph),
                };
            }
            noun_chunks::noun_chunks(&tokens)
        } else {
            Vec::new()
        };

        Doc {
            tokens,
            noun_chunks,
        }
    }
}
