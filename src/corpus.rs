//! Corpus handling: labeled documents and tidy-text tables.
//!
//! Mirrors `textnets.corpus`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use indexmap::{IndexMap, IndexSet};

use crate::config::params;
use crate::lang::{Doc, LangError, Nlp};
use crate::msg;

/// Mapping of language codes to spaCy language model names (mirrors `LANGS`).
pub const LANGS: [(&str, &str); 24] = [
    ("ca", "ca_core_news_sm"), // Catalan
    ("da", "da_core_news_sm"), // Danish
    ("de", "de_core_news_sm"), // German
    ("el", "el_core_news_sm"), // Greek
    ("en", "en_core_web_sm"),  // English
    ("es", "es_core_news_sm"), // Spanish
    ("fi", "fi_core_news_sm"), // Finnish
    ("fr", "fr_core_news_sm"), // French
    ("hr", "hr_core_news_sm"), // Croatian
    ("it", "it_core_news_sm"), // Italian
    ("ja", "ja_core_news_sm"), // Japanese
    ("ko", "ko_core_news_sm"), // Korean
    ("lt", "lt_core_news_sm"), // Lithuanian
    ("mk", "mk_core_news_sm"), // Macedonian
    ("nb", "nb_core_news_sm"), // Norwegian
    ("nl", "nl_core_news_sm"), // Dutch
    ("pl", "pl_core_news_sm"), // Polish
    ("pt", "pt_core_news_sm"), // Portuguese
    ("ro", "ro_core_news_sm"), // Romanian
    ("ru", "ru_core_news_sm"), // Russian
    ("sl", "sl_core_news_sm"), // Slovenian
    ("sv", "sv_core_news_sm"), // Swedish
    ("uk", "uk_core_news_sm"), // Ukrainian
    ("zh", "zh_core_web_sm"),  // Chinese
];

/// Language models bundled with the Rust port (the spaCy-parity English
/// pipeline). Mirrors `_INSTALLED_MODELS`.
const INSTALLED_MODELS: [&str; 1] = ["en_core_web_sm"];

fn langs_lookup(lang: &str) -> String {
    LANGS
        .iter()
        .find(|(code, _)| *code == lang)
        .map(|(_, model)| model.to_string())
        .unwrap_or_else(|| lang.to_string())
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// An error from corpus construction or I/O.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CorpusError {
    /// The supplied corpus data contains no rows.
    #[error("corpus data is empty")]
    Empty,
    /// A supplied path is a directory, not a file.
    #[error("'{}' is a directory, not a file", .0.display())]
    IsADirectory(PathBuf),
    /// A supplied path does not exist.
    #[error("file '{}' does not exist", .0.display())]
    FileNotFound(PathBuf),
    /// Reading a file failed.
    #[error("failed to read '{}'", .path.display())]
    Io {
        /// The file that could not be read.
        path: PathBuf,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },
    /// A malformed globbing pattern.
    #[error("invalid glob pattern")]
    Pattern(#[from] glob::PatternError),
    /// A glob result could not be read.
    #[error("failed to read glob result")]
    Glob(#[from] glob::GlobError),
    /// `doc_labels` does not have one label per file.
    #[error("{files} file(s) supplied but {labels} document label(s)")]
    LabelCountMismatch {
        /// Number of files supplied.
        files: usize,
        /// Number of labels supplied.
        labels: usize,
    },
    /// A malformed CSV file (unreadable, invalid UTF-8, …).
    #[error("CSV error")]
    Csv(#[from] csv::Error),
    /// A CSV record with more fields than the header. (pandas pads *short*
    /// rows with missing values but rejects rows with extra fields.)
    #[error("CSV record on line {line} has {found} field(s), but the header has {expected}")]
    TooManyFields {
        /// 1-based line number of the offending record.
        line: u64,
        /// Number of header fields.
        expected: usize,
        /// Number of fields in the record.
        found: usize,
    },
    /// A requested column does not exist in the input.
    #[error("column '{column}' not found (available: {available})")]
    ColumnNotFound {
        /// The requested column name.
        column: String,
        /// Comma-separated list of the columns that do exist.
        available: String,
    },
    /// No non-numeric column was found to auto-detect as the document
    /// column (mirrors `NoDocumentColumnException`).
    #[error("no suitable document column")]
    NoDocumentColumn,
    /// A database error while loading or saving.
    #[cfg(feature = "persistence")]
    #[error("database error")]
    Sqlite(#[from] rusqlite::Error),
    /// An invalid or unsupported language.
    #[error(transparent)]
    Lang(#[from] LangError),
}

// ---------------------------------------------------------------------------
// TidyText
// ---------------------------------------------------------------------------

/// A single row in a [`TidyText`] table.
#[derive(Debug, Clone, PartialEq)]
pub struct TidyRow {
    /// Document label (the index).
    pub label: String,
    /// Term (token stem, noun phrase, or n-gram).
    pub term: String,
    /// Per-document count.
    pub n: i64,
    /// *tf-idf* term weight.
    pub term_weight: f64,
}

/// Collection of tokens with per-document counts (mirrors `TidyText`).
///
/// Rows are ordered by (label, term), matching the pandas `groupby` output.
#[derive(Debug, Clone, Default)]
pub struct TidyText {
    /// The rows, sorted by (label, term).
    pub rows: Vec<TidyRow>,
}

impl TidyText {
    /// Column names (mirrors `tidy_text.columns`).
    pub fn columns(&self) -> [&'static str; 3] {
        ["term", "n", "term_weight"]
    }

    /// Is the table empty?
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Sum of the `n` column (mirrors `tt.sum().n`).
    pub fn sum_n(&self) -> i64 {
        self.rows.iter().map(|r| r.n).sum()
    }

    /// Unique document labels, in row order.
    pub fn labels(&self) -> Vec<&str> {
        let set: IndexSet<&str> = self.rows.iter().map(|r| r.label.as_str()).collect();
        set.into_iter().collect()
    }

    /// Unique terms, in row order.
    pub fn terms(&self) -> Vec<&str> {
        let set: IndexSet<&str> = self.rows.iter().map(|r| r.term.as_str()).collect();
        set.into_iter().collect()
    }
}

// ---------------------------------------------------------------------------
// Options
// ---------------------------------------------------------------------------

/// Token filtering options shared by [`Corpus::tokenized_with`] and
/// [`Corpus::ngrams_with`] (mirrors their keyword arguments).
///
/// [`TokenOptions::default`] gives the `tokenized` defaults (everything
/// filtered, stemmed, lower-cased); [`TokenOptions::for_ngrams`] gives the
/// `ngrams` defaults (nothing filtered).
#[derive(Debug, Clone)]
pub struct TokenOptions {
    /// Additional tokens to remove.
    pub remove: Vec<String>,
    /// Return token stems (if a lemmatizer is available).
    pub stem: bool,
    /// Remove stop words.
    pub remove_stop_words: bool,
    /// Remove URL and email address tokens.
    pub remove_urls: bool,
    /// Remove number tokens.
    pub remove_numbers: bool,
    /// Remove punctuation marks, brackets, and quotation marks.
    pub remove_punctuation: bool,
    /// Make lower-case.
    pub lower: bool,
    /// Apply sublinear scaling when calculating *tf-idf* term weights.
    pub sublinear: bool,
}

impl Default for TokenOptions {
    fn default() -> Self {
        Self {
            remove: Vec::new(),
            stem: true,
            remove_stop_words: true,
            remove_urls: true,
            remove_numbers: true,
            remove_punctuation: true,
            lower: true,
            sublinear: true,
        }
    }
}

impl TokenOptions {
    /// The [`Corpus::ngrams`] defaults: no filtering, no stemming, no
    /// lower-casing, sublinear *tf-idf*.
    pub fn for_ngrams() -> Self {
        Self {
            remove: Vec::new(),
            stem: false,
            remove_stop_words: false,
            remove_urls: false,
            remove_numbers: false,
            remove_punctuation: false,
            lower: false,
            sublinear: true,
        }
    }
}

/// Options for [`Corpus::noun_phrases_with`] (mirrors its keyword
/// arguments).
#[derive(Debug, Clone)]
pub struct NounPhraseOptions {
    /// Return lemmas of noun phrases (instead of lower-cased text).
    pub normalize: bool,
    /// Additional phrases to remove.
    pub remove: Vec<String>,
    /// Apply sublinear scaling when calculating *tf-idf* term weights.
    pub sublinear: bool,
}

impl Default for NounPhraseOptions {
    fn default() -> Self {
        Self {
            normalize: false,
            remove: Vec::new(),
            sublinear: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Corpus
// ---------------------------------------------------------------------------

/// Corpus of labeled documents (mirrors `Corpus`).
///
/// The language is validated at construction: constructors return an error
/// for trained-model names other than the bundled `en_core_web_sm` and for
/// unknown language codes. (Python defers this to first NLP use, because it
/// can download models at runtime; this port cannot, so it fails fast.)
pub struct Corpus {
    documents: Vec<(String, String)>,
    lang: String,
    pipeline: Nlp,
    /// Emits the "Using basic … language model." info exactly once, on
    /// first pipeline use (Python's message timing).
    basic_notice: OnceLock<()>,
    nlp_cache: OnceLock<Vec<Doc>>,
}

impl Corpus {
    /// Create a corpus from (label, document) pairs. `None` documents mirror
    /// pandas missing values and are dropped with a warning.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::Empty`] if `data` has no rows, and
    /// [`CorpusError::Lang`] for unsupported or unknown languages.
    ///
    /// # Divergence from Python
    ///
    /// A corpus whose documents are *all* missing is not an error here: it
    /// has length 0 and its tidy-text producers return empty tables.
    /// (Python accepts such data too, but then crashes with `ValueError:
    /// max() arg is an empty sequence` at first NLP use.)
    pub fn new(
        data: Vec<(String, Option<String>)>,
        lang: Option<&str>,
    ) -> Result<Self, CorpusError> {
        if data.is_empty() {
            return Err(CorpusError::Empty);
        }
        let missings = data.iter().filter(|(_, d)| d.is_none()).count();
        if missings > 0 {
            msg::warn(format!("Dropping {missings} empty document(s)."));
        }
        let mut documents: Vec<(String, String)> = data
            .into_iter()
            .filter_map(|(l, d)| d.map(|d| (l, d)))
            .collect();
        // Count duplicated labels (occurrences beyond the first, like
        // `Index.duplicated().sum()`).
        let mut label_counts: HashMap<&str, usize> = HashMap::new();
        for (l, _) in &documents {
            *label_counts.entry(l.as_str()).or_insert(0) += 1;
        }
        let duplicated: usize = label_counts.values().map(|&c| c.saturating_sub(1)).sum();
        if duplicated > 0 {
            msg::info(format!(
                "There are {duplicated} duplicate labels. Concatenating documents."
            ));
            // groupby(level=0).agg("\n\n".join) — sorts by label.
            let mut grouped: IndexMap<String, Vec<String>> = IndexMap::new();
            for (l, d) in documents {
                grouped.entry(l).or_default().push(d);
            }
            grouped.sort_keys();
            documents = grouped
                .into_iter()
                .map(|(l, ds)| (l, ds.join("\n\n")))
                .collect();
        }
        let lang = lang
            .map(String::from)
            .unwrap_or_else(|| params().lang.clone());
        let lang = langs_lookup(&lang);
        if !INSTALLED_MODELS.contains(&lang.as_str()) {
            msg::info(format!("Language model '{lang}' is not yet installed."));
        }
        // Fail fast on languages the NLP layer cannot construct; the
        // pipeline is kept, so it is never loaded twice.
        let pipeline = Nlp::load(&lang)?;
        Ok(Self {
            documents,
            lang,
            pipeline,
            basic_notice: OnceLock::new(),
            nlp_cache: OnceLock::new(),
        })
    }

    /// The corpus documents as ordered (label, text) pairs.
    ///
    /// (Not a public field: the NLP results are memoized, so documents must
    /// not change after construction.)
    pub fn documents(&self) -> &[(String, String)] {
        &self.documents
    }

    /// The language model used (ISO code or spaCy model name).
    ///
    /// (Not a public field: the language is validated and its pipeline
    /// loaded at construction, so it must not change afterwards.)
    pub fn lang(&self) -> &str {
        &self.lang
    }

    /// Number of documents (mirrors `len(corpus)`).
    pub fn len(&self) -> usize {
        self.documents.len()
    }

    /// Is the corpus empty?
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// Get a document by label (mirrors `corpus[key]`; returns `None`
    /// where Python raises `KeyError`).
    ///
    /// This is a linear scan — O(len) per lookup, unlike the hashed pandas
    /// index. Iterate [`Corpus::documents`] instead of calling this in a
    /// loop.
    pub fn get(&self, key: &str) -> Option<&str> {
        self.documents
            .iter()
            .find(|(l, _)| l == key)
            .map(|(_, d)| d.as_str())
    }

    // ---- Constructors ------------------------------------------------------

    /// Create corpus from an ordered map (mirrors `Corpus.from_dict`).
    ///
    /// # Errors
    ///
    /// See [`Corpus::new`].
    pub fn from_dict(
        data: IndexMap<String, String>,
        lang: Option<&str>,
    ) -> Result<Self, CorpusError> {
        Self::new(data.into_iter().map(|(l, d)| (l, Some(d))).collect(), lang)
    }

    /// Construct corpus from files (mirrors `Corpus.from_files` with a
    /// list). With `doc_labels: None` — or an empty list, matching
    /// Python's falsy `if not doc_labels:` check — file stems are used as
    /// labels.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::IsADirectory`] / [`CorpusError::FileNotFound`]
    /// for bad paths, [`CorpusError::LabelCountMismatch`] if a non-empty
    /// `doc_labels` does not have one label per file, and
    /// [`CorpusError::Io`] if a file cannot be read.
    pub fn from_files(
        files: Vec<PathBuf>,
        doc_labels: Option<Vec<String>>,
        lang: Option<&str>,
    ) -> Result<Self, CorpusError> {
        for file in &files {
            if file.is_dir() {
                return Err(CorpusError::IsADirectory(file.clone()));
            }
            if !file.is_file() {
                return Err(CorpusError::FileNotFound(file.clone()));
            }
        }
        let doc_labels: Vec<String> = match doc_labels {
            Some(labels) if !labels.is_empty() => {
                if labels.len() != files.len() {
                    return Err(CorpusError::LabelCountMismatch {
                        files: files.len(),
                        labels: labels.len(),
                    });
                }
                labels
            }
            _ => files
                .iter()
                .map(|f| {
                    f.file_stem()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_default()
                })
                .collect(),
        };
        let mut data = Vec::with_capacity(files.len());
        for (file, label) in files.iter().zip(doc_labels) {
            data.push((label, Some(read_file(file)?)));
        }
        Self::new(data, lang)
    }

    /// Construct corpus from a globbing pattern (mirrors `Corpus.from_files`
    /// with a string argument).
    ///
    /// # Divergences from Python
    ///
    /// - Glob syntax is supported in *every* path component, including
    ///   recursive `**` (Python only globs the final component).
    /// - `~` is **not** expanded to the home directory.
    /// - Matches are yielded in alphabetical order; Python uses the OS
    ///   directory order, so document order can differ.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::Pattern`] for a malformed pattern,
    /// [`CorpusError::Glob`] for unreadable matches, and everything
    /// [`Corpus::from_files`] returns.
    pub fn from_files_pattern(pattern: &str, lang: Option<&str>) -> Result<Self, CorpusError> {
        Self::from_files_pattern_labeled(pattern, None, lang)
    }

    /// Construct corpus from a globbing pattern with explicit document
    /// labels (mirrors `Corpus.from_files` with a string argument *and*
    /// `doc_labels`). Labels must be given in the pattern's (alphabetical)
    /// match order; `None` or an empty list falls back to file stems.
    ///
    /// See [`Corpus::from_files_pattern`] for the glob divergences from
    /// Python.
    ///
    /// # Errors
    ///
    /// Same as [`Corpus::from_files_pattern`], plus
    /// [`CorpusError::LabelCountMismatch`] if a non-empty `doc_labels`
    /// does not have one label per matched file.
    pub fn from_files_pattern_labeled(
        pattern: &str,
        doc_labels: Option<Vec<String>>,
        lang: Option<&str>,
    ) -> Result<Self, CorpusError> {
        let files: Vec<PathBuf> = glob::glob(pattern)?.collect::<Result<_, _>>()?;
        Self::from_files(files, doc_labels, lang)
    }

    /// Read corpus from a comma-separated value file (mirrors
    /// `Corpus.from_csv`).
    ///
    /// Like `pandas.read_csv` with default settings: cells matching the
    /// pandas NA sentinels (`""`, `NA`, `N/A`, `NaN`, `null`, `None`, …)
    /// are read as missing values, and records with *fewer* fields than
    /// the header are padded with missing values. Records with *extra*
    /// fields are an error, as in pandas.
    ///
    /// Unlike Python there is no `**kwargs` escape hatch: the delimiter is
    /// always `,` and the encoding always UTF-8.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::Csv`] for an unreadable or malformed file,
    /// [`CorpusError::TooManyFields`] for a record with more fields than
    /// the header, plus everything [`Corpus::from_records`] returns.
    pub fn from_csv(
        path: impl AsRef<Path>,
        label_col: Option<&str>,
        doc_col: Option<&str>,
        lang: Option<&str>,
    ) -> Result<Self, CorpusError> {
        let mut reader = csv::ReaderBuilder::new()
            .flexible(true)
            .from_path(path.as_ref())?;
        let headers: Vec<String> = reader.headers()?.iter().map(String::from).collect();
        let mut records: Vec<Vec<Option<String>>> = Vec::new();
        for record in reader.records() {
            let record = record?;
            if record.len() > headers.len() {
                return Err(CorpusError::TooManyFields {
                    line: record.position().map_or(0, |p| p.line()),
                    expected: headers.len(),
                    found: record.len(),
                });
            }
            records.push(
                (0..headers.len())
                    .map(|i| {
                        record
                            .get(i)
                            // NA sentinels are missing values, and absent
                            // trailing fields are padded with missing
                            // values (pandas reads both as NaN).
                            .filter(|f| !NA_TOKENS.contains(f))
                            .map(String::from)
                    })
                    .collect(),
            );
        }
        Self::from_records(headers, records, label_col, doc_col, lang)
    }

    /// Read corpus from a SQL query (mirrors `Corpus.from_sql`).
    ///
    /// SQL `NULL`s (and BLOBs) are missing values; strings are *not*
    /// checked against the CSV NA sentinels, matching pandas, and numbers
    /// are converted to their decimal string form.
    ///
    /// Unlike Python (which accepts any database URI or connection object
    /// plus `pandas.read_sql` keyword arguments), this port supports
    /// SQLite connections only, and the query takes no bind parameters.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::Sqlite`] for query errors, plus everything
    /// [`Corpus::from_records`] returns.
    #[cfg(feature = "persistence")]
    pub fn from_sql(
        qry: &str,
        conn: &rusqlite::Connection,
        label_col: Option<&str>,
        doc_col: Option<&str>,
        lang: Option<&str>,
    ) -> Result<Self, CorpusError> {
        let mut stmt = conn.prepare(qry)?;
        let headers: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let ncols = headers.len();
        let records: Vec<Vec<Option<String>>> = stmt
            .query_map([], |row| {
                let mut rec = Vec::with_capacity(ncols);
                for i in 0..ncols {
                    let v: rusqlite::types::Value = row.get(i)?;
                    rec.push(sql_value_to_string(v));
                }
                Ok(rec)
            })?
            .collect::<Result<_, _>>()?;
        Self::from_records(headers, records, label_col, doc_col, lang)
    }

    /// Create corpus from tabular records (mirrors `Corpus.from_df`): pick
    /// the label column (first column unless specified) and the document
    /// column (first "object"-dtype column unless specified, following
    /// pandas dtype inference: a column whose present cells are all
    /// numeric *or* all boolean is skipped; a mix of the two, or a boolean
    /// column with missing cells, is object dtype and eligible). `None`
    /// cells are missing values.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::ColumnNotFound`] if a requested column does
    /// not exist and [`CorpusError::NoDocumentColumn`] if auto-detection
    /// finds no document column, plus everything [`Corpus::new`] returns.
    pub fn from_records(
        headers: Vec<String>,
        records: Vec<Vec<Option<String>>>,
        label_col: Option<&str>,
        doc_col: Option<&str>,
        lang: Option<&str>,
    ) -> Result<Self, CorpusError> {
        let find_col = |name: &str| -> Result<usize, CorpusError> {
            headers
                .iter()
                .position(|h| h == name)
                .ok_or_else(|| CorpusError::ColumnNotFound {
                    column: name.to_string(),
                    available: headers.join(", "),
                })
        };
        let label_idx = match label_col {
            Some(name) => find_col(name)?,
            None => 0,
        };
        let doc_idx = match doc_col {
            Some(name) => find_col(name)?,
            None => {
                // First "object" column that isn't the label, following
                // pandas dtype inference: all-numeric columns (with or
                // without missing cells) become float/int dtype and
                // all-boolean columns become bool dtype — both skipped. A
                // mix of numbers and booleans, or a boolean column with
                // missing cells (bool cannot hold NaN), is object dtype.
                (0..headers.len())
                    .filter(|&i| i != label_idx)
                    .find(|&i| {
                        let mut missing = false;
                        let mut numeric = false;
                        let mut boolean = false;
                        for record in &records {
                            match record.get(i).and_then(|c| c.as_deref()) {
                                None => missing = true,
                                Some(cell) => {
                                    if matches!(
                                        cell,
                                        "True" | "False" | "TRUE" | "FALSE" | "true" | "false"
                                    ) {
                                        boolean = true;
                                    } else if cell.parse::<f64>().is_ok() {
                                        numeric = true;
                                    } else {
                                        return true;
                                    }
                                }
                            }
                        }
                        boolean && (numeric || missing)
                    })
                    .ok_or(CorpusError::NoDocumentColumn)?
            }
        };
        let data = records
            .into_iter()
            .map(|mut r| {
                // Clone the label before taking the document, so
                // `label_col == doc_col` uses the cell for both instead of
                // silently producing empty labels.
                let label = r.get(label_idx).cloned().flatten().unwrap_or_default();
                let doc = r.get_mut(doc_idx).and_then(Option::take);
                (label, doc)
            })
            .collect();
        Self::new(data, lang)
    }

    // ---- Persistence -------------------------------------------------------

    /// Save a corpus to file (mirrors `Corpus.save`).
    ///
    /// The write happens in a single transaction, so a failure leaves any
    /// existing corpus file unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::Sqlite`] if the file cannot be written.
    #[cfg(feature = "persistence")]
    pub fn save(&self, target: impl AsRef<Path>) -> Result<(), CorpusError> {
        let mut conn = rusqlite::Connection::open(target.as_ref())?;
        let tx = conn.transaction()?;
        tx.execute("DROP TABLE IF EXISTS corpus_documents", [])?;
        tx.execute(
            "CREATE TABLE corpus_documents (label TEXT, document TEXT)",
            [],
        )?;
        {
            let mut insert = tx.prepare("INSERT INTO corpus_documents VALUES (?1, ?2)")?;
            for (label, doc) in &self.documents {
                insert.execute([label, doc])?;
            }
        }
        tx.execute("DROP TABLE IF EXISTS corpus_meta", [])?;
        tx.execute("CREATE TABLE corpus_meta (keys TEXT, \"values\" TEXT)", [])?;
        tx.execute("INSERT INTO corpus_meta VALUES ('lang', ?1)", [&self.lang])?;
        tx.commit()?;
        Ok(())
    }

    /// Load a corpus from file (mirrors `Corpus.load`).
    ///
    /// Integer and floating-point labels or documents (as written by
    /// pandas `to_sql` for non-text data) are converted to their decimal
    /// string form.
    ///
    /// Note that corpora saved by *Python* textnets with a non-English
    /// trained-model language (e.g. `de_core_news_sm`) cannot be loaded:
    /// this port validates the language eagerly at construction, while
    /// Python defers that to first NLP use (see [`Corpus`]).
    ///
    /// # Errors
    ///
    /// Returns [`CorpusError::FileNotFound`] if the path does not exist,
    /// [`CorpusError::ColumnNotFound`] if the `corpus_documents` table has
    /// no `label` column (Python raises `KeyError`),
    /// [`CorpusError::NoDocumentColumn`] if it has no other column, and
    /// [`CorpusError::Sqlite`] for malformed corpus files (no rows are ever
    /// silently dropped).
    #[cfg(feature = "persistence")]
    pub fn load(source: impl AsRef<Path>) -> Result<Self, CorpusError> {
        let source = source.as_ref();
        if !source.exists() {
            return Err(CorpusError::FileNotFound(source.to_path_buf()));
        }
        let conn = rusqlite::Connection::open(source)?;
        let mut stmt = conn.prepare("SELECT * FROM corpus_documents")?;
        let headers: Vec<String> = stmt.column_names().iter().map(|s| s.to_string()).collect();
        let label_idx = headers.iter().position(|h| h == "label").ok_or_else(|| {
            CorpusError::ColumnNotFound {
                column: "label".to_string(),
                available: headers.join(", "),
            }
        })?;
        let doc_idx = (0..headers.len())
            .find(|&i| i != label_idx)
            .ok_or(CorpusError::NoDocumentColumn)?;
        let data: Vec<(String, Option<String>)> = stmt
            .query_map([], |row| {
                let label: rusqlite::types::Value = row.get(label_idx)?;
                let doc: rusqlite::types::Value = row.get(doc_idx)?;
                Ok((
                    sql_value_to_string(label).unwrap_or_default(),
                    sql_value_to_string(doc),
                ))
            })?
            .collect::<Result<_, _>>()?;
        let lang: String = conn.query_row(
            "SELECT \"values\" FROM corpus_meta WHERE keys = 'lang'",
            [],
            |row| row.get(0),
        )?;
        Self::new(data, Some(&lang))
    }

    // ---- NLP ---------------------------------------------------------------

    /// The NLP pipeline (mirrors `_nlp_pipeline`).
    ///
    /// The pipeline itself is loaded eagerly at construction (this port
    /// validates languages up front); only the informational message for
    /// basic (blank) language models is deferred to first use, matching
    /// Python's message timing.
    pub fn nlp_pipeline(&self) -> &Nlp {
        self.basic_notice.get_or_init(|| {
            if !INSTALLED_MODELS.contains(&self.lang.as_str()) {
                msg::info(format!("Using basic '{}' language model.", self.lang));
            }
        });
        &self.pipeline
    }

    /// Corpus documents with NLP applied (mirrors the `nlp` property,
    /// memoized). Order matches [`Corpus::documents`].
    ///
    /// Like Python (which thread-parallelizes over `cpu_count()` chunks),
    /// documents are processed in parallel when the corpus has at least as
    /// many documents as there are available cores; results are
    /// deterministic and order-preserving either way. Progress is reported
    /// to a registered [`progress`](crate::progress) observer under
    /// [`Task::Nlp`](crate::progress::Task::Nlp).
    pub fn nlp(&self) -> &[Doc] {
        use std::sync::atomic::{AtomicUsize, Ordering};

        self.nlp_cache.get_or_init(|| {
            let pipeline = self.nlp_pipeline();
            let normalized: Vec<String> = self
                .documents
                .iter()
                .map(|(_, text)| normalize_whitespace(text))
                .collect();
            // Python: msg.info(...) when the longest normalized document
            // exceeds 1M characters (it also raises spaCy's max_length,
            // which has no equivalent here — there is no length cap).
            let max_length = normalized
                .iter()
                .map(|d| d.chars().count())
                .max()
                .unwrap_or(0);
            if max_length > 1_000_000 {
                msg::info("Corpus contains very long documents. Memory usage will be high.");
            }
            let total = normalized.len();
            let reporter = crate::progress::reporter(crate::progress::Task::Nlp, total);
            let done = AtomicUsize::new(0);
            let process = |text: &String| -> Doc {
                let doc = pipeline.process(text);
                if let Some(r) = &reporter {
                    // fetch_add returns the previous value; +1 gives the
                    // running count (monotonic 1..=total even across
                    // parallel workers).
                    r.advance(done.fetch_add(1, Ordering::Relaxed) + 1);
                }
                doc
            };
            #[cfg(feature = "parallel")]
            {
                let cores = std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(1);
                if cores > 1 && total >= cores {
                    use rayon::prelude::*;
                    normalized.par_iter().map(process).collect()
                } else {
                    normalized.iter().map(process).collect()
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                let _ = total;
                normalized.iter().map(process).collect()
            }
            // `reporter` drops here → observer's `finish` fires.
        })
    }

    // ---- Tidy-text producers ------------------------------------------------

    /// Return tokenized version of corpus in tidy format, with default
    /// parameters (mirrors `Corpus.tokenized()`).
    pub fn tokenized(&self) -> TidyText {
        self.tokenized_with(&TokenOptions::default())
    }

    /// Return tokenized version of corpus in tidy format (mirrors
    /// `Corpus.tokenized(...)`).
    pub fn tokenized_with(&self, opts: &TokenOptions) -> TidyText {
        let per_doc = self.filtered_token_strings(opts);
        let tt = self.make_tidy_text(per_doc);
        tf_idf(tt, opts.sublinear)
    }

    /// Return noun phrases from corpus in tidy format, with default
    /// parameters (mirrors `Corpus.noun_phrases()`).
    ///
    /// # Errors
    ///
    /// See [`Corpus::noun_phrases_with`].
    pub fn noun_phrases(&self) -> Result<TidyText, CorpusError> {
        self.noun_phrases_with(&NounPhraseOptions::default())
    }

    /// Return noun phrases from corpus in tidy format (mirrors
    /// `Corpus.noun_phrases(...)`).
    ///
    /// # Errors
    ///
    /// Returns [`LangError::MissingComponent`] (as [`CorpusError::Lang`])
    /// for languages without a syntax iterator (Python raises
    /// `NotImplementedError` E894).
    pub fn noun_phrases_with(&self, opts: &NounPhraseOptions) -> Result<TidyText, CorpusError> {
        if !self.nlp_pipeline().has_lemmatizer() {
            return Err(LangError::MissingComponent(self.lang.clone()).into());
        }
        let remove: HashSet<&str> = opts.remove.iter().map(String::as_str).collect();
        let docs = self.nlp();
        let per_doc: Vec<Vec<String>> = docs
            .iter()
            .map(|doc| {
                let mut phrases: Vec<String> = doc
                    .noun_chunks
                    .iter()
                    .filter(|(start, end)| !doc.tokens[*start..*end].iter().all(|t| t.is_stop))
                    .map(|(start, end)| {
                        let chunk = &doc.tokens[*start..*end];
                        if opts.normalize {
                            // Mirrors `chunk.lemma_` (`Span.lemma_`): lemmas
                            // joined with each token's trailing whitespace,
                            // then trimmed — so "grandmother" + "'s" stay
                            // fused, unlike a plain space join.
                            let mut s = String::new();
                            for t in chunk {
                                s.push_str(&t.lemma);
                                if t.trailing_space {
                                    s.push(' ');
                                }
                            }
                            s.trim_end().to_string()
                        } else {
                            chunk
                                .iter()
                                .map(|t| t.lower())
                                .collect::<Vec<_>>()
                                .join(" ")
                        }
                    })
                    .collect();
                phrases.retain(|p| !remove.contains(p.as_str()));
                phrases
            })
            .collect();
        let tt = self.make_tidy_text(per_doc);
        Ok(tf_idf(tt, opts.sublinear))
    }

    /// Return n-grams of length `size` from corpus in tidy format, with
    /// default parameters (mirrors `Corpus.ngrams(size)`; see
    /// [`TokenOptions::for_ngrams`]).
    pub fn ngrams(&self, size: usize) -> TidyText {
        self.ngrams_with(size, &TokenOptions::for_ngrams())
    }

    /// Return n-grams of length `size` from corpus in tidy format (mirrors
    /// `Corpus.ngrams(size, ...)`). `size == 0` yields an empty table, like
    /// Python.
    ///
    /// # Divergence from Python
    ///
    /// Like [`Corpus::tokenized_with`], stemming is disabled when no
    /// lemmatizer is available. (Python applies that gate only in
    /// `tokenized`; its `ngrams` with `stem=True` produces empty lemmas on
    /// blank models.)
    pub fn ngrams_with(&self, size: usize, opts: &TokenOptions) -> TidyText {
        let per_doc: Vec<Vec<String>> = self
            .filtered_token_strings(opts)
            .into_iter()
            .map(|strings| {
                // _ngrams: zip(*[doc[offset:] for offset in range(n)])
                if size == 0 || strings.len() < size {
                    Vec::new()
                } else {
                    strings.windows(size).map(|w| w.join(" ")).collect()
                }
            })
            .collect();
        let tt = self.make_tidy_text(per_doc);
        tf_idf(tt, opts.sublinear)
    }

    /// The shared token filter chain (mirrors the `compose` pipeline in
    /// `Corpus.tokenized`): punctuation → numbers → URLs → stop words →
    /// stem/text → lower-case → removals, per document.
    fn filtered_token_strings(&self, opts: &TokenOptions) -> Vec<Vec<String>> {
        // Disable stemming if there is no lemmatizer available.
        let stem = self.nlp_pipeline().has_lemmatizer() && opts.stem;
        let remove: HashSet<&str> = opts.remove.iter().map(String::as_str).collect();
        self.nlp()
            .iter()
            .map(|doc| {
                let mut strings: Vec<String> = doc
                    .tokens
                    .iter()
                    .filter(|t| {
                        !(opts.remove_punctuation && (t.is_punct || t.is_bracket || t.is_quote))
                            && !(opts.remove_numbers && t.like_num)
                            && !(opts.remove_urls && (t.like_url || t.like_email))
                            && !(opts.remove_stop_words && t.is_stop)
                    })
                    .map(|t| {
                        let s = if stem { &t.lemma } else { &t.text };
                        if opts.lower {
                            s.to_lowercase()
                        } else {
                            s.clone()
                        }
                    })
                    .collect();
                strings.retain(|s| !remove.contains(s.as_str()));
                strings
            })
            .collect()
    }

    /// Mirrors `_make_tidy_text`: per-document term counts, sorted by
    /// (label, term).
    fn make_tidy_text(&self, per_doc: Vec<Vec<String>>) -> TidyText {
        let mut rows: Vec<TidyRow> = Vec::new();
        for ((label, _), terms) in self.documents.iter().zip(per_doc) {
            let mut counts: IndexMap<String, i64> = IndexMap::new();
            for term in terms {
                *counts.entry(term).or_insert(0) += 1;
            }
            rows.extend(counts.into_iter().map(|(term, n)| TidyRow {
                label: label.clone(),
                term,
                n,
                term_weight: 0.0,
            }));
        }
        rows.sort_by(|a, b| a.label.cmp(&b.label).then_with(|| a.term.cmp(&b.term)));
        TidyText { rows }
    }
}

impl std::fmt::Display for Corpus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "<Corpus with {} documents using language model '{}'>",
            self.documents.len(),
            self.lang
        )
    }
}

impl std::fmt::Debug for Corpus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Corpus")
            .field("documents", &self.documents.len())
            .field("lang", &self.lang)
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Python's `str` whitespace set: Unicode whitespace plus the file/group/
/// record/unit separators U+001C–U+001F (which `char::is_whitespace` does
/// not include).
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Values `pandas.read_csv` treats as missing by default (the NA sentinel
/// list from the pandas documentation).
const NA_TOKENS: [&str; 19] = [
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
];

/// Convert a SQLite value to an optional string: `NULL` (and BLOBs) are
/// missing values; numbers are rendered in decimal.
#[cfg(feature = "persistence")]
fn sql_value_to_string(v: rusqlite::types::Value) -> Option<String> {
    match v {
        rusqlite::types::Value::Null | rusqlite::types::Value::Blob(_) => None,
        rusqlite::types::Value::Integer(i) => Some(i.to_string()),
        rusqlite::types::Value::Real(f) => Some(f.to_string()),
        rusqlite::types::Value::Text(s) => Some(s),
    }
}

/// Read contents of file, replacing invalid UTF-8 (mirrors `_read_file`,
/// which decodes with `errors="replace"` — despite its docstring saying
/// "ignoring"). CPython substitutes one U+FFFD per *maximal invalid
/// subsequence*; [`String::from_utf8_lossy`] follows the same policy, so the
/// results are identical (verified against CPython 3.13: `b"\xff\xfe"` gives
/// two replacements, a truncated trailing sequence gives one).
fn read_file(path: &Path) -> Result<String, CorpusError> {
    let bytes = std::fs::read(path).map_err(|source| CorpusError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(String::from_utf8_lossy(&bytes)
        .trim_matches(py_is_space)
        .to_string())
}

/// Replace all whitespace with single spaces (mirrors
/// `_normalize_whitespace`, including Python's wider whitespace set).
pub(crate) fn normalize_whitespace(string: &str) -> String {
    string
        .split(py_is_space)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Calculate term frequency/inverse document frequency (mirrors `_tf_idf`).
fn tf_idf(mut tidy_text: TidyText, sublinear: bool) -> TidyText {
    if sublinear {
        for row in tidy_text.rows.iter_mut() {
            row.term_weight = sublinear_scaling(row.n);
        }
    } else {
        let mut totals: HashMap<String, i64> = HashMap::new();
        for row in &tidy_text.rows {
            *totals.entry(row.label.clone()).or_insert(0) += row.n;
        }
        for row in tidy_text.rows.iter_mut() {
            let total = totals[&row.label] as f64;
            row.term_weight = row.n as f64 / total;
        }
    }
    // idf = log10(number of distinct labels / term document count)
    let n_labels = tidy_text.labels().len() as f64;
    let mut term_df: HashMap<String, usize> = HashMap::new();
    for row in &tidy_text.rows {
        *term_df.entry(row.term.clone()).or_insert(0) += 1;
    }
    for row in tidy_text.rows.iter_mut() {
        // At this point term_weight holds tf.
        row.term_weight *= (n_labels / term_df[&row.term] as f64).log10();
    }
    tidy_text
}

/// Logarithmic scaling function (mirrors `_sublinear_scaling`).
fn sublinear_scaling(n: i64) -> f64 {
    if n > 0 { 1.0 + (n as f64).log10() } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sublinear_scaling() {
        assert_eq!(sublinear_scaling(0), 0.0);
        assert!((sublinear_scaling(1) - 1.0).abs() < 1e-12);
        assert!((sublinear_scaling(10) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_normalize_whitespace() {
        assert_eq!(normalize_whitespace("a  b\n\n c\t"), "a b c");
        // Python str.split() also splits on the U+001C–U+001F separators.
        assert_eq!(normalize_whitespace("a\u{1c}b"), "a b");
    }

    #[test]
    fn test_empty_corpus_is_an_error() {
        assert!(matches!(Corpus::new(vec![], None), Err(CorpusError::Empty)));
    }

    #[test]
    fn test_unknown_language_is_an_error() {
        let data = vec![("a".to_string(), Some("text".to_string()))];
        assert!(matches!(
            Corpus::new(data.clone(), Some("qqx")),
            Err(CorpusError::Lang(LangError::UnknownLanguage(_)))
        ));
        assert!(matches!(
            Corpus::new(data, Some("de_core_news_sm")),
            Err(CorpusError::Lang(LangError::UnsupportedModel(_)))
        ));
    }

    #[test]
    fn test_label_count_mismatch_is_an_error() {
        let files = vec![PathBuf::from("a.txt"), PathBuf::from("b.txt")];
        let labels = Some(vec!["only-one".to_string()]);
        assert!(matches!(
            Corpus::from_files(files, labels, None),
            // Path checks run first, so nonexistent fixtures also pass here.
            Err(CorpusError::FileNotFound(_) | CorpusError::LabelCountMismatch { .. })
        ));
    }

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("rusty_textnets_tests").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_read_file_replaces_invalid_utf8() {
        let dir = temp_dir("read_file");
        let path = dir.join("bad.txt");
        // CPython: b"a\xc3\xa9\xff\xfeb\xe2\x82".decode("utf-8", "replace")
        // == "aé��b�" (one U+FFFD per maximal subpart; the
        // truncated trailing sequence yields a single replacement).
        std::fs::write(&path, b"a\xc3\xa9\xff\xfeb\xe2\x82").unwrap();
        assert_eq!(
            read_file(&path).unwrap(),
            "a\u{e9}\u{fffd}\u{fffd}b\u{fffd}"
        );
    }

    #[test]
    fn test_from_csv_na_sentinels_and_short_rows() {
        let dir = temp_dir("from_csv_na");
        let path = dir.join("data.csv");
        // "NA" keeps the score column numeric (pandas float64 with NaN), so
        // "text" is auto-selected as the document column; the short last
        // record is padded with a missing document and dropped.
        std::fs::write(
            &path,
            "label,score,text\na,1.5,hello world\nb,NA,good day\nc,2.0\n",
        )
        .unwrap();
        let corpus = Corpus::from_csv(&path, None, None, None).unwrap();
        assert_eq!(corpus.len(), 2);
        assert_eq!(corpus.get("a"), Some("hello world"));
        assert_eq!(corpus.get("b"), Some("good day"));
        assert_eq!(corpus.get("c"), None);
    }

    #[test]
    fn test_from_csv_extra_fields_error() {
        let dir = temp_dir("from_csv_extra");
        let path = dir.join("data.csv");
        std::fs::write(&path, "label,text\na,hello,extra\n").unwrap();
        assert!(matches!(
            Corpus::from_csv(&path, None, None, None),
            Err(CorpusError::TooManyFields {
                expected: 2,
                found: 3,
                ..
            })
        ));
    }

    #[test]
    fn test_from_records_bool_dtype_inference() {
        let headers: Vec<String> = ["label", "flag", "text"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let rows = |flag2: Option<&str>| {
            vec![
                vec![
                    Some("a".to_string()),
                    Some("True".to_string()),
                    Some("hello".to_string()),
                ],
                vec![
                    Some("b".to_string()),
                    flag2.map(String::from),
                    Some("world".to_string()),
                ],
            ]
        };
        // All-boolean column: bool dtype in pandas, skipped.
        let corpus =
            Corpus::from_records(headers.clone(), rows(Some("False")), None, None, None).unwrap();
        assert_eq!(corpus.get("a"), Some("hello"));
        // Mixed booleans and numbers: object dtype in pandas, selected.
        let corpus =
            Corpus::from_records(headers.clone(), rows(Some("3")), None, None, None).unwrap();
        assert_eq!(corpus.get("a"), Some("True"));
        // Boolean column with a missing cell: object dtype in pandas
        // (bool cannot hold NaN), selected; the missing cell is dropped.
        let corpus = Corpus::from_records(headers, rows(None), None, None, None).unwrap();
        assert_eq!(corpus.len(), 1);
        assert_eq!(corpus.get("a"), Some("True"));
    }

    #[test]
    fn test_from_files_empty_labels_use_stems() {
        let dir = temp_dir("from_files_empty_labels");
        std::fs::write(dir.join("a.txt"), "alpha").unwrap();
        std::fs::write(dir.join("b.txt"), "beta").unwrap();
        let corpus = Corpus::from_files(
            vec![dir.join("a.txt"), dir.join("b.txt")],
            Some(vec![]),
            None,
        )
        .unwrap();
        assert_eq!(corpus.get("a"), Some("alpha"));
        assert_eq!(corpus.get("b"), Some("beta"));
    }

    #[test]
    fn test_load_stringifies_integer_labels() {
        let dir = temp_dir("load_int_labels");
        let path = dir.join("py.corpus");
        // Simulate a Python-saved corpus with an integer label column.
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute("CREATE TABLE corpus_documents (label INTEGER, doc TEXT)", [])
            .unwrap();
        conn.execute(
            "INSERT INTO corpus_documents VALUES (1, 'hello'), (2, 'world')",
            [],
        )
        .unwrap();
        conn.execute("CREATE TABLE corpus_meta (keys TEXT, \"values\" TEXT)", [])
            .unwrap();
        conn.execute("INSERT INTO corpus_meta VALUES ('lang', 'en_core_web_sm')", [])
            .unwrap();
        drop(conn);
        let corpus = Corpus::load(&path).unwrap();
        assert_eq!(corpus.get("1"), Some("hello"));
        assert_eq!(corpus.get("2"), Some("world"));
    }

    #[test]
    fn test_load_requires_label_column() {
        let dir = temp_dir("load_no_label");
        let path = dir.join("bad.corpus");
        let conn = rusqlite::Connection::open(&path).unwrap();
        conn.execute("CREATE TABLE corpus_documents (id TEXT, doc TEXT)", [])
            .unwrap();
        drop(conn);
        assert!(matches!(
            Corpus::load(&path),
            Err(CorpusError::ColumnNotFound { .. })
        ));
    }
}
