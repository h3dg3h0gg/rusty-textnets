//! Implements configuration parameter features.
//!
//! Mirrors `textnets.config`. Global parameters control edge-weight tuning,
//! community detection resolution, the random seed, the figure size, and the
//! default language model.
//!
//! ```
//! use rusty_textnets as tn;
//! tn::params_mut(|p| { p.lang = "de".into(); p.autodownload = true; });
//! let _seed = tn::params().seed;
//! ```

use std::collections::HashMap;
#[cfg(feature = "persistence")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::{PoisonError, RwLock};

use rand::Rng;
use serde_json::Value;

use crate::msg;

/// An error from saving or loading global parameters.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// A supplied path does not exist.
    #[error("file '{}' does not exist", .0.display())]
    FileNotFound(PathBuf),
    /// A database error while loading or saving.
    #[cfg(feature = "persistence")]
    #[error("database error")]
    Sqlite(#[from] rusqlite::Error),
    /// The stored parameters are not valid JSON.
    #[error("malformed parameters in save file")]
    InvalidParams(#[from] serde_json::Error),
}

/// Container for global parameters.
///
/// Mirrors the Python `tn.params` dict:
///
/// | Key                     | Default            | Meaning |
/// |-------------------------|--------------------|---------|
/// | `autodownload`          | `false`            | Attempt to download required language models |
/// | `figsize`               | `(16, 9)`          | Figure size for plots (*inert in this port*) |
/// | `lang`                  | `"en_core_web_sm"` | Default language model |
/// | `progress_bar`          | `true`             | Enable progress events for long-running tasks |
/// | `resolution_parameter`  | `0.1`              | Resolution γ for community detection |
/// | `seed`                  | random 0..=10000   | RNG seed for reproducible results |
/// | `tuning_parameter`      | `0.5`              | Tuning α for inverse edge weights |
///
/// `figsize` has no effect in the Rust port (plotting is out of scope); it
/// is kept so parameter files remain interchangeable with Python textnets.
/// `progress_bar` gates progress reporting: when `true` (the default),
/// long-running operations emit events to a registered
/// [`progress`](crate::progress) observer; there is no built-in bar.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// If true, textnets should attempt to download required language models.
    pub autodownload: bool,
    /// Figure size for plots.
    ///
    /// Inert in the Rust port (plotting is out of scope); retained for
    /// parameter-file compatibility with Python.
    pub figsize: (f64, f64),
    /// Default language model to use.
    pub lang: String,
    /// If true (the default), long-running tasks emit progress events to a
    /// registered [`progress`](crate::progress) observer; setting it false
    /// suppresses those events even when an observer is registered
    /// (mirroring Python's `progress_bar` switch). There is no built-in
    /// progress bar. To silence console *messages* (info/warn), use
    /// [`msg::set_quiet`](crate::msg::set_quiet) instead.
    pub progress_bar: bool,
    /// Resolution parameter (γ) for community detection (Reichardt & Bornholdt
    /// 2006; Traag et al. 2019).
    pub resolution_parameter: f64,
    /// Seed for the random number generator, for reproducible graph layouts
    /// and community detection.
    pub seed: u64,
    /// Tuning parameter (α) for inverse edge weights (Opsahl et al. 2010).
    pub tuning_parameter: f64,
}

impl Default for Params {
    /// Build the default parameter set.
    ///
    /// Note that every call draws a **fresh random `seed`** (mirroring
    /// Python, which draws `random.randint(0, 10_000)` at import time), so
    /// two `Params::default()` values are almost never equal. Set `seed`
    /// explicitly for reproducible results.
    fn default() -> Self {
        let mut rng = rand::thread_rng();
        Self {
            autodownload: false,
            figsize: (16.0, 9.0),
            lang: "en_core_web_sm".to_string(),
            progress_bar: true,
            resolution_parameter: 0.1,
            // Python: random.randint(0, 10_000) — inclusive on both ends.
            seed: rng.gen_range(0..=10_000),
            tuning_parameter: 0.5,
        }
    }
}

impl Params {
    /// Set a parameter by key from a JSON value, mirroring
    /// `TextnetsConfiguration.__setitem__` (unknown keys warn and are
    /// skipped).
    ///
    /// A value of the wrong shape for a known key also warns and is skipped
    /// (Python's untyped dict would store it as-is; the typed Rust struct
    /// cannot).
    pub fn set(&mut self, key: &str, value: Value) {
        let valid = match key {
            "autodownload" => match value.as_bool() {
                Some(b) => {
                    self.autodownload = b;
                    true
                }
                None => false,
            },
            "figsize" => {
                let pair = value.as_array().and_then(|arr| match arr.as_slice() {
                    [w, h] => Some((w.as_f64()?, h.as_f64()?)),
                    _ => None,
                });
                match pair {
                    Some(p) => {
                        self.figsize = p;
                        true
                    }
                    None => false,
                }
            }
            "lang" => match value.as_str() {
                Some(s) => {
                    self.lang = s.to_string();
                    true
                }
                None => false,
            },
            "progress_bar" => match value.as_bool() {
                Some(b) => {
                    self.progress_bar = b;
                    true
                }
                None => false,
            },
            "resolution_parameter" => match value.as_f64() {
                Some(f) => {
                    self.resolution_parameter = f;
                    true
                }
                None => false,
            },
            "seed" => match value.as_u64() {
                Some(s) => {
                    self.seed = s;
                    true
                }
                None => false,
            },
            "tuning_parameter" => match value.as_f64() {
                Some(f) => {
                    self.tuning_parameter = f;
                    true
                }
                None => false,
            },
            _ => {
                // Python: warn(f"Parameter '{key}' not known. Skipping.")
                msg::warn(format!("Parameter '{key}' not known. Skipping."));
                return;
            }
        };
        if !valid {
            msg::warn(format!("Ignoring invalid value for parameter '{key}'."));
        }
    }

    /// Get all parameters as a JSON map (mirrors dict semantics).
    pub fn as_map(&self) -> HashMap<String, Value> {
        let mut m = HashMap::new();
        m.insert("autodownload".into(), Value::Bool(self.autodownload));
        m.insert(
            "figsize".into(),
            serde_json::json!([self.figsize.0, self.figsize.1]),
        );
        m.insert("lang".into(), Value::String(self.lang.clone()));
        m.insert("progress_bar".into(), Value::Bool(self.progress_bar));
        m.insert(
            "resolution_parameter".into(),
            serde_json::json!(self.resolution_parameter),
        );
        m.insert("seed".into(), serde_json::json!(self.seed));
        m.insert(
            "tuning_parameter".into(),
            serde_json::json!(self.tuning_parameter),
        );
        m
    }

    /// Save parameters to file (mirrors `TextnetsConfiguration.save`).
    ///
    /// The file is a SQLite database with a `params` table holding a JSON
    /// document per save.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Sqlite`] if the file cannot be written.
    #[cfg(feature = "persistence")]
    pub fn save(&self, target: impl AsRef<Path>) -> Result<(), ConfigError> {
        let conn = rusqlite::Connection::open(target.as_ref())?;
        conn.execute("CREATE TABLE IF NOT EXISTS params(data json)", [])?;
        let data = serde_json::to_string(&self.as_map()).expect("params serialize to JSON");
        conn.execute("INSERT INTO params VALUES (?1)", [data])?;
        Ok(())
    }

    /// Load parameters from file, updating self (mirrors
    /// `TextnetsConfiguration.load`). Unknown keys warn and are skipped,
    /// like Python.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::FileNotFound`] if the path does not exist
    /// (Python raises `FileNotFoundError`), [`ConfigError::Sqlite`] for
    /// database errors, and [`ConfigError::InvalidParams`] for a corrupt
    /// parameter document.
    #[cfg(feature = "persistence")]
    pub fn load(&mut self, source: impl AsRef<Path>) -> Result<(), ConfigError> {
        let source = source.as_ref();
        if !source.exists() {
            return Err(ConfigError::FileNotFound(source.to_path_buf()));
        }
        let conn = rusqlite::Connection::open(source)?;
        let ser: String = conn.query_row(
            "SELECT rowid, * FROM params ORDER BY rowid DESC LIMIT 1",
            [],
            |row| row.get(1),
        )?;
        let map: HashMap<String, Value> = serde_json::from_str(&ser)?;
        for (k, v) in map {
            self.set(&k, v);
        }
        msg::info(format!(
            "Updated parameters with values loaded from '{}'.",
            source.display()
        ));
        Ok(())
    }
}

/// Global parameters instance (mirrors the module-level `params`).
///
/// The lock only ever guards plain data that cannot be left in an invalid
/// state, so the accessors below recover from lock poisoning instead of
/// propagating panics from unrelated threads.
static PARAMS: RwLock<Option<Params>> = RwLock::new(None);

/// Get a snapshot clone of the current global parameters.
///
/// The returned value is a *copy*: mutating it has no effect on the global
/// configuration. Use [`params_mut`] or [`set_params`] to change globals.
pub fn params() -> Params {
    {
        let guard = PARAMS.read().unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = guard.as_ref() {
            return p.clone();
        }
    }
    // Initialize on first access so the random seed is stable afterwards.
    let mut guard = PARAMS.write().unwrap_or_else(PoisonError::into_inner);
    guard.get_or_insert_with(Params::default).clone()
}

/// Overwrite the global parameters.
pub fn set_params(new: Params) {
    let mut guard = PARAMS.write().unwrap_or_else(PoisonError::into_inner);
    *guard = Some(new);
}

/// Mutate the global parameters via a closure.
///
/// # Deadlocks
///
/// The closure runs while the (non-reentrant) global parameter lock is
/// held. Calling [`params`], [`set_params`], or [`params_mut`] from inside
/// the closure — directly, or through any library function that reads the
/// global parameters (most corpus and graph operations do) — deadlocks.
/// Restrict the closure to plain field updates:
///
/// ```
/// rusty_textnets::params_mut(|p| p.resolution_parameter = 0.2);
/// # rusty_textnets::params_mut(|p| p.resolution_parameter = 0.1);
/// ```
pub fn params_mut<F: FnOnce(&mut Params)>(f: F) {
    let mut guard = PARAMS.write().unwrap_or_else(PoisonError::into_inner);
    f(guard.get_or_insert_with(Params::default));
}

/// Initialize the random seed (mirrors `init_seed()`).
///
/// Python seeds the global `random` module for igraph layouts; the Rust port
/// has no global RNG, so this returns the seed for callers that construct
/// their own RNG.
pub fn init_seed() -> u64 {
    params().seed
}
