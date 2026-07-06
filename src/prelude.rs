//! Convenience prelude: import everything needed for typical usage.
//!
//! ```
//! use rusty_textnets::prelude::*;
//! ```

pub use crate::config::{ConfigError, Params, init_seed, params, params_mut, set_params};
pub use crate::corpus::{
    Corpus, CorpusError, LANGS, NounPhraseOptions, TidyRow, TidyText, TokenOptions,
};
pub use crate::examples::{digitalisierung, moon_landing, moon_landing_corpus};
pub use crate::graph::{AttrValue, Graph};
pub use crate::lang::LangError;
pub use crate::progress::{ProgressObserver, Task, clear_observer, set_observer};
pub use crate::network::{
    BiadjacencyMatrix, BipartiteRankOptions, ClusterNodes, DOC, DocAttrs, NetworkError, NodeType,
    Normalizer, ProjectedTextnet, TERM, Textnet, TextnetOptions, bipartite_rank, disparity_filter,
    giant_component, matrix_from_tidy_text, textual_spanning,
};
#[cfg(feature = "persistence")]
pub use crate::{load_corpus, load_textnet};
pub use crate::savefig;
