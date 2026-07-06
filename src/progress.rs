//! Optional progress reporting for long-running operations.
//!
//! The Python library renders a `tqdm` progress bar while running the NLP
//! pipeline and while extracting a network backbone. A library crate should
//! not hard-code a specific bar (nor pull in a rendering dependency), so
//! this port emits progress *events* to an optional, process-global
//! observer instead — the same pattern the `log` and `tracing` facades use.
//! The caller decides how (or whether) to render them.
//!
//! By default no observer is registered and progress reporting is a no-op
//! with negligible overhead. Register one with [`set_observer`]:
//!
//! ```
//! use std::sync::Arc;
//! use std::sync::atomic::{AtomicUsize, Ordering};
//! use rusty_textnets::progress::{self, ProgressObserver, Task};
//!
//! #[derive(Default)]
//! struct Counter(AtomicUsize);
//! impl ProgressObserver for Counter {
//!     fn advance(&self, _task: Task, done: usize, _total: usize) {
//!         self.0.store(done, Ordering::Relaxed);
//!     }
//! }
//!
//! progress::set_observer(Arc::new(Counter::default()));
//! // ... run corpus.tokenized(), projected.alpha_cut(0.4), etc. ...
//! progress::clear_observer();
//! ```
//!
//! Emission is additionally gated by the global `progress_bar` parameter
//! (see [`crate::Params`]): setting it to `false` suppresses all events even
//! when an observer is registered, mirroring Python's `progress_bar` switch.
//!
//! An `indicatif::ProgressBar` (or any other renderer) plugs in the same
//! way: create it in [`ProgressObserver::start`], advance it in
//! [`ProgressObserver::advance`], and finish it in
//! [`ProgressObserver::finish`].

use std::sync::{Arc, PoisonError, RwLock};

/// A long-running operation that reports progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Task {
    /// Running the NLP pipeline over the corpus documents
    /// ([`Corpus::nlp`](crate::Corpus) and everything built on it:
    /// `tokenized`, `noun_phrases`, `ngrams`).
    Nlp,
    /// Computing disparity-filter edge significances for backbone
    /// extraction ([`disparity_filter`](crate::disparity_filter) /
    /// `ProjectedTextnet::alpha_cut`).
    Backbone,
}

impl Task {
    /// A short human-readable label for the task, suitable as a progress-bar
    /// message.
    pub fn label(self) -> &'static str {
        match self {
            Task::Nlp => "Processing documents",
            Task::Backbone => "Extracting backbone",
        }
    }
}

/// Receiver of progress events from long-running operations.
///
/// All methods have no-op defaults, so an implementer overrides only what it
/// needs. The observer is stored behind an `Arc` and may be called
/// concurrently from multiple threads (the NLP pipeline runs documents in
/// parallel), so methods take `&self`; use atomics or a mutex for any
/// mutable state. `done` in [`advance`](Self::advance) is the running count
/// of completed items (monotonically increasing from 1 to `total`), so a
/// renderer can set its position to `done` directly rather than
/// incrementing — this stays correct even though parallel workers report
/// slightly out of order.
pub trait ProgressObserver: Send + Sync {
    /// A `task` processing `total` items is starting.
    fn start(&self, task: Task, total: usize) {
        let _ = (task, total);
    }

    /// `done` of `total` items have completed.
    fn advance(&self, task: Task, done: usize, total: usize) {
        let _ = (task, done, total);
    }

    /// The `task` has finished (also called if the operation unwinds).
    fn finish(&self, task: Task) {
        let _ = task;
    }
}

static OBSERVER: RwLock<Option<Arc<dyn ProgressObserver>>> = RwLock::new(None);

/// Register a global progress observer, replacing any previous one.
pub fn set_observer(observer: Arc<dyn ProgressObserver>) {
    *OBSERVER.write().unwrap_or_else(PoisonError::into_inner) = Some(observer);
}

/// Remove the global progress observer (progress reporting becomes a no-op).
pub fn clear_observer() {
    *OBSERVER.write().unwrap_or_else(PoisonError::into_inner) = None;
}

/// The current observer, if one is registered *and* the global
/// `progress_bar` parameter is enabled. Read once at the start of an
/// operation, not per item.
fn active_observer() -> Option<Arc<dyn ProgressObserver>> {
    if !crate::config::params().progress_bar {
        return None;
    }
    OBSERVER
        .read()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// A live progress reporter for a single operation. Emits `start` on
/// creation, `advance` per [`advance`](Self::advance) call, and `finish`
/// when dropped (including on unwind). Construct with [`reporter`]; the
/// operation code stays a cheap `Option` check when no observer is active.
pub(crate) struct Reporter {
    observer: Arc<dyn ProgressObserver>,
    task: Task,
    total: usize,
}

impl Reporter {
    /// Report that `done` items (of `total`) have completed.
    pub(crate) fn advance(&self, done: usize) {
        self.observer.advance(self.task, done, self.total);
    }
}

impl Drop for Reporter {
    fn drop(&mut self) {
        self.observer.finish(self.task);
    }
}

/// Begin reporting a `task` over `total` items, returning `None` (a no-op)
/// when no observer is active. Calls the observer's `start` immediately;
/// `finish` fires when the returned [`Reporter`] is dropped.
pub(crate) fn reporter(task: Task, total: usize) -> Option<Reporter> {
    let observer = active_observer()?;
    observer.start(task, total);
    Some(Reporter {
        observer,
        task,
        total,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // Serializes the tests in this module: they share the process-global
    // observer, and the harness runs them on parallel threads.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[derive(Default)]
    struct Recorder {
        events: Mutex<Vec<String>>,
    }

    impl ProgressObserver for Recorder {
        fn start(&self, task: Task, total: usize) {
            self.events
                .lock()
                .unwrap()
                .push(format!("start:{}:{total}", task.label()));
        }
        fn advance(&self, _task: Task, done: usize, total: usize) {
            self.events
                .lock()
                .unwrap()
                .push(format!("advance:{done}/{total}"));
        }
        fn finish(&self, task: Task) {
            self.events.lock().unwrap().push(format!("finish:{}", task.label()));
        }
    }

    #[test]
    fn reporter_emits_start_advance_finish_in_order() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let rec = Arc::new(Recorder::default());
        set_observer(rec.clone());
        {
            let r = reporter(Task::Nlp, 3).expect("observer active");
            r.advance(1);
            r.advance(2);
            r.advance(3);
        } // drop -> finish
        clear_observer();
        let events = rec.events.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                "start:Processing documents:3",
                "advance:1/3",
                "advance:2/3",
                "advance:3/3",
                "finish:Processing documents",
            ]
        );
    }

    #[test]
    fn no_observer_is_a_noop() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        clear_observer();
        assert!(reporter(Task::Backbone, 5).is_none());
    }

    #[test]
    fn progress_bar_param_gates_emission() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        set_observer(Arc::new(Recorder::default()));
        let prev = crate::config::params().progress_bar;
        crate::config::params_mut(|p| p.progress_bar = false);
        assert!(reporter(Task::Nlp, 2).is_none(), "disabled param must suppress");
        crate::config::params_mut(|p| p.progress_bar = prev);
        clear_observer();
    }

    /// End-to-end: the real `disparity_filter` wiring drives the observer
    /// (start → one advance per edge → finish). No test in the library
    /// binary triggers the NLP or backbone paths, so the global observer is
    /// exclusive to these serialized tests.
    #[test]
    fn disparity_filter_reports_per_edge() {
        use crate::graph::Graph;
        use crate::network::{NodeType, disparity_filter};

        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let mut g = Graph::new();
        for i in 0..3 {
            g.add_node(format!("n{i}"), NodeType::Term);
        }
        g.add_edge(0, 1, 1.0);
        g.add_edge(1, 2, 1.0);
        g.add_edge(0, 2, 1.0); // triangle: 3 edges

        let rec = Arc::new(Recorder::default());
        set_observer(rec.clone());
        let _ = disparity_filter(&g);
        clear_observer();

        let events = rec.events.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                "start:Extracting backbone:3",
                "advance:1/3",
                "advance:2/3",
                "advance:3/3",
                "finish:Extracting backbone",
            ]
        );
    }
}
