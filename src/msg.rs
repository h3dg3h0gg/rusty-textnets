//! Console messages with counters, mirroring the `wasabi` printer used by
//! Python textnets.
//!
//! Messages are written to **stderr** — a deliberate deviation from wasabi,
//! which prints to stdout — so library chatter never corrupts data a caller
//! pipes through stdout. Output can be suppressed entirely with
//! [`set_quiet`]; counters keep accumulating either way.
//!
//! The Python test suite asserts on `msg.counts["info"]` / `msg.counts["warn"]`,
//! so the Rust port keeps the same counting behaviour. Counts are global and
//! cumulative, like wasabi's singleton `Printer`; tests can snapshot them with
//! [`counts`] and compare deltas, or clear them with [`reset`].

use std::collections::HashMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Global message counters. Plain data that cannot be left in an invalid
/// state, so accessors recover from lock poisoning instead of panicking.
static COUNTS: RwLock<Option<HashMap<&'static str, usize>>> = RwLock::new(None);

/// When true, messages bump counters but nothing is printed.
static QUIET: AtomicBool = AtomicBool::new(false);

/// Suppress (or re-enable) console output for all messages.
///
/// While quiet, [`info`], [`warn`], [`good`], and [`fail`] still bump the
/// counters (so [`counts`] snapshots and delta assertions keep working) but
/// print nothing. Intended for embedders that do not want library output on
/// stderr — the equivalent of setting `no_print` on Python wasabi's printer.
pub fn set_quiet(quiet: bool) {
    QUIET.store(quiet, Ordering::Relaxed);
}

/// Whether console output is currently suppressed (see [`set_quiet`]).
pub fn is_quiet() -> bool {
    QUIET.load(Ordering::Relaxed)
}

fn bump(kind: &'static str) {
    let mut guard = COUNTS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let map = guard.get_or_insert_with(HashMap::new);
    *map.entry(kind).or_insert(0) += 1;
}

fn emit(prefix: char, kind: &'static str, text: &str) {
    bump(kind);
    if !is_quiet() {
        eprintln!("{prefix} {text}");
    }
}

/// Print an informational message to stderr (mirrors `wasabi.msg.info`).
pub fn info(text: impl AsRef<str>) {
    emit('\u{2139}', "info", text.as_ref());
}

/// Print a warning message to stderr (mirrors `wasabi.msg.warn`).
pub fn warn(text: impl AsRef<str>) {
    emit('\u{26a0}', "warn", text.as_ref());
}

/// Print a success message to stderr (mirrors `wasabi.msg.good`).
pub fn good(text: impl AsRef<str>) {
    emit('\u{2714}', "good", text.as_ref());
}

/// Print a failure message to stderr (mirrors `wasabi.msg.fail`).
pub fn fail(text: impl AsRef<str>) {
    emit('\u{2718}', "fail", text.as_ref());
}

/// Snapshot of the message counts so far (mirrors `wasabi.msg.counts`).
pub fn counts() -> HashMap<&'static str, usize> {
    COUNTS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
        .unwrap_or_default()
}

/// Count for a single message kind (`"info"`, `"warn"`, `"good"`, `"fail"`).
pub fn count(kind: &str) -> usize {
    COUNTS
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|m| m.get(kind).copied())
        .unwrap_or(0)
}

/// Clear all message counters.
///
/// For tests and embedders that want to track counts from a clean slate
/// instead of snapshotting deltas. Note the counters are process-global:
/// resetting them affects every thread.
pub fn reset() {
    let mut guard = COUNTS
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *guard = None;
}
