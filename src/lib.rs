//! `oms-dev-tools` — Opt-in model benchmarks, pure-Rust word prediction, redacted live
//! diagnostics, and offline deterministic renderer gallery snapshots for OMS.
//!
//! # Architectural & Security Guarantees
//! - `#![forbid(unsafe_code)]`: zero `unsafe` blocks, zero Apple `AppKit` FFI, and zero
//!   process-global mutable statics.
//! - Mandatory `oms-redaction-kernel` pass over every byte written or emitted by
//!   [`DebugReportBundle`], [`RawSseRingBuffer`], and [`SystemPromptDump`].
//! - All model benchmarks run strictly through [`oms_sdk::Provider`] under explicit
//!   bounded concurrency, token, timeout, and request budgets.
//! - Gallery snapshot rendering and smoke tests operate strictly offline using an
//!   injected [`oms_sdk::Clock`].

#![forbid(unsafe_code)]

pub mod bench;
pub mod diagnostics;
pub mod error;
pub mod gallery;
mod num;
pub mod predict;

pub use self::{
    bench::{
        BenchBudget, BenchMetrics, IfBenchConfig, IfBenchReport, IfBenchRunner,
        InstantMonotonicClock, ManualMonotonicClock, MonotonicClock, SizeBenchConfig,
        SizeBenchReport, SizeBenchRunner, ThroughputBenchConfig, ThroughputBenchReport,
        ThroughputBenchRunner, WmBenchConfig, WmBenchReport, WmBenchRunner,
    },
    diagnostics::{
        DebugReportBundle, DiagnosticRedactor, LicenseReport, RawSseRingBuffer,
        RenderRepaintProfiler, Sigusr2DebugHandler, SmokeTestRunner, SystemPromptDump,
    },
    error::DevToolsError,
    gallery::{
        GalleryCatalog, GalleryCatalogLimits, GalleryFixture, GalleryRenderOptions,
        render_gallery_snapshots,
    },
    predict::{
        NgramModelLimits, NgramParams, NgramPredictor, PredictCompareHarness, PredictQuery,
        PredictSuggestion, ProseBlender, WebPrior, WebPriorLimits, WordPredictor,
    },
};
