# oms-dev-tools

Opt-in developer diagnostics, model benchmarking, word-prediction, and offline renderer gallery library for OMS.

## Modules

- **`bench`**: Model benchmarking suites over `oms_sdk::Provider` with strict request budgets, deadlines, and bounded concurrency:
  - `ThroughputBenchRunner` (chat, prefill, generation, and mixed throughput profiles)
  - `IfBenchRunner` (multi-turn character-array instruction-following benchmark)
  - `WmBenchRunner` (exponential-doubling + bisection working-memory span benchmark)
  - `SizeBenchRunner` (stratified factual + verbatim parameter-capacity benchmark)
  - `BenchMetrics` (`ttft_ms`, `tps`, `score`) and distribution statistics
- **`predict`**: Pure-Rust, instance-scoped word completion and evaluation:
  - `NgramPredictor` (interpolated absolute-discounting trigram model, optional instance-scoped `WebPrior`, prompt-local decaying cache, session topic cache, vocabulary hygiene, and bounded snapshot persistence)
  - `ProseBlender` (confidence-weighted blending across multiple word predictors)
  - `PredictCompareHarness` (side-by-side non-mutating engine comparison and offline replay evaluation)
- **`diagnostics`**: Redacted live debugging and release verification utilities:
  - `DebugReportBundle` (bounded `.tar.gz` diagnostic archive with owner-only atomic writes)
  - `RawSseRingBuffer` (bounded FIFO ring buffer with tool-schema compaction and head/tail elision)
  - `Sigusr2DebugHandler` (instance-scoped file protocol and Unix `SIGUSR2` trigger handling)
  - `RenderRepaintProfiler` (transcript open/replay/paint/repaint frame latency profiler)
  - `SystemPromptDump` (base system prompt and tool prompt exporter)
  - `LicenseReport` (license and third-party notices formatter)
  - `SmokeTestRunner` (offline deterministic self-check suite runner)
- **`gallery`**: Offline deterministic visual snapshot catalog:
  - `GalleryFixture`, `GalleryCatalog`, and `render_gallery_snapshots` with injected `Clock`

## Security & Architectural Guarantees

- `#![forbid(unsafe_code)]` across the entire crate; zero Apple AppKit FFI and zero process-global mutable statics.
- Every byte persisted or emitted by `DebugReportBundle`, `RawSseRingBuffer`, and `SystemPromptDump` passes through the formally verified `oms-redaction-kernel` before leaving memory or hitting disk.
- All benchmark traffic executes exclusively through `oms_sdk::Provider` with explicit concurrency, token, timeout, and total-request caps.
- Gallery snapshots and smoke tests operate strictly offline with an injectable `oms_sdk::Clock`.
