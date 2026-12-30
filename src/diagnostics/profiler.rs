//! Render-repaint latency and function-sample profiler (`oms render --timing --repaint N`).
//!
//! Uses an injected [`Clock`] so frame timing and report timestamps are 100% deterministic
//! offline (`CS-51`, `CS-52`), enforces strict sample caps (`CS-37`), and sanitizes all
//! untrusted labels via [`sanitize_terminal_text`].

use std::sync::Arc;

use oms_sdk::{Clock, SystemClock, sanitize_terminal_text};
use serde::{Deserialize, Serialize};

use crate::{
    error::DevToolsError,
    num::{u64_to_f64, usize_to_f64, usize_to_u64_sat},
};

/// Default maximum repaint frame samples retained by [`RenderRepaintProfiler`].
pub const DEFAULT_MAX_REPAINT_FRAMES: usize = 2_048;

/// Default maximum function profile samples retained by [`RenderRepaintProfiler`].
pub const DEFAULT_MAX_FUNCTION_SAMPLES: usize = 4_096;

/// Hard upper bound on frame samples (`CS-37`).
pub const MAX_REPAINT_FRAMES_LIMIT: usize = 16_384;

/// Hard upper bound on function samples (`CS-37`).
pub const MAX_FUNCTION_SAMPLES_LIMIT: usize = 32_768;

/// Bounds governing [`RenderRepaintProfiler`] memory consumption (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepaintProfilerLimits {
    pub max_frames: usize,
    pub max_function_samples: usize,
}

impl Default for RepaintProfilerLimits {
    fn default() -> Self {
        Self {
            max_frames: DEFAULT_MAX_REPAINT_FRAMES,
            max_function_samples: DEFAULT_MAX_FUNCTION_SAMPLES,
        }
    }
}

impl RepaintProfilerLimits {
    /// Validate limits fail-closed.
    pub fn validate(&self) -> Result<(), DevToolsError> {
        if self.max_frames == 0 || self.max_frames > MAX_REPAINT_FRAMES_LIMIT {
            return Err(DevToolsError::InvalidConfig {
                field: "max_frames",
                reason: format!("must be in 1..={MAX_REPAINT_FRAMES_LIMIT}"),
            });
        }
        if self.max_function_samples == 0 || self.max_function_samples > MAX_FUNCTION_SAMPLES_LIMIT
        {
            return Err(DevToolsError::InvalidConfig {
                field: "max_function_samples",
                reason: format!("must be in 1..={MAX_FUNCTION_SAMPLES_LIMIT}"),
            });
        }
        Ok(())
    }
}

/// Measured cost of one full-scrollback repaint frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameSample {
    pub frame_index: u32,
    pub duration_ms: u64,
    pub bytes_written: usize,
    pub write_calls: usize,
}

/// Self-time profile sample for one call-graph function node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionSample {
    pub function_name: String,
    pub location: String,
    pub self_time_us: u64,
    pub hit_count: u64,
}

/// Distribution summary across recorded repaint frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepaintStats {
    pub count: usize,
    pub avg_ms: f64,
    pub min_ms: u64,
    pub p50_ms: u64,
    pub p95_ms: u64,
    pub max_ms: u64,
    pub bytes_per_frame: usize,
}

/// Structured timing report emitted by [`RenderRepaintProfiler::finish`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderRepaintReport {
    pub session_label: String,
    pub viewport_cols: u16,
    pub viewport_rows: u16,
    pub entry_count: usize,
    pub message_count: usize,
    pub transcript_rows: usize,
    pub open_ms: u64,
    pub replay_ms: u64,
    pub paint_ms: u64,
    pub paint_bytes: usize,
    pub paint_writes: usize,
    pub captured_at_unix_ms: u64,
    pub frames: Vec<FrameSample>,
    pub repaint_stats: Option<RepaintStats>,
    pub top_functions: Vec<FunctionSample>,
}

impl RenderRepaintReport {
    /// Render a sanitized Markdown summary suitable for bug-report bundles and LLM diagnosis.
    pub fn to_markdown(&self) -> String {
        let label = sanitize_terminal_text(&self.session_label);
        let mut lines = vec![
            "# Render Repaint Profile".to_owned(),
            String::new(),
            format!("- Session: `{label}`"),
            format!(
                "- Viewport: `{}x{}` ({} entries, {} messages, {} transcript rows)",
                self.viewport_cols,
                self.viewport_rows,
                self.entry_count,
                self.message_count,
                self.transcript_rows
            ),
            format!("- Open: `{} ms`", self.open_ms),
            format!("- Replay: `{} ms`", self.replay_ms),
            format!(
                "- Paint: `{} ms` ({} bytes, {} writes)",
                self.paint_ms, self.paint_bytes, self.paint_writes
            ),
        ];
        if let Some(stats) = &self.repaint_stats {
            lines.push(format!(
                "- Repaint ({} frames): avg `{:.1} ms`, min `{} ms`, p50 `{} ms`, p95 `{} ms`, max `{} ms`, {} bytes/frame",
                stats.count,
                stats.avg_ms,
                stats.min_ms,
                stats.p50_ms,
                stats.p95_ms,
                stats.max_ms,
                stats.bytes_per_frame
            ));
        }
        if !self.top_functions.is_empty() {
            let total_us: u64 = self
                .top_functions
                .iter()
                .fold(0u64, |acc, item| acc.saturating_add(item.self_time_us));
            lines.push(String::new());
            lines.push("## Top Functions by Self Time".to_owned());
            lines.push(String::new());
            lines.push("| Function | Self Time (ms) | % | Location |".to_owned());
            lines.push("|----------|----------------|---|----------|".to_owned());
            for sample in &self.top_functions {
                let func = sanitize_terminal_text(&sample.function_name);
                let loc = if sample.location.is_empty() {
                    "-".to_owned()
                } else {
                    sanitize_terminal_text(&sample.location)
                };
                let self_ms = u64_to_f64(sample.self_time_us) / 1_000.0;
                let pct = if total_us == 0 {
                    0.0
                } else {
                    (u64_to_f64(sample.self_time_us) * 100.0) / u64_to_f64(total_us)
                };
                lines.push(format!("| {func} | {self_ms:.1} | {pct:.1}% | {loc} |"));
            }
        }
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }
}

/// Bounded render-repaint and function-sample profiler.
pub struct RenderRepaintProfiler {
    session_label: String,
    viewport_cols: u16,
    viewport_rows: u16,
    entry_count: usize,
    message_count: usize,
    transcript_rows: usize,
    open_ms: u64,
    replay_ms: u64,
    paint_ms: u64,
    paint_bytes: usize,
    paint_writes: usize,
    limits: RepaintProfilerLimits,
    clock: Arc<dyn Clock>,
    frames: Vec<FrameSample>,
    functions: Vec<FunctionSample>,
}

impl std::fmt::Debug for RenderRepaintProfiler {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RenderRepaintProfiler")
            .field("session_label", &self.session_label)
            .field("viewport_cols", &self.viewport_cols)
            .field("viewport_rows", &self.viewport_rows)
            .field("frames_recorded", &self.frames.len())
            .field("functions_recorded", &self.functions.len())
            .finish_non_exhaustive()
    }
}

impl RenderRepaintProfiler {
    /// Construct a profiler with default limits and [`SystemClock`].
    pub fn new(
        session_label: impl Into<String>,
        viewport_cols: u16,
        viewport_rows: u16,
    ) -> Result<Self, DevToolsError> {
        Self::with_clock(
            session_label,
            viewport_cols,
            viewport_rows,
            RepaintProfilerLimits::default(),
            Arc::new(SystemClock),
        )
    }

    /// Construct a profiler with explicit limits and injected [`Clock`].
    pub fn with_clock(
        session_label: impl Into<String>,
        viewport_cols: u16,
        viewport_rows: u16,
        limits: RepaintProfilerLimits,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, DevToolsError> {
        limits.validate()?;
        if viewport_cols == 0 || viewport_rows == 0 {
            return Err(DevToolsError::InvalidConfig {
                field: "viewport",
                reason: "viewport columns and rows must be non-zero".to_owned(),
            });
        }
        Ok(Self {
            session_label: session_label.into(),
            viewport_cols,
            viewport_rows,
            entry_count: 0,
            message_count: 0,
            transcript_rows: 0,
            open_ms: 0,
            replay_ms: 0,
            paint_ms: 0,
            paint_bytes: 0,
            paint_writes: 0,
            limits,
            clock,
            frames: Vec::new(),
            functions: Vec::new(),
        })
    }

    /// Record transcript structure metadata.
    pub fn set_transcript_counts(
        &mut self,
        entry_count: usize,
        message_count: usize,
        transcript_rows: usize,
    ) {
        self.entry_count = entry_count;
        self.message_count = message_count;
        self.transcript_rows = transcript_rows;
    }

    /// Record initial session open, transcript replay, and first paint timings.
    pub fn set_startup_timings(
        &mut self,
        open_ms: u64,
        replay_ms: u64,
        paint_ms: u64,
        paint_bytes: usize,
        paint_writes: usize,
    ) {
        self.open_ms = open_ms;
        self.replay_ms = replay_ms;
        self.paint_ms = paint_ms;
        self.paint_bytes = paint_bytes;
        self.paint_writes = paint_writes;
    }

    /// Execute `render_fn`, measuring elapsed time with the injected [`Clock`], and record a frame sample.
    ///
    /// `render_fn` returns `(bytes_written, write_calls)`.
    pub fn measure_frame<F>(&mut self, render_fn: F) -> Result<FrameSample, DevToolsError>
    where
        F: FnOnce() -> (usize, usize),
    {
        let start = self.clock.now_unix_ms();
        let (bytes_written, write_calls) = render_fn();
        let duration_ms = self.clock.now_unix_ms().saturating_sub(start);
        self.record_frame(duration_ms, bytes_written, write_calls)
    }

    /// Record one measured repaint frame sample, enforcing `limits.max_frames`.
    pub fn record_frame(
        &mut self,
        duration_ms: u64,
        bytes_written: usize,
        write_calls: usize,
    ) -> Result<FrameSample, DevToolsError> {
        let next_len = self.frames.len().saturating_add(1);
        if next_len > self.limits.max_frames {
            return Err(DevToolsError::BudgetExceeded {
                resource: "repaint_frames",
                observed: usize_to_u64_sat(next_len),
                max: usize_to_u64_sat(self.limits.max_frames),
            });
        }
        let frame_index =
            u32::try_from(self.frames.len()).map_err(|_| DevToolsError::NumericOverflow {
                context: "repaint_frame_index",
            })?;
        let sample = FrameSample {
            frame_index,
            duration_ms,
            bytes_written,
            write_calls,
        };
        self.frames.push(sample.clone());
        Ok(sample)
    }

    /// Record one call-stack function self-time sample, scrubbing regex source frames (`CS-55`).
    pub fn record_function_sample(
        &mut self,
        function_name: impl Into<String>,
        location: impl Into<String>,
        self_time_us: u64,
        hit_count: u64,
    ) -> Result<(), DevToolsError> {
        let next_len = self.functions.len().saturating_add(1);
        if next_len > self.limits.max_function_samples {
            return Err(DevToolsError::BudgetExceeded {
                resource: "function_samples",
                observed: usize_to_u64_sat(next_len),
                max: usize_to_u64_sat(self.limits.max_function_samples),
            });
        }
        let raw_name = function_name.into();
        let scrubbed_name = if is_regexp_frame(&raw_name) {
            "(regexp)".to_owned()
        } else {
            raw_name
        };
        self.functions.push(FunctionSample {
            function_name: scrubbed_name,
            location: location.into(),
            self_time_us,
            hit_count,
        });
        Ok(())
    }

    /// Finalize and aggregate the profile report.
    pub fn finish(&self) -> RenderRepaintReport {
        let repaint_stats = compute_repaint_stats(&self.frames);
        let mut top_functions: Vec<FunctionSample> = self
            .functions
            .iter()
            .filter(|sample| {
                sample.self_time_us > 0
                    && sample.function_name != "(root)"
                    && sample.function_name != "(idle)"
            })
            .cloned()
            .collect();
        top_functions.sort_by(|left, right| {
            right
                .self_time_us
                .cmp(&left.self_time_us)
                .then_with(|| left.function_name.cmp(&right.function_name))
        });
        top_functions.truncate(30);

        RenderRepaintReport {
            session_label: self.session_label.clone(),
            viewport_cols: self.viewport_cols,
            viewport_rows: self.viewport_rows,
            entry_count: self.entry_count,
            message_count: self.message_count,
            transcript_rows: self.transcript_rows,
            open_ms: self.open_ms,
            replay_ms: self.replay_ms,
            paint_ms: self.paint_ms,
            paint_bytes: self.paint_bytes,
            paint_writes: self.paint_writes,
            captured_at_unix_ms: self.clock.now_unix_ms(),
            frames: self.frames.clone(),
            repaint_stats,
            top_functions,
        }
    }
}

fn is_regexp_frame(name: &str) -> bool {
    name.starts_with("RegExp:") || name.starts_with('/') && name.len() > 2 && name.contains('/')
}

fn compute_repaint_stats(frames: &[FrameSample]) -> Option<RepaintStats> {
    if frames.is_empty() {
        return None;
    }
    let mut durations: Vec<u64> = frames.iter().map(|frame| frame.duration_ms).collect();
    durations.sort_unstable();

    let total_ms: u128 = durations.iter().map(|&ms| u128::from(ms)).sum();
    let count_u128 = u128::try_from(durations.len()).unwrap_or(1);
    let avg_ms =
        u64_to_f64(u64::try_from(total_ms).unwrap_or(u64::MAX)) / usize_to_f64(durations.len());
    let total_bytes: u128 = frames
        .iter()
        .map(|frame| u128::try_from(frame.bytes_written).unwrap_or(0))
        .sum();
    let bytes_per_frame = usize::try_from(total_bytes / count_u128).unwrap_or(usize::MAX);

    let min_ms = durations.first().copied().unwrap_or(0);
    let max_ms = durations.last().copied().unwrap_or(0);
    let p50_ms = nearest_rank_u64(&durations, 50);
    let p95_ms = nearest_rank_u64(&durations, 95);

    Some(RepaintStats {
        count: durations.len(),
        avg_ms,
        min_ms,
        p50_ms,
        p95_ms,
        max_ms,
        bytes_per_frame,
    })
}

fn nearest_rank_u64(sorted: &[u64], percentile: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let rank = sorted
        .len()
        .saturating_mul(percentile)
        .div_ceil(100)
        .saturating_sub(1);
    let idx = rank.min(sorted.len().saturating_sub(1));
    sorted.get(idx).copied().unwrap_or(0)
}
