//! Offline deterministic smoke-test suite runner (`oms --smoke-test`).
//!
//! Executes registered self-checks under explicit per-check timeout deadlines (`CS-37`)
//! with an injected [`Clock`] (`CS-51`, `CS-52`) and zero network access.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use oms_sdk::{Clock, FixedClock, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    diagnostics::{
        bundle::DebugReportBundle,
        raw_sse::{RawSseBufferConfig, RawSseEventInput, RawSseRingBuffer},
        redaction::{DiagnosticRedactor, RedactionRuleSpec},
    },
    error::DevToolsError,
    gallery::{GalleryCatalog, GalleryRenderOptions, render_gallery_snapshots},
    num::usize_to_u64_sat,
    predict::{NgramParams, NgramPredictor, PredictQuery, WebPrior, WordPredictor},
};

/// Maximum number of checks permitted in a [`SmokeTestRunner`] (`CS-37`).
pub const MAX_SMOKE_CHECKS: usize = 128;

/// Default per-check timeout deadline in milliseconds.
pub const DEFAULT_SMOKE_CHECK_TIMEOUT_MS: u64 = 15_000;

/// Hard maximum per-check timeout deadline in milliseconds (5 minutes).
pub const MAX_SMOKE_CHECK_TIMEOUT_MS: u64 = 300_000;

/// One offline self-check executed by [`SmokeTestRunner`].
#[async_trait]
pub trait SmokeCheck: Send + Sync {
    /// Stable identifier of this self-check.
    fn name(&self) -> &str;

    /// Execute the check and return a concise diagnostic summary on success.
    async fn run(&self) -> Result<String, DevToolsError>;
}

/// Pass/fail/timeout classification for one smoke check execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SmokeCheckOutcome {
    Passed,
    Failed,
    TimedOut,
}

/// Detailed result for one smoke check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmokeCheckResult {
    pub name: String,
    pub outcome: SmokeCheckOutcome,
    pub duration_ms: u64,
    pub detail: String,
}

/// Aggregate report returned by [`SmokeTestRunner::run_all`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmokeTestReport {
    pub passed: usize,
    pub failed: usize,
    pub total_duration_ms: u64,
    pub completed_at_unix_ms: u64,
    pub results: Vec<SmokeCheckResult>,
}

impl SmokeTestReport {
    /// Returns `true` when every registered smoke check passed.
    pub const fn all_passed(&self) -> bool {
        self.failed == 0
    }
}

/// Offline deterministic smoke-test runner (`CS-37`, `CS-51`, `CS-52`).
pub struct SmokeTestRunner {
    checks: Vec<Arc<dyn SmokeCheck>>,
    timeout_ms: u64,
    clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for SmokeTestRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.checks.iter().map(|check| check.name()).collect();
        formatter
            .debug_struct("SmokeTestRunner")
            .field("check_names", &names)
            .field("timeout_ms", &self.timeout_ms)
            .finish_non_exhaustive()
    }
}

impl SmokeTestRunner {
    /// Create an empty smoke-test runner with default timeout and [`SystemClock`].
    pub fn new() -> Self {
        Self {
            checks: Vec::new(),
            timeout_ms: DEFAULT_SMOKE_CHECK_TIMEOUT_MS,
            clock: Arc::new(SystemClock),
        }
    }

    /// Create an empty smoke-test runner with explicit per-check timeout and injected [`Clock`].
    pub fn with_clock(timeout_ms: u64, clock: Arc<dyn Clock>) -> Result<Self, DevToolsError> {
        if timeout_ms == 0 || timeout_ms > MAX_SMOKE_CHECK_TIMEOUT_MS {
            return Err(DevToolsError::InvalidConfig {
                field: "timeout_ms",
                reason: format!("must be in 1..={MAX_SMOKE_CHECK_TIMEOUT_MS}"),
            });
        }
        Ok(Self {
            checks: Vec::new(),
            timeout_ms,
            clock,
        })
    }

    /// Create a runner pre-loaded with offline built-in self-checks (zero network access).
    pub fn with_builtin_checks(
        timeout_ms: u64,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, DevToolsError> {
        let mut runner = Self::with_clock(timeout_ms, clock)?;
        runner.register(Arc::new(RedactionKernelSmokeCheck {
            name: "redaction_kernel_bundle_roundtrip".to_owned(),
        }))?;
        runner.register(Arc::new(RawSseRingBufferSmokeCheck {
            name: "raw_sse_ring_buffer_bounds_and_redacts".to_owned(),
        }))?;
        runner.register(Arc::new(NgramPredictorSmokeCheck {
            name: "ngram_predictor_offline_roundtrip".to_owned(),
        }))?;
        runner.register(Arc::new(GalleryDeterminismSmokeCheck {
            name: "gallery_snapshots_deterministic".to_owned(),
        }))?;
        Ok(runner)
    }

    /// Register an additional smoke check, bounded by [`MAX_SMOKE_CHECKS`].
    pub fn register(&mut self, check: Arc<dyn SmokeCheck>) -> Result<(), DevToolsError> {
        let next_len = self.checks.len().saturating_add(1);
        if next_len > MAX_SMOKE_CHECKS {
            return Err(DevToolsError::BudgetExceeded {
                resource: "smoke_checks",
                observed: usize_to_u64_sat(next_len),
                max: usize_to_u64_sat(MAX_SMOKE_CHECKS),
            });
        }
        self.checks.push(check);
        Ok(())
    }

    /// Number of registered smoke checks.
    pub fn check_count(&self) -> usize {
        self.checks.len()
    }

    /// Execute all registered smoke checks sequentially under their timeout budget.
    pub async fn run_all(&self) -> SmokeTestReport {
        let suite_start = self.clock.now_unix_ms();
        let mut results = Vec::with_capacity(self.checks.len());
        let mut passed = 0usize;
        let mut failed = 0usize;

        for check in &self.checks {
            let started = self.clock.now_unix_ms();
            let timeout = Duration::from_millis(self.timeout_ms);
            let outcome_result = tokio::time::timeout(timeout, check.run()).await;
            let duration_ms = self.clock.now_unix_ms().saturating_sub(started);

            let (outcome, detail) = match outcome_result {
                Ok(Ok(summary)) => {
                    passed = passed.saturating_add(1);
                    (SmokeCheckOutcome::Passed, summary)
                }
                Ok(Err(err)) => {
                    failed = failed.saturating_add(1);
                    (SmokeCheckOutcome::Failed, err.to_string())
                }
                Err(_) => {
                    failed = failed.saturating_add(1);
                    (
                        SmokeCheckOutcome::TimedOut,
                        format!("timed out after {} ms", self.timeout_ms),
                    )
                }
            };
            results.push(SmokeCheckResult {
                name: check.name().to_owned(),
                outcome,
                duration_ms,
                detail,
            });
        }

        let completed_at_unix_ms = self.clock.now_unix_ms();
        SmokeTestReport {
            passed,
            failed,
            total_duration_ms: completed_at_unix_ms.saturating_sub(suite_start),
            completed_at_unix_ms,
            results,
        }
    }
}

impl Default for SmokeTestRunner {
    fn default() -> Self {
        Self::new()
    }
}

struct RedactionKernelSmokeCheck {
    name: String,
}

#[async_trait]
impl SmokeCheck for RedactionKernelSmokeCheck {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self) -> Result<String, DevToolsError> {
        let secret = "sk-live-smoke-secret-9876543210";
        let redactor =
            DiagnosticRedactor::with_rules(vec![RedactionRuleSpec::secret(secret)], 4_096)?;
        let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
        let mut bundle = DebugReportBundle::with_limits(
            redactor,
            clock,
            crate::diagnostics::bundle::DebugBundleLimits::default(),
        )?;
        bundle.add_logs(&format!(
            "auth header Bearer {secret} from /home/alice/repo"
        ))?;
        let built = bundle.build_tar_gz()?;
        let stored = bundle.entry_bytes("logs.txt").unwrap_or_default();
        let text = String::from_utf8_lossy(stored);
        if text.contains(secret) || text.contains("/home/alice") {
            return Err(DevToolsError::InvalidConfig {
                field: "redaction",
                reason: "secret leaked into diagnostic bundle".to_owned(),
            });
        }
        Ok(format!(
            "redacted bundle archive built ({} bytes)",
            built.archive_bytes.len()
        ))
    }
}

struct RawSseRingBufferSmokeCheck {
    name: String,
}

#[async_trait]
impl SmokeCheck for RawSseRingBufferSmokeCheck {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self) -> Result<String, DevToolsError> {
        let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
        let redactor = DiagnosticRedactor::new()?;
        let config = RawSseBufferConfig {
            max_events: 2,
            max_bytes: 2_048,
            max_event_bytes: 1_024,
        };
        let mut ring = RawSseRingBuffer::with_config(config, redactor, clock)?;
        for idx in 0..4u32 {
            ring.record_event(&RawSseEventInput {
                provider: Some("openai".to_owned()),
                model: Some("gpt-5".to_owned()),
                api: Some("responses".to_owned()),
                request_id: Some(format!("req-{idx}")),
                event: Some("delta".to_owned()),
                raw_lines: vec![format!(
                    "data: {{\"idx\":{idx},\"token\":\"sk-ant-smoke123456789\"}}"
                )],
            })?;
        }
        let text = ring.to_raw_text()?;
        if ring.len() != 2 || ring.dropped_records() != 2 || text.contains("sk-ant-smoke123456789")
        {
            return Err(DevToolsError::InvalidConfig {
                field: "raw_sse_ring_buffer",
                reason: "bounded eviction or redaction check failed".to_owned(),
            });
        }
        Ok("bounded FIFO eviction and redaction verified".to_owned())
    }
}

struct NgramPredictorSmokeCheck {
    name: String,
}

#[async_trait]
impl SmokeCheck for NgramPredictorSmokeCheck {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self) -> Result<String, DevToolsError> {
        let mut predictor =
            NgramPredictor::new(NgramParams::default(), Arc::new(WebPrior::empty()))?;
        for _ in 0..4 {
            predictor.observe("please refactor the diagnostic bundle serializer");
        }
        let suggestion = predictor.complete(&PredictQuery {
            before: "please refactor the ",
            prefix: "diag",
        });
        if suggestion.as_ref().map(|item| item.suffix.as_str()) != Some("nostic") {
            return Err(DevToolsError::InvalidConfig {
                field: "ngram_predictor",
                reason: "expected completion `nostic` for prefix `diag`".to_owned(),
            });
        }
        Ok("instance-scoped ngram prediction verified".to_owned())
    }
}

struct GalleryDeterminismSmokeCheck {
    name: String,
}

#[async_trait]
impl SmokeCheck for GalleryDeterminismSmokeCheck {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self) -> Result<String, DevToolsError> {
        let catalog = GalleryCatalog::with_builtin_fixtures();
        let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
        let options = GalleryRenderOptions::new(clock);
        let first = render_gallery_snapshots(&catalog, &options)?;
        let second = render_gallery_snapshots(&catalog, &options)?;
        if first.snapshot_digest != second.snapshot_digest || first.sections.is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "gallery",
                reason: "offline gallery snapshot digest was not deterministic".to_owned(),
            });
        }
        Ok(format!(
            "rendered {} deterministic gallery sections",
            first.sections.len()
        ))
    }
}
