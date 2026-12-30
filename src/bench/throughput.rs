//! Throughput benchmark runner (`oms bench`) over [`oms_sdk::Provider`].
//!
//! Measures TTFT, overall output TPS, decode TPS, and prefill TPS across `chat`, `prefill`,
//! `generation`, and `mix` workloads under strict concurrency and request budgets (`CS-37`).

use std::{collections::BTreeMap, sync::Arc};

use oms_contracts::{AttemptId, MessageRole, ProviderFinishReason, SessionId, TurnId};
use oms_sdk::{Clock, Provider, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    bench::{
        execution::{
            build_request_plan, canonical_text_message, execute_provider_turn,
            run_bounded_concurrent,
        },
        metrics::{
            BenchBudget, BenchMetrics, InstantMonotonicClock, MonotonicClock, RequestBudgetTracker,
            TurnTelemetry, aggregate_bench_metrics,
        },
    },
    error::DevToolsError,
    num::{usize_to_f64, usize_to_u64_sat},
};

const CHAT_TOPICS: &[&str] = &[
    "how a web browser turns an HTML payload into pixels on screen",
    "how a garbage collector reclaims memory in a managed runtime",
    "how TCP congestion control adapts to packet loss",
    "how a B-tree index accelerates database lookups",
    "how DNS resolves a hostname to an IP address",
    "how an operating system scheduler shares a CPU between processes",
    "how public-key cryptography secures a TLS handshake",
    "how a compiler lowers source code to optimized machine code",
    "how a CPU cache hierarchy hides memory latency",
    "how a distributed consensus protocol keeps replicas consistent",
];

const GENERATION_TOPICS: &[&str] = &[
    "the history of computing",
    "the history of aviation",
    "the history of astronomy",
    "the history of railways",
    "the history of medicine",
    "the history of telecommunications",
    "the history of cartography",
    "the history of shipbuilding",
];

const PREFILL_FILLER_CHUNK: &str = "This deterministic diagnostic paragraph measures prompt ingestion latency and prefill throughput without repeating earlier request prefixes.\n";

/// Built-in throughput challenge kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThroughputChallengeKind {
    Chat,
    Prefill,
    Generation,
}

/// High-level throughput benchmark workload profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThroughputProfile {
    Chat,
    Prefill,
    Generation,
    Mix,
}

impl ThroughputProfile {
    /// Default request count for this profile.
    pub const fn default_runs(self) -> usize {
        match self {
            Self::Chat => 10,
            Self::Prefill | Self::Generation => 5,
            Self::Mix => 9,
        }
    }

    fn challenge_for_run(self, run_index: usize) -> ThroughputChallengeKind {
        match self {
            Self::Chat => ThroughputChallengeKind::Chat,
            Self::Prefill => ThroughputChallengeKind::Prefill,
            Self::Generation => ThroughputChallengeKind::Generation,
            Self::Mix => match run_index % 3 {
                0 => ThroughputChallengeKind::Chat,
                1 => ThroughputChallengeKind::Prefill,
                _ => ThroughputChallengeKind::Generation,
            },
        }
    }
}

/// Configuration for [`ThroughputBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThroughputBenchConfig {
    pub model: String,
    pub profile: ThroughputProfile,
    pub runs: usize,
    pub prefill_bytes: usize,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub custom_prompt: Option<String>,
    pub budget: BenchBudget,
}

impl ThroughputBenchConfig {
    /// Construct a default configuration for `model` and `profile`.
    pub fn new(model: impl Into<String>, profile: ThroughputProfile) -> Self {
        Self {
            model: model.into(),
            profile,
            runs: profile.default_runs(),
            prefill_bytes: 8_192,
            seed: 1,
            custom_prompt: None,
            budget: BenchBudget::default(),
        }
    }

    /// Validate config and budget fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        self.budget.validate()?;
        if self.model.trim().is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "model",
                reason: "model identifier must not be empty".to_owned(),
            });
        }
        if self.runs == 0 {
            return Err(DevToolsError::InvalidConfig {
                field: "runs",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.runs > self.budget.max_requests {
            return Err(DevToolsError::BudgetExceeded {
                resource: "bench_requests",
                observed: usize_to_u64_sat(self.runs),
                max: usize_to_u64_sat(self.budget.max_requests),
            });
        }
        if self.prefill_bytes == 0 || self.prefill_bytes > self.budget.max_prefill_bytes {
            return Err(DevToolsError::BudgetExceeded {
                resource: "prefill_bytes",
                observed: usize_to_u64_sat(self.prefill_bytes),
                max: usize_to_u64_sat(self.budget.max_prefill_bytes),
            });
        }
        if let Some(ref custom) = self.custom_prompt {
            if custom.len() > self.budget.max_prefill_bytes {
                return Err(DevToolsError::BudgetExceeded {
                    resource: "custom_prompt_bytes",
                    observed: usize_to_u64_sat(custom.len()),
                    max: usize_to_u64_sat(self.budget.max_prefill_bytes),
                });
            }
        }
        Ok(())
    }
}

/// Outcome of one individual throughput request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThroughputRunRecord {
    pub run_index: usize,
    pub challenge: ThroughputChallengeKind,
    pub ok: bool,
    pub ttft_ms: f64,
    pub duration_ms: f64,
    pub tps: f64,
    pub generation_tps: f64,
    pub prefill_tps: f64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Complete report emitted by [`ThroughputBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThroughputBenchReport {
    pub provider_id: String,
    pub model: String,
    pub profile: ThroughputProfile,
    pub wall_ms: u64,
    pub aggregate_tps: f64,
    pub metrics: BenchMetrics,
    pub by_challenge: BTreeMap<ThroughputChallengeKind, BenchMetrics>,
    pub runs: Vec<ThroughputRunRecord>,
}

/// Bounded throughput benchmark runner executing over [`oms_sdk::Provider`].
pub struct ThroughputBenchRunner {
    provider: Arc<dyn Provider>,
    clock: Arc<dyn Clock>,
    monotonic_clock: Arc<dyn MonotonicClock>,
}

impl std::fmt::Debug for ThroughputBenchRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ThroughputBenchRunner")
            .field("provider_id", &self.provider.provider_id())
            .finish_non_exhaustive()
    }
}

impl ThroughputBenchRunner {
    /// Construct a runner backed by [`SystemClock`] and [`InstantMonotonicClock`].
    pub fn new(provider: Arc<dyn Provider>) -> Self {
        Self {
            provider,
            clock: Arc::new(SystemClock),
            monotonic_clock: Arc::new(InstantMonotonicClock::new()),
        }
    }

    /// Construct a runner with an injected wall [`Clock`] and default [`InstantMonotonicClock`]
    /// (`CS-51`, `CS-52`).
    pub fn with_clock(provider: Arc<dyn Provider>, clock: Arc<dyn Clock>) -> Self {
        Self {
            provider,
            clock,
            monotonic_clock: Arc::new(InstantMonotonicClock::new()),
        }
    }

    /// Construct a runner with injected wall [`Clock`] and [`MonotonicClock`] (`CS-51`, `CS-52`).
    pub fn with_clocks(
        provider: Arc<dyn Provider>,
        clock: Arc<dyn Clock>,
        monotonic_clock: Arc<dyn MonotonicClock>,
    ) -> Self {
        Self {
            provider,
            clock,
            monotonic_clock,
        }
    }

    /// Replace the [`MonotonicClock`] used for latency and throughput elapsed timing.
    pub fn with_monotonic_clock(mut self, monotonic_clock: Arc<dyn MonotonicClock>) -> Self {
        self.monotonic_clock = monotonic_clock;
        self
    }

    /// Execute the throughput benchmark within `config.budget`.
    pub async fn run(
        &self,
        config: &ThroughputBenchConfig,
    ) -> Result<ThroughputBenchReport, DevToolsError> {
        config.validate()?;
        let tracker = Arc::new(RequestBudgetTracker::new(config.budget.max_requests));
        let wall_start = self.monotonic_clock.elapsed();

        let records =
            run_bounded_concurrent(config.runs, config.budget.max_concurrency, |run_index| {
                let provider = Arc::clone(&self.provider);
                let clock = Arc::clone(&self.clock);
                let monotonic_clock = Arc::clone(&self.monotonic_clock);
                let tracker = Arc::clone(&tracker);
                let challenge = config.profile.challenge_for_run(run_index);
                let prompt = build_challenge_prompt(
                    challenge,
                    run_index,
                    config.seed,
                    config.prefill_bytes,
                    config.custom_prompt.as_deref(),
                );
                let model = config.model.clone();
                let budget = config.budget;

                async move {
                    let now_ms = clock.now_unix_ms();
                    let session_id =
                        SessionId::new(u64::try_from(run_index).unwrap_or(0).saturating_add(1));
                    let messages = vec![
                        canonical_text_message(
                            1,
                            None,
                            TurnId::initial(),
                            MessageRole::System,
                            "You are a helpful assistant.".to_owned(),
                            now_ms,
                        ),
                        canonical_text_message(
                            2,
                            Some(1),
                            TurnId::initial(),
                            MessageRole::User,
                            prompt,
                            now_ms,
                        ),
                    ];
                    let plan = match build_request_plan(
                        session_id,
                        TurnId::initial(),
                        AttemptId::initial(),
                        &model,
                        messages,
                    ) {
                        Ok(plan) => plan,
                        Err(err) => {
                            return ThroughputRunRecord::failed(
                                run_index,
                                challenge,
                                err.to_string(),
                            );
                        }
                    };

                    match execute_provider_turn(
                        &provider,
                        &monotonic_clock,
                        &budget,
                        &tracker,
                        plan,
                    )
                    .await
                    {
                        Ok(turn) => {
                            if matches!(
                                turn.finish_reason,
                                ProviderFinishReason::Error | ProviderFinishReason::Cancelled
                            ) {
                                return ThroughputRunRecord::failed(
                                    run_index,
                                    challenge,
                                    format!("provider finished with {:?}", turn.finish_reason),
                                );
                            }
                            if !turn.first_token_streamed
                                && turn.telemetry.output_tokens == 0
                                && !turn.has_visible_content
                            {
                                return ThroughputRunRecord::failed(
                                    run_index,
                                    challenge,
                                    "provider returned empty stream with 0 output tokens"
                                        .to_owned(),
                                );
                            }
                            ThroughputRunRecord {
                                run_index,
                                challenge,
                                ok: true,
                                ttft_ms: turn.telemetry.ttft_ms,
                                duration_ms: turn.telemetry.duration_ms,
                                tps: turn.telemetry.tps(),
                                generation_tps: turn.telemetry.generation_tps(),
                                prefill_tps: turn.telemetry.prefill_tps(),
                                input_tokens: turn.telemetry.input_tokens,
                                output_tokens: turn.telemetry.output_tokens,
                                error: None,
                            }
                        }
                        Err(err) => {
                            ThroughputRunRecord::failed(run_index, challenge, err.to_string())
                        }
                    }
                }
            })
            .await;

        let wall_elapsed = self.monotonic_clock.elapsed().saturating_sub(wall_start);
        let wall_ms = u64::try_from(wall_elapsed.as_millis()).unwrap_or(u64::MAX);
        let all_samples: Vec<TurnTelemetry> = records
            .iter()
            .filter(|rec| rec.ok)
            .map(|rec| TurnTelemetry {
                ttft_ms: rec.ttft_ms,
                duration_ms: rec.duration_ms,
                input_tokens: rec.input_tokens,
                output_tokens: rec.output_tokens,
            })
            .collect();
        let failed =
            u32::try_from(records.iter().filter(|rec| !rec.ok).count()).unwrap_or(u32::MAX);
        let pass_rate = if records.is_empty() {
            0.0
        } else {
            usize_to_f64(all_samples.len()) / usize_to_f64(records.len())
        };
        let metrics = aggregate_bench_metrics(&all_samples, failed, pass_rate);

        let mut by_challenge = BTreeMap::new();
        for kind in [
            ThroughputChallengeKind::Chat,
            ThroughputChallengeKind::Prefill,
            ThroughputChallengeKind::Generation,
        ] {
            let kind_records: Vec<&ThroughputRunRecord> =
                records.iter().filter(|rec| rec.challenge == kind).collect();
            if kind_records.is_empty() {
                continue;
            }
            let kind_samples: Vec<TurnTelemetry> = kind_records
                .iter()
                .filter(|rec| rec.ok)
                .map(|rec| TurnTelemetry {
                    ttft_ms: rec.ttft_ms,
                    duration_ms: rec.duration_ms,
                    input_tokens: rec.input_tokens,
                    output_tokens: rec.output_tokens,
                })
                .collect();
            let kind_failed = u32::try_from(kind_records.iter().filter(|rec| !rec.ok).count())
                .unwrap_or(u32::MAX);
            let kind_score = usize_to_f64(kind_samples.len()) / usize_to_f64(kind_records.len());
            by_challenge.insert(
                kind,
                aggregate_bench_metrics(&kind_samples, kind_failed, kind_score),
            );
        }

        let aggregate_tps = if wall_ms > 0 {
            (crate::num::u64_to_f64(metrics.output_tokens) * 1_000.0)
                / crate::num::u64_to_f64(wall_ms)
        } else {
            0.0
        };

        Ok(ThroughputBenchReport {
            provider_id: self.provider.provider_id().to_owned(),
            model: config.model.clone(),
            profile: config.profile,
            wall_ms,
            aggregate_tps,
            metrics,
            by_challenge,
            runs: records,
        })
    }
}

impl ThroughputRunRecord {
    fn failed(run_index: usize, challenge: ThroughputChallengeKind, error: String) -> Self {
        Self {
            run_index,
            challenge,
            ok: false,
            ttft_ms: 0.0,
            duration_ms: 0.0,
            tps: 0.0,
            generation_tps: 0.0,
            prefill_tps: 0.0,
            input_tokens: 0,
            output_tokens: 0,
            error: Some(error),
        }
    }
}

fn build_challenge_prompt(
    kind: ThroughputChallengeKind,
    run_index: usize,
    seed: u64,
    prefill_bytes: usize,
    custom_prompt: Option<&str>,
) -> String {
    let pick_idx = usize::try_from(
        seed.wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(u64::try_from(run_index).unwrap_or(0)),
    )
    .unwrap_or(run_index);

    match kind {
        ThroughputChallengeKind::Chat => {
            if let Some(prompt) = custom_prompt {
                return prompt.to_owned();
            }
            let topic = CHAT_TOPICS
                .get(pick_idx % CHAT_TOPICS.len())
                .copied()
                .unwrap_or("how a compiler lowers source code");
            format!("Explain concisely {topic}.")
        }
        ThroughputChallengeKind::Generation => {
            if let Some(prompt) = custom_prompt {
                return prompt.to_owned();
            }
            let topic = GENERATION_TOPICS
                .get(pick_idx % GENERATION_TOPICS.len())
                .copied()
                .unwrap_or("the history of computing");
            format!("Write a detailed, chronological narrative of {topic}.")
        }
        ThroughputChallengeKind::Prefill => {
            const TRAILER: &str = "\n\nReply with the single word OK.";
            let body_budget = prefill_bytes.saturating_sub(TRAILER.len());
            let repeats = body_budget.div_ceil(PREFILL_FILLER_CHUNK.len()).max(1);
            let mut body = format!("Benchmark run nonce-{seed}-{run_index}.\n\n");
            body.reserve(prefill_bytes);
            for _ in 0..repeats {
                if body.len() >= body_budget {
                    break;
                }
                body.push_str(PREFILL_FILLER_CHUNK);
            }
            let mut cut = body.len().min(body_budget);
            while cut > 0 && !body.is_char_boundary(cut) {
                cut = cut.saturating_sub(1);
            }
            body.truncate(cut);
            if body.len().saturating_add(TRAILER.len()) <= prefill_bytes {
                body.push_str(TRAILER);
            }
            body
        }
    }
}
