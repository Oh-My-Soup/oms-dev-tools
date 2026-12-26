//! Shared `oms_sdk::Provider` turn execution, streaming telemetry, and bounded concurrency helpers.

use std::{future::Future, sync::Arc, time::Duration};

use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, ContentBlock, ContentDigest,
    MessageRole, ProviderEvent, ProviderFinishReason, ProviderRequestPlan, RunId, SessionId,
    TurnId,
};
use oms_sdk::{Clock, Provider};
use tokio::sync::{Semaphore, mpsc};

use crate::{
    bench::metrics::{BenchBudget, RequestBudgetTracker, TurnTelemetry},
    error::DevToolsError,
    num::{u64_to_f64, usize_to_u64_sat},
};

/// Reasoning token threshold above which a model is classified as using chain-of-thought.
pub(crate) const COT_REASONING_TOKEN_THRESHOLD: u64 = 32;

/// Output of one completed provider turn executed by a benchmark runner.
#[derive(Debug, Clone)]
pub(crate) struct ExecutedTurn {
    pub(crate) text: String,
    pub(crate) finish_reason: ProviderFinishReason,
    pub(crate) used_thinking: bool,
    pub(crate) reasoning_tokens: u64,
    pub(crate) has_visible_content: bool,
    pub(crate) first_token_streamed: bool,
    pub(crate) telemetry: TurnTelemetry,
}

/// Build a canonical message for a benchmark prompt turn.
pub(crate) fn canonical_text_message(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: TurnId,
    role: MessageRole,
    text: String,
    created_at_unix_ms: u64,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id,
        role,
        content: vec![ContentBlock::Text { text }],
        created_at_unix_ms,
        injection_receipts: Vec::new(),
    }
}

/// Construct a frozen [`ProviderRequestPlan`] bound to a SHA-256 `plan_digest`.
pub(crate) fn build_request_plan(
    session_id: SessionId,
    turn_id: TurnId,
    attempt_id: AttemptId,
    model: &str,
    messages: Vec<CanonicalMessage>,
) -> Result<ProviderRequestPlan, DevToolsError> {
    let serialized =
        serde_json::to_vec(&(&model, &messages)).map_err(|source| DevToolsError::Json {
            context: "bench.plan_digest",
            source,
        })?;
    let plan_digest = ContentDigest::sha256_of(&serialized);
    let authorization_domain = AuthorizationDomain::new("oms-dev-tools-bench")?;

    Ok(ProviderRequestPlan {
        session_id,
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id,
        attempt_id,
        model: model.to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain,
        plan_digest,
    })
}

struct DrainGuard<T> {
    handle: Option<tokio::task::JoinHandle<T>>,
}

impl<T> DrainGuard<T> {
    const fn new(handle: tokio::task::JoinHandle<T>) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    async fn join(mut self) -> Option<T> {
        match self.handle.take() {
            Some(handle) => handle.await.ok(),
            None => None,
        }
    }
}

impl<T> Drop for DrainGuard<T> {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

struct StreamDrainOutcome {
    first_token_ms: Option<u64>,
    streamed_text: String,
    saw_reasoning_delta: bool,
    observed_stream_bytes: usize,
    streamed_bytes_exceeded: bool,
}

fn truncate_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end = end.saturating_sub(1);
    }
    text.get(..end).unwrap_or("")
}

/// Execute a single streaming turn over `provider`, enforcing request, output, and deadline
/// budgets (`CS-37`).
pub(crate) async fn execute_provider_turn(
    provider: &Arc<dyn Provider>,
    clock: &Arc<dyn Clock>,
    budget: &BenchBudget,
    tracker: &RequestBudgetTracker,
    plan: ProviderRequestPlan,
) -> Result<ExecutedTurn, DevToolsError> {
    let _reserved = tracker.try_reserve()?;

    let max_output_bytes = budget.max_output_bytes();
    let max_output_tokens = u64::from(budget.max_output_tokens);
    let started_ms = clock.now_unix_ms();
    let (event_tx, mut event_rx) = mpsc::channel::<ProviderEvent>(64);
    let clock_for_drain = Arc::clone(clock);

    let drain_guard = DrainGuard::new(tokio::spawn(async move {
        let mut first_token_ms: Option<u64> = None;
        let mut streamed_text = String::new();
        let mut saw_reasoning_delta = false;
        let mut observed_stream_bytes = 0usize;
        let mut streamed_bytes_exceeded = false;

        while let Some(event) = event_rx.recv().await {
            match event {
                ProviderEvent::TextDelta { delta } => {
                    if !delta.is_empty() && first_token_ms.is_none() {
                        first_token_ms = Some(clock_for_drain.now_unix_ms());
                    }
                    observed_stream_bytes = observed_stream_bytes.saturating_add(delta.len());
                    let remaining = max_output_bytes.saturating_sub(streamed_text.len());
                    if delta.len() <= remaining {
                        streamed_text.push_str(&delta);
                    } else {
                        streamed_bytes_exceeded = true;
                        if remaining > 0 {
                            streamed_text.push_str(truncate_utf8_prefix(&delta, remaining));
                        }
                    }
                }
                ProviderEvent::ReasoningDelta { delta } => {
                    if !delta.is_empty() {
                        saw_reasoning_delta = true;
                        if first_token_ms.is_none() {
                            first_token_ms = Some(clock_for_drain.now_unix_ms());
                        }
                    }
                }
                ProviderEvent::ToolCallProposed(_) => {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(clock_for_drain.now_unix_ms());
                    }
                }
                ProviderEvent::RequestAcknowledged { .. }
                | ProviderEvent::ToolCallArgumentsDelta { .. }
                | ProviderEvent::UsageUpdate(_)
                | ProviderEvent::ReplayAttachmentProduced(_)
                | ProviderEvent::ContinuationUpdated(_)
                | ProviderEvent::RefusalDiagnostic { .. }
                | ProviderEvent::Completed(_) => {}
            }
        }
        StreamDrainOutcome {
            first_token_ms,
            streamed_text,
            saw_reasoning_delta,
            observed_stream_bytes,
            streamed_bytes_exceeded,
        }
    }));

    let timeout_duration = Duration::from_millis(budget.request_timeout_ms);
    let turn_result = tokio::time::timeout(timeout_duration, provider.stream_turn(plan, event_tx))
        .await
        .map_err(|_| DevToolsError::Timeout {
            operation: "provider.stream_turn",
            timeout_ms: budget.request_timeout_ms,
        })??;

    let drain_outcome = drain_guard.join().await.unwrap_or(StreamDrainOutcome {
        first_token_ms: None,
        streamed_text: String::new(),
        saw_reasoning_delta: false,
        observed_stream_bytes: 0,
        streamed_bytes_exceeded: false,
    });
    let ended_ms = clock.now_unix_ms();

    if drain_outcome.streamed_bytes_exceeded {
        return Err(DevToolsError::BudgetExceeded {
            resource: "bench_output_bytes",
            observed: usize_to_u64_sat(drain_outcome.observed_stream_bytes),
            max: usize_to_u64_sat(max_output_bytes),
        });
    }
    if turn_result.usage.output_tokens > max_output_tokens {
        return Err(DevToolsError::BudgetExceeded {
            resource: "bench_output_tokens",
            observed: turn_result.usage.output_tokens,
            max: max_output_tokens,
        });
    }

    let mut final_text = String::new();
    let mut has_reasoning_block = drain_outcome.saw_reasoning_delta;
    let mut has_visible_content = false;

    for block in &turn_result.assistant_content {
        match block {
            ContentBlock::Text { text } => {
                if !text.is_empty() {
                    has_visible_content = true;
                    let next_len = final_text.len().saturating_add(text.len());
                    if next_len > max_output_bytes {
                        return Err(DevToolsError::BudgetExceeded {
                            resource: "bench_output_bytes",
                            observed: usize_to_u64_sat(next_len),
                            max: usize_to_u64_sat(max_output_bytes),
                        });
                    }
                    final_text.push_str(text);
                }
            }
            ContentBlock::Reasoning { text, .. } => {
                if !text.trim().is_empty() {
                    has_reasoning_block = true;
                    has_visible_content = true;
                }
            }
            ContentBlock::ImageRef { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ArtifactRef { .. } => {
                has_visible_content = true;
            }
            ContentBlock::ToolResult(_) | ContentBlock::Redacted { .. } => {}
        }
    }

    if final_text.is_empty() && !drain_outcome.streamed_text.is_empty() {
        final_text = drain_outcome.streamed_text;
        has_visible_content = true;
    }

    let duration_raw = ended_ms.saturating_sub(started_ms);
    let ttft_raw = drain_outcome
        .first_token_ms
        .map_or(duration_raw, |first| first.saturating_sub(started_ms));
    let input_tokens = turn_result
        .usage
        .input_tokens
        .saturating_add(turn_result.usage.cached_input_tokens);
    let output_tokens = turn_result.usage.output_tokens;
    let reasoning_tokens = turn_result.usage.reasoning_tokens;
    let used_thinking = has_reasoning_block || reasoning_tokens >= COT_REASONING_TOKEN_THRESHOLD;

    Ok(ExecutedTurn {
        text: final_text,
        finish_reason: turn_result.finish_reason,
        used_thinking,
        reasoning_tokens,
        has_visible_content,
        first_token_streamed: drain_outcome.first_token_ms.is_some(),
        telemetry: TurnTelemetry {
            ttft_ms: u64_to_f64(ttft_raw),
            duration_ms: u64_to_f64(duration_raw),
            input_tokens,
            output_tokens,
        },
    })
}

/// Run `total_jobs` indexed async tasks with concurrency bounded strictly by `max_concurrency`.
pub(crate) async fn run_bounded_concurrent<T, F, Fut>(
    total_jobs: usize,
    max_concurrency: usize,
    make_job: F,
) -> Vec<T>
where
    T: Send + 'static,
    F: Fn(usize) -> Fut,
    Fut: Future<Output = T> + Send + 'static,
{
    let permits = Arc::new(Semaphore::new(max_concurrency.max(1)));
    let mut handles = Vec::with_capacity(total_jobs);

    for job_idx in 0..total_jobs {
        let sem = Arc::clone(&permits);
        let fut = make_job(job_idx);
        handles.push(tokio::spawn(async move {
            let Ok(_permit) = sem.acquire_owned().await else {
                return None;
            };
            Some((job_idx, fut.await))
        }));
    }

    let mut collected = Vec::with_capacity(total_jobs);
    for handle in handles {
        if let Ok(Some(item)) = handle.await {
            collected.push(item);
        }
    }
    collected.sort_by_key(|(idx, _)| *idx);
    collected.into_iter().map(|(_, value)| value).collect()
}
