//! Shared `oms_sdk::Provider` turn execution, streaming telemetry, and structured bounded concurrency.

use std::{future::Future, io, pin::Pin, sync::Arc, task::Poll, time::Duration};

use oms_contracts::{
    AttemptId, AuthorizationDomain, BranchId, CanonicalMessage, ContentBlock, ContentDigest,
    MessageRole, ModelRequestOptions, ProviderEvent, ProviderFinishReason, ProviderRequestPlan,
    RunId, SamplingParams, SessionId, TurnId,
};
use oms_sdk::Provider;
use serde::Serialize;
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;

use crate::{
    bench::metrics::{BenchBudget, MonotonicClock, RequestBudgetTracker, TurnTelemetry},
    error::DevToolsError,
    num::usize_to_u64_sat,
};

/// Reasoning token threshold above which a model is classified as using chain-of-thought.
pub(crate) const COT_REASONING_TOKEN_THRESHOLD: u64 = 32;

const HEX_DIGITS: [u8; 16] = *b"0123456789abcdef";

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

struct HasherWriter {
    hasher: Sha256,
}

impl HasherWriter {
    fn new() -> Self {
        Self {
            hasher: Sha256::new(),
        }
    }

    fn finalize_hex(self) -> String {
        let digest = self.hasher.finalize();
        let mut hex = String::with_capacity(64);
        for byte in digest {
            let high = usize::from(byte >> 4);
            let low = usize::from(byte & 0x0f);
            if let (Some(&hi_byte), Some(&lo_byte)) = (HEX_DIGITS.get(high), HEX_DIGITS.get(low)) {
                hex.push(char::from(hi_byte));
                hex.push(char::from(lo_byte));
            }
        }
        hex
    }
}

impl io::Write for HasherWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.hasher.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// Zero-allocation writer enforcing a hard byte limit during `serde_json::to_writer`.
struct BoundedCountingWriter {
    written: usize,
    observed: usize,
    max_bytes: usize,
    exceeded: bool,
}

impl BoundedCountingWriter {
    const fn new(max_bytes: usize) -> Self {
        Self {
            written: 0,
            observed: 0,
            max_bytes,
            exceeded: false,
        }
    }
}

impl io::Write for BoundedCountingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = self.written.saturating_add(buf.len());
        if next > self.max_bytes {
            self.observed = next;
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "encoded byte budget exceeded",
            ));
        }
        self.written = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn measure_bounded_json_bytes<T: Serialize>(
    value: &T,
    max_bytes: usize,
    resource: &'static str,
    context: &'static str,
) -> Result<usize, DevToolsError> {
    let mut counter = BoundedCountingWriter::new(max_bytes);
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => Ok(counter.written),
        Err(_) if counter.exceeded => Err(DevToolsError::BudgetExceeded {
            resource,
            observed: usize_to_u64_sat(counter.observed),
            max: usize_to_u64_sat(max_bytes),
        }),
        Err(source) => Err(DevToolsError::Json { context, source }),
    }
}

/// Validate the JSON-encoded prefill size of `plan` fail-closed before reserving/dispatching.
pub(crate) fn validate_encoded_prefill(
    plan: &ProviderRequestPlan,
    max_prefill_bytes: usize,
) -> Result<usize, DevToolsError> {
    measure_bounded_json_bytes(
        &(
            &plan.model,
            &plan.messages,
            &plan.tools,
            &plan.rendered_contributions,
            &plan.replay_attachments,
        ),
        max_prefill_bytes,
        "bench_prefill_bytes",
        "bench.encoded_prefill",
    )
}

/// Construct a frozen [`ProviderRequestPlan`] bound to a streaming SHA-256 `plan_digest`.
pub(crate) fn build_request_plan(
    session_id: SessionId,
    turn_id: TurnId,
    attempt_id: AttemptId,
    model: &str,
    messages: Vec<CanonicalMessage>,
) -> Result<ProviderRequestPlan, DevToolsError> {
    let mut hasher = HasherWriter::new();
    serde_json::to_writer(&mut hasher, &(&model, &messages)).map_err(|source| {
        DevToolsError::Json {
            context: "bench.plan_digest",
            source,
        }
    })?;
    let plan_digest = ContentDigest::from_hex(hasher.finalize_hex())?;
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

struct StreamBudgetState {
    first_token_at: Option<Duration>,
    streamed_text: String,
    saw_reasoning_delta: bool,
    observed_stream_bytes: usize,
    max_output_bytes: usize,
    max_output_tokens: u64,
}

impl StreamBudgetState {
    const fn new(max_output_bytes: usize, max_output_tokens: u64) -> Self {
        Self {
            first_token_at: None,
            streamed_text: String::new(),
            saw_reasoning_delta: false,
            observed_stream_bytes: 0,
            max_output_bytes,
            max_output_tokens,
        }
    }

    fn note_first_token(&mut self, monotonic_clock: &Arc<dyn MonotonicClock>) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(monotonic_clock.elapsed());
        }
    }

    fn charge_stream_bytes(&mut self, add_bytes: usize) -> Result<(), DevToolsError> {
        let next = self.observed_stream_bytes.saturating_add(add_bytes);
        if next > self.max_output_bytes {
            return Err(DevToolsError::BudgetExceeded {
                resource: "bench_output_bytes",
                observed: usize_to_u64_sat(next),
                max: usize_to_u64_sat(self.max_output_bytes),
            });
        }
        self.observed_stream_bytes = next;
        Ok(())
    }

    fn charge_json_event<T: Serialize>(
        &mut self,
        value: &T,
        context: &'static str,
    ) -> Result<(), DevToolsError> {
        let remaining = self
            .max_output_bytes
            .saturating_sub(self.observed_stream_bytes);
        let encoded =
            match measure_bounded_json_bytes(value, remaining, "bench_output_bytes", context) {
                Ok(bytes) => bytes,
                Err(DevToolsError::BudgetExceeded { observed, .. }) => {
                    return Err(DevToolsError::BudgetExceeded {
                        resource: "bench_output_bytes",
                        observed: usize_to_u64_sat(self.observed_stream_bytes)
                            .saturating_add(observed),
                        max: usize_to_u64_sat(self.max_output_bytes),
                    });
                }
                Err(err) => return Err(err),
            };
        self.charge_stream_bytes(encoded)
    }

    fn check_token_budget(
        &self,
        output_tokens: u64,
        reasoning_tokens: u64,
    ) -> Result<(), DevToolsError> {
        let observed = output_tokens.max(reasoning_tokens);
        if observed > self.max_output_tokens {
            return Err(DevToolsError::BudgetExceeded {
                resource: "bench_output_tokens",
                observed,
                max: self.max_output_tokens,
            });
        }
        Ok(())
    }

    fn on_event(
        &mut self,
        event: ProviderEvent,
        monotonic_clock: &Arc<dyn MonotonicClock>,
    ) -> Result<(), DevToolsError> {
        match event {
            ProviderEvent::TextDelta { delta } => {
                if !delta.is_empty() {
                    self.note_first_token(monotonic_clock);
                }
                self.charge_stream_bytes(delta.len())?;
                self.streamed_text.push_str(&delta);
            }
            ProviderEvent::ReasoningDelta { delta } => {
                if !delta.is_empty() {
                    self.saw_reasoning_delta = true;
                    self.note_first_token(monotonic_clock);
                }
                self.charge_stream_bytes(delta.len())?;
            }
            ProviderEvent::ToolCallProposed(spec) => {
                self.note_first_token(monotonic_clock);
                self.charge_json_event(&spec, "bench.stream_tool_call")?;
            }
            ProviderEvent::ToolCallArgumentsDelta { delta_json, .. } => {
                if !delta_json.is_empty() {
                    self.note_first_token(monotonic_clock);
                }
                self.charge_stream_bytes(delta_json.len())?;
            }
            ProviderEvent::UsageUpdate(usage) => {
                self.check_token_budget(usage.output_tokens, usage.reasoning_tokens)?;
            }
            ProviderEvent::ReplayAttachmentProduced(attachment) => {
                self.charge_json_event(&attachment, "bench.stream_replay_attachment")?;
            }
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            } => {
                let extra = message
                    .len()
                    .saturating_add(provider_code.as_ref().map_or(0, String::len));
                self.charge_stream_bytes(extra)?;
            }
            ProviderEvent::Completed(completed) => {
                self.check_token_budget(
                    completed.usage.output_tokens,
                    completed.usage.reasoning_tokens,
                )?;
                validate_completed_payload_bytes(&completed, self.max_output_bytes)?;
            }
            ProviderEvent::RequestAcknowledged { .. } | ProviderEvent::ContinuationUpdated(_) => {}
        }
        Ok(())
    }
}

fn charge_result_bytes(
    total: &mut usize,
    add_bytes: usize,
    max_output_bytes: usize,
) -> Result<(), DevToolsError> {
    let next = total.saturating_add(add_bytes);
    if next > max_output_bytes {
        return Err(DevToolsError::BudgetExceeded {
            resource: "bench_output_bytes",
            observed: usize_to_u64_sat(next),
            max: usize_to_u64_sat(max_output_bytes),
        });
    }
    *total = next;
    Ok(())
}

fn charge_result_json<T: Serialize>(
    total: &mut usize,
    value: &T,
    max_output_bytes: usize,
    context: &'static str,
) -> Result<(), DevToolsError> {
    let remaining = max_output_bytes.saturating_sub(*total);
    let bytes = match measure_bounded_json_bytes(value, remaining, "bench_output_bytes", context) {
        Ok(size) => size,
        Err(DevToolsError::BudgetExceeded { observed, .. }) => {
            return Err(DevToolsError::BudgetExceeded {
                resource: "bench_output_bytes",
                observed: usize_to_u64_sat(*total).saturating_add(observed),
                max: usize_to_u64_sat(max_output_bytes),
            });
        }
        Err(err) => return Err(err),
    };
    charge_result_bytes(total, bytes, max_output_bytes)
}

fn validate_completed_payload_bytes(
    completed: &oms_contracts::ProviderTurnResult,
    max_output_bytes: usize,
) -> Result<(), DevToolsError> {
    let mut total = 0usize;
    for block in &completed.assistant_content {
        match block {
            ContentBlock::Text { text } => {
                charge_result_bytes(&mut total, text.len(), max_output_bytes)?;
            }
            ContentBlock::Reasoning { text, signature } => {
                let bytes = text
                    .len()
                    .saturating_add(signature.as_ref().map_or(0, String::len));
                charge_result_bytes(&mut total, bytes, max_output_bytes)?;
            }
            ContentBlock::ToolCall(spec) => {
                charge_result_json(&mut total, spec, max_output_bytes, "bench.completed_tool")?;
            }
            ContentBlock::ToolResult(result_block) => {
                charge_result_json(
                    &mut total,
                    result_block,
                    max_output_bytes,
                    "bench.completed_tool_result",
                )?;
            }
            ContentBlock::ImageRef { .. }
            | ContentBlock::ArtifactRef { .. }
            | ContentBlock::Redacted { .. } => {
                charge_result_json(&mut total, block, max_output_bytes, "bench.completed_block")?;
            }
        }
    }
    for tool_call in &completed.tool_calls {
        charge_result_json(
            &mut total,
            tool_call,
            max_output_bytes,
            "bench.completed_tool_calls",
        )?;
    }
    for attachment in &completed.replay_attachments {
        charge_result_json(
            &mut total,
            attachment,
            max_output_bytes,
            "bench.completed_replay",
        )?;
    }
    Ok(())
}

/// Execute a single streaming turn over `provider`, validating encoded prefill and binding
/// [`SamplingParams::max_output_tokens`] via [`Provider::stream_turn_with_options`] before
/// dispatch, enforcing output byte/token budgets mid-stream, and measuring elapsed timing
/// exclusively through `monotonic_clock` (`CS-37`, `CS-51`, `CS-52`).
pub(crate) async fn execute_provider_turn(
    provider: &Arc<dyn Provider>,
    monotonic_clock: &Arc<dyn MonotonicClock>,
    budget: &BenchBudget,
    tracker: &RequestBudgetTracker,
    plan: ProviderRequestPlan,
) -> Result<ExecutedTurn, DevToolsError> {
    budget.validate()?;
    let _prefill_bytes = validate_encoded_prefill(&plan, budget.max_prefill_bytes)?;

    let sampling = SamplingParams::new().with_max_output_tokens(budget.max_output_tokens)?;
    let options = ModelRequestOptions::new().with_sampling(sampling)?;
    let envelope = plan.with_options(options);

    let _reserved = tracker.try_reserve()?;

    let max_output_bytes = budget.max_output_bytes();
    let max_output_tokens = u64::from(budget.max_output_tokens);
    let started_at = monotonic_clock.elapsed();
    let (event_tx, mut event_rx) = mpsc::channel::<ProviderEvent>(64);

    let timeout_duration = Duration::from_millis(budget.request_timeout_ms);
    let mut deadline = std::pin::pin!(tokio::time::sleep(timeout_duration));
    let mut provider_fut = std::pin::pin!(provider.stream_turn_with_options(envelope, event_tx));
    let mut stream_state = StreamBudgetState::new(max_output_bytes, max_output_tokens);
    let mut channel_open = true;

    let turn_result = std::future::poll_fn(|cx| {
        if deadline.as_mut().poll(cx).is_ready() {
            return Poll::Ready(Err(DevToolsError::Timeout {
                operation: "provider.stream_turn_with_options",
                timeout_ms: budget.request_timeout_ms,
            }));
        }

        if channel_open {
            loop {
                match event_rx.poll_recv(cx) {
                    Poll::Ready(Some(event)) => {
                        if let Err(err) = stream_state.on_event(event, monotonic_clock) {
                            return Poll::Ready(Err(err));
                        }
                    }
                    Poll::Ready(None) => {
                        channel_open = false;
                        break;
                    }
                    Poll::Pending => break,
                }
            }
        }

        match provider_fut.as_mut().poll(cx) {
            Poll::Ready(result) => {
                if result.is_ok() && channel_open {
                    while let Ok(event) = event_rx.try_recv() {
                        if let Err(err) = stream_state.on_event(event, monotonic_clock) {
                            return Poll::Ready(Err(err));
                        }
                    }
                }
                Poll::Ready(result.map_err(DevToolsError::from))
            }
            Poll::Pending => {
                if channel_open {
                    loop {
                        match event_rx.poll_recv(cx) {
                            Poll::Ready(Some(event)) => {
                                if let Err(err) = stream_state.on_event(event, monotonic_clock) {
                                    return Poll::Ready(Err(err));
                                }
                            }
                            Poll::Ready(None) => {
                                channel_open = false;
                                break;
                            }
                            Poll::Pending => break,
                        }
                    }
                }
                Poll::Pending
            }
        }
    })
    .await?;

    let ended_at = monotonic_clock.elapsed();

    stream_state.check_token_budget(
        turn_result.usage.output_tokens,
        turn_result.usage.reasoning_tokens,
    )?;

    let mut final_text = String::new();
    let mut total_result_bytes = 0usize;
    let mut has_reasoning_block = stream_state.saw_reasoning_delta;
    let mut has_visible_content = false;

    for block in &turn_result.assistant_content {
        match block {
            ContentBlock::Text { text } => {
                charge_result_bytes(&mut total_result_bytes, text.len(), max_output_bytes)?;
                if !text.is_empty() {
                    has_visible_content = true;
                    final_text.push_str(text);
                }
            }
            ContentBlock::Reasoning { text, signature } => {
                let reasoning_bytes = text
                    .len()
                    .saturating_add(signature.as_ref().map_or(0, String::len));
                charge_result_bytes(&mut total_result_bytes, reasoning_bytes, max_output_bytes)?;
                if !text.trim().is_empty() {
                    has_reasoning_block = true;
                    has_visible_content = true;
                }
            }
            ContentBlock::ToolCall(spec) => {
                charge_result_json(
                    &mut total_result_bytes,
                    spec,
                    max_output_bytes,
                    "bench.result_tool_call",
                )?;
                has_visible_content = true;
            }
            ContentBlock::ToolResult(result_block) => {
                charge_result_json(
                    &mut total_result_bytes,
                    result_block,
                    max_output_bytes,
                    "bench.result_tool_result",
                )?;
            }
            ContentBlock::ImageRef { .. } | ContentBlock::ArtifactRef { .. } => {
                charge_result_json(
                    &mut total_result_bytes,
                    block,
                    max_output_bytes,
                    "bench.result_block",
                )?;
                has_visible_content = true;
            }
            ContentBlock::Redacted { .. } => {
                charge_result_json(
                    &mut total_result_bytes,
                    block,
                    max_output_bytes,
                    "bench.result_redacted",
                )?;
            }
        }
    }

    for tool_call in &turn_result.tool_calls {
        charge_result_json(
            &mut total_result_bytes,
            tool_call,
            max_output_bytes,
            "bench.result_tool_calls",
        )?;
        has_visible_content = true;
    }

    for attachment in &turn_result.replay_attachments {
        charge_result_json(
            &mut total_result_bytes,
            attachment,
            max_output_bytes,
            "bench.result_replay",
        )?;
    }

    if final_text.is_empty() && !stream_state.streamed_text.is_empty() {
        charge_result_bytes(
            &mut total_result_bytes,
            stream_state.streamed_text.len(),
            max_output_bytes,
        )?;
        final_text = stream_state.streamed_text;
        has_visible_content = true;
    }

    let duration = ended_at.saturating_sub(started_at);
    let ttft = stream_state.first_token_at.map_or(duration, |first| {
        first.saturating_sub(started_at).min(duration)
    });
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
        first_token_streamed: stream_state.first_token_at.is_some(),
        telemetry: TurnTelemetry {
            ttft_ms: ttft.as_secs_f64() * 1_000.0,
            duration_ms: duration.as_secs_f64() * 1_000.0,
            input_tokens,
            output_tokens,
        },
    })
}

/// Run `total_jobs` indexed async tasks with structured in-place concurrency bounded strictly
/// by `max_concurrency`.
///
/// Zero tasks are spawned onto detached `JoinHandle`s: dropping this future synchronously
/// cancels and drops every in-flight job and never starts queued work.
pub(crate) async fn run_bounded_concurrent<T, F, Fut>(
    total_jobs: usize,
    max_concurrency: usize,
    make_job: F,
) -> Vec<T>
where
    F: Fn(usize) -> Fut,
    Fut: Future<Output = T> + Send,
{
    let concurrency = max_concurrency.max(1);
    let mut next_job = 0usize;
    let mut active: Vec<(usize, Pin<Box<Fut>>)> = Vec::with_capacity(concurrency.min(total_jobs));
    let mut results: Vec<Option<T>> = (0..total_jobs).map(|_| None).collect();

    std::future::poll_fn(|cx| {
        while active.len() < concurrency && next_job < total_jobs {
            let job_idx = next_job;
            next_job = next_job.saturating_add(1);
            active.push((job_idx, Box::pin(make_job(job_idx))));
        }

        let mut pos = 0usize;
        while pos < active.len() {
            let polled = match active.get_mut(pos) {
                Some((_, fut)) => fut.as_mut().poll(cx),
                None => break,
            };
            match polled {
                Poll::Ready(value) => {
                    let (job_idx, _) = active.swap_remove(pos);
                    if let Some(slot) = results.get_mut(job_idx) {
                        *slot = Some(value);
                    }
                    if next_job < total_jobs {
                        let next_idx = next_job;
                        next_job = next_job.saturating_add(1);
                        active.push((next_idx, Box::pin(make_job(next_idx))));
                    }
                }
                Poll::Pending => {
                    pos = pos.saturating_add(1);
                }
            }
        }

        if active.is_empty() && next_job >= total_jobs {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;

    results.into_iter().flatten().collect()
}
