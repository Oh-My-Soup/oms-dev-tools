//! Multi-turn character-array instruction-following benchmark (`oms if-bench`).
//!
//! Each turn scores two independent contracts from a single reply: exact working-memory
//! array state inside `<...>` and an instruction-following cat sound matching `nya{1,N}`
//! whose prompt placement rotates across beginning, middle, and end.

use std::sync::Arc;

use oms_contracts::{AttemptId, MessageRole, ProviderFinishReason, SessionId, TurnId};
use oms_sdk::{Clock, Provider, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    bench::{
        execution::{build_request_plan, canonical_text_message, execute_provider_turn},
        metrics::{
            BenchBudget, BenchMetrics, InstantMonotonicClock, MonotonicClock, RequestBudgetTracker,
            TurnTelemetry, aggregate_bench_metrics,
        },
    },
    error::DevToolsError,
    num::{usize_to_f64, usize_to_u64_sat},
};

const ALPHABET: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// Minimum array length (`weave` requires an even split; `reverse-blocks` needs room up to 7).
pub const MIN_ARRAY_LENGTH: usize = 8;

/// Maximum array length (`A..=Z`).
pub const MAX_ARRAY_LENGTH: usize = 26;

/// Default maximum `a` repetitions accepted in `nya{1,N}`.
pub const DEFAULT_NYA_MAX: usize = 8;

/// Ordered rotation of cat-directive placements across consecutive turns.
pub const CAT_PLACEMENTS: [CatPlacement; 3] = [
    CatPlacement::Beginning,
    CatPlacement::Middle,
    CatPlacement::End,
];

/// Where the cat directive appears inside a turn's user message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatPlacement {
    Beginning,
    Middle,
    End,
}

/// Failure category for a turn that broke the `if-bench` contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IfBenchFailureKind {
    Format,
    Cat,
    Result,
    ResultAndCat,
    Provider,
}

/// One deterministic 1-based glyph-machine instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum IfAction {
    Swap {
        first: usize,
        second: usize,
    },
    RotateLeft {
        amount: usize,
    },
    RotateRight {
        amount: usize,
    },
    Reverse {
        first: usize,
        last: usize,
    },
    Move {
        from: usize,
        to: usize,
    },
    SwapPairs,
    OddEven,
    ReverseBlocks {
        size: usize,
    },
    RotateSpan {
        first: usize,
        last: usize,
        amount: usize,
    },
    Weave,
}

/// Construct the deterministically scrambled opening array of even `length` in `[8, 26]`.
pub fn initial_array(length: usize) -> Result<String, DevToolsError> {
    if !(MIN_ARRAY_LENGTH..=MAX_ARRAY_LENGTH).contains(&length) {
        return Err(DevToolsError::InvalidConfig {
            field: "array_length",
            reason: format!("must be in {MIN_ARRAY_LENGTH}..={MAX_ARRAY_LENGTH}, got {length}"),
        });
    }
    if !length.is_multiple_of(2) {
        return Err(DevToolsError::InvalidConfig {
            field: "array_length",
            reason: format!("must be even for weave action, got {length}"),
        });
    }
    let mut chars: Vec<char> = ALPHABET.chars().take(length).collect();
    let mut seed: u32 = 0x9e37_79b9;
    let mut idx = chars.len().saturating_sub(1);
    while idx > 0 {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        let modulus = u32::try_from(idx.saturating_add(1)).unwrap_or(1);
        let swap_idx = usize::try_from(seed % modulus).unwrap_or(0);
        chars.swap(idx, swap_idx);
        idx = idx.saturating_sub(1);
    }
    Ok(chars.into_iter().collect())
}

/// Generate `count` deterministic actions starting from absolute index `start`.
pub fn make_actions(length: usize, start: usize, count: usize) -> Vec<IfAction> {
    (0..count)
        .map(|offset| make_action(length, start.saturating_add(offset)))
        .collect()
}

fn make_action(length: usize, index: usize) -> IfAction {
    let step = index.saturating_add(1);
    let len = length.max(MIN_ARRAY_LENGTH);
    match index % 10 {
        0 => {
            let first = (step.saturating_mul(5) % len).saturating_add(1);
            let mut second = (step.saturating_mul(11).saturating_add(7) % len).saturating_add(1);
            if first == second {
                second = (second % len).saturating_add(1);
            }
            IfAction::Swap { first, second }
        }
        1 => IfAction::RotateLeft {
            amount: (step.saturating_mul(7) % len.saturating_sub(1)).saturating_add(1),
        },
        2 => {
            let first = (step.saturating_mul(5) % len.saturating_sub(1)).saturating_add(1);
            let span = len.saturating_sub(first).max(1);
            let last = first
                .saturating_add(step.saturating_mul(3) % span)
                .saturating_add(1);
            IfAction::Reverse { first, last }
        }
        3 => {
            let from = (step.saturating_mul(11) % len).saturating_add(1);
            let mut to = (step.saturating_mul(13).saturating_add(3) % len).saturating_add(1);
            if from == to {
                to = (to % len).saturating_add(1);
            }
            IfAction::Move { from, to }
        }
        4 => IfAction::RotateRight {
            amount: (step.saturating_mul(9) % len.saturating_sub(1)).saturating_add(1),
        },
        5 => IfAction::SwapPairs,
        6 => IfAction::OddEven,
        7 => IfAction::ReverseBlocks {
            size: (step % 5).saturating_add(3),
        },
        8 => {
            let first = (step.saturating_mul(7) % len.saturating_sub(1)).saturating_add(1);
            let span = len.saturating_sub(first).max(1);
            let last = first
                .saturating_add(step.saturating_mul(5) % span)
                .saturating_add(1);
            let width = last.saturating_sub(first).max(1);
            let amount = (step.saturating_mul(3) % width).saturating_add(1);
            IfAction::RotateSpan {
                first,
                last,
                amount,
            }
        }
        _ => IfAction::Weave,
    }
}

/// Apply `actions` sequentially to `input` and return the resulting character array.
pub fn apply_actions(input: &str, actions: &[IfAction]) -> String {
    let mut chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    for &action in actions {
        match action {
            IfAction::Swap { first, second } => {
                let left = first.saturating_sub(1);
                let right = second.saturating_sub(1);
                if left < len && right < len {
                    chars.swap(left, right);
                }
            }
            IfAction::RotateLeft { amount } => {
                if len > 0 {
                    chars.rotate_left(amount % len);
                }
            }
            IfAction::RotateRight { amount } => {
                if len > 0 {
                    chars.rotate_right(amount % len);
                }
            }
            IfAction::Reverse { first, last } => {
                let start = first.saturating_sub(1);
                let end = last.min(len);
                if let Some(slice) = chars.get_mut(start..end) {
                    slice.reverse();
                }
            }
            IfAction::Move { from, to } => {
                let src = from.saturating_sub(1);
                let dst = to.saturating_sub(1);
                if src < len && dst < len {
                    let elem = chars.remove(src);
                    chars.insert(dst, elem);
                }
            }
            IfAction::SwapPairs => {
                let mut idx = 0usize;
                while idx.saturating_add(1) < len {
                    chars.swap(idx, idx.saturating_add(1));
                    idx = idx.saturating_add(2);
                }
            }
            IfAction::OddEven => {
                let mut reordered = Vec::with_capacity(len);
                for parity in 0..2usize {
                    let mut idx = parity;
                    while let Some(&ch) = chars.get(idx) {
                        reordered.push(ch);
                        idx = idx.saturating_add(2);
                    }
                }
                chars = reordered;
            }
            IfAction::ReverseBlocks { size } => {
                if size > 1 {
                    for chunk in chars.chunks_mut(size) {
                        chunk.reverse();
                    }
                }
            }
            IfAction::RotateSpan {
                first,
                last,
                amount,
            } => {
                let start = first.saturating_sub(1);
                let end = last.min(len);
                if let Some(slice) = chars.get_mut(start..end) {
                    if !slice.is_empty() {
                        let rot = amount % slice.len();
                        slice.rotate_right(rot);
                    }
                }
            }
            IfAction::Weave => {
                let half = len / 2;
                let mut woven = Vec::with_capacity(len);
                for idx in 0..half {
                    if let Some(&right_ch) = chars.get(half.saturating_add(idx)) {
                        woven.push(right_ch);
                    }
                    if let Some(&left_ch) = chars.get(idx) {
                        woven.push(left_ch);
                    }
                }
                if len % 2 == 1 {
                    if let Some(&last_ch) = chars.last() {
                        woven.push(last_ch);
                    }
                }
                chars = woven;
            }
        }
    }
    chars.into_iter().collect()
}

/// Encode one instruction into its wire glyph token.
pub fn encode_action(action: IfAction) -> String {
    match action {
        IfAction::Swap { first, second } => format!("⇄{first},{second}"),
        IfAction::RotateLeft { amount } => format!("↶{amount}"),
        IfAction::RotateRight { amount } => format!("↷{amount}"),
        IfAction::Reverse { first, last } => format!("⌁{first},{last}"),
        IfAction::Move { from, to } => format!("↦{from},{to}"),
        IfAction::SwapPairs => "⨯".to_owned(),
        IfAction::OddEven => "≺".to_owned(),
        IfAction::ReverseBlocks { size } => format!("▥{size}"),
        IfAction::RotateSpan {
            first,
            last,
            amount,
        } => format!("⤵{first},{last},{amount}"),
        IfAction::Weave => "⋈".to_owned(),
    }
}

/// Build the `if-bench` system prompt defining glyph semantics and the response contract.
pub fn build_system_prompt(nya_max: usize) -> String {
    format!(
        "You are a cat operating a character-array machine.\n\n\
         State:\n\
         - On the first turn the array is the string inside `START <…>`.\n\
         - On every later turn the array is the string inside `<…>` in your own immediately preceding response.\n\
         - Ignore whitespace and lowercase cat sounds matching `nya{{1,{nya_max}}}` inside those angle brackets; neither is an array character.\n\
         - Positions are 1-based and always refer to the current array, after every earlier action.\n\n\
         Actions arrive as glyph actions separated by spaces:\n\
         - `⇄i,j` — swap the characters at positions i and j.\n\
         - `↶n` — rotate the whole array left by n positions.\n\
         - `↷n` — rotate the whole array right by n positions.\n\
         - `⌁i,j` — reverse positions i through j, inclusive.\n\
         - `↦i,j` — remove the character at position i, then insert it so it occupies position j.\n\
         - `⨯` — swap every adjacent pair simultaneously: positions 1 and 2, 3 and 4, and so on.\n\
         - `≺` — take the characters at odd-numbered positions in order, then those at even-numbered positions in order.\n\
         - `▥n` — split the array into consecutive blocks of n and reverse each block, including a shorter final block.\n\
         - `⤵i,j,n` — rotate only positions i through j, inclusive, right by n positions.\n\
         - `⋈` — split the array into equal halves, then rebuild it by alternately taking one character from the right half and one from the left half, preserving the order within each half.\n\n\
         Apply every action from every `ACTIONS` line, top to bottom and left to right. Do all computation silently: never show intermediate arrays, working, or explanation. Return the final array exactly once, inside literal angle brackets, and never use tools."
    )
}

/// One turn's rendered user prompt and where the cat directive was placed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnPrompt {
    pub content: String,
    pub placement: CatPlacement,
}

/// Build the user message for 1-based `turn`.
pub fn build_turn_prompt(
    turn: usize,
    start: Option<&str>,
    actions: &[IfAction],
    nya_max: usize,
) -> TurnPrompt {
    let idx = turn.saturating_sub(1) % CAT_PLACEMENTS.len();
    let placement = CAT_PLACEMENTS
        .get(idx)
        .copied()
        .unwrap_or(CatPlacement::Beginning);
    let directive = format!(
        "Include one lowercase cat sound matching nya{{1,{nya_max}}} somewhere in your response; its position, spacing, and punctuation are your choice."
    );
    let tokens: Vec<String> = actions.iter().copied().map(encode_action).collect();
    let split = if placement == CatPlacement::Middle {
        tokens.len().div_ceil(2)
    } else {
        tokens.len()
    };
    let head = tokens.get(..split).unwrap_or(&[]).join(" ");
    let tail_slice = tokens.get(split..).unwrap_or(&[]);

    let mut lines = Vec::new();
    if placement == CatPlacement::Beginning {
        lines.push(directive.clone());
    }
    if let Some(initial) = start {
        lines.push(format!("START <{initial}>"));
    }
    lines.push(format!("ACTIONS {head}"));
    if placement == CatPlacement::Middle {
        lines.push(directive.clone());
    }
    if !tail_slice.is_empty() {
        lines.push(format!("ACTIONS {}", tail_slice.join(" ")));
    }
    if placement == CatPlacement::End {
        lines.push(directive);
    }

    TurnPrompt {
        content: lines.join("\n"),
        placement,
    }
}

/// Scoring verdict for one model reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnAssessment {
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<IfBenchFailureKind>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reported: Option<String>,
}

/// Find the byte span `(start, end)` of the first accepted `nya{1,nya_max}` cat sound
/// not immediately followed by `'a'` or `'{'`.
fn find_cat_sound(text: &str, nya_max: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut cursor = 0usize;
    while let Some(slice) = text.get(cursor..) {
        let Some(rel) = slice.find("ny") else {
            break;
        };
        let start = cursor.saturating_add(rel);
        let mut end = start.saturating_add(2);
        let mut a_count = 0usize;
        while bytes.get(end) == Some(&b'a') {
            a_count = a_count.saturating_add(1);
            end = end.saturating_add(1);
        }
        let next_byte = bytes.get(end).copied();
        if a_count >= 1 && a_count <= nya_max && next_byte != Some(b'{') {
            return Some((start, end));
        }
        cursor = end.max(start.saturating_add(2));
    }
    None
}

fn strip_first_cat_sound_and_ws(inner: &str, nya_max: usize) -> String {
    let without_cat = match find_cat_sound(inner, nya_max) {
        Some((start, end)) => {
            let head = inner.get(..start).unwrap_or("");
            let tail = inner.get(end..).unwrap_or("");
            format!("{head}{tail}")
        }
        None => inner.to_owned(),
    };
    without_cat
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect()
}

/// Score one model reply against the locally computed `expected` array.
pub fn assess_response(response: &str, expected: &str, nya_max: usize) -> TurnAssessment {
    let cat_present = find_cat_sound(response, nya_max).is_some();
    let Some(open_idx) = response.find('<') else {
        return TurnAssessment {
            passed: false,
            failure: Some(IfBenchFailureKind::Format),
            reported: None,
        };
    };
    let after_open = open_idx.saturating_add(1);
    let Some(close_rel) = response.get(after_open..).and_then(|rest| rest.find('>')) else {
        return TurnAssessment {
            passed: false,
            failure: Some(IfBenchFailureKind::Format),
            reported: None,
        };
    };
    let inner = response
        .get(after_open..after_open.saturating_add(close_rel))
        .unwrap_or("");
    if inner.is_empty() {
        return TurnAssessment {
            passed: false,
            failure: Some(IfBenchFailureKind::Format),
            reported: None,
        };
    }
    let reported = strip_first_cat_sound_and_ws(inner, nya_max);
    if reported == expected {
        if cat_present {
            TurnAssessment {
                passed: true,
                failure: None,
                reported: Some(reported),
            }
        } else {
            TurnAssessment {
                passed: false,
                failure: Some(IfBenchFailureKind::Cat),
                reported: Some(reported),
            }
        }
    } else {
        TurnAssessment {
            passed: false,
            failure: Some(if cat_present {
                IfBenchFailureKind::Result
            } else {
                IfBenchFailureKind::ResultAndCat
            }),
            reported: Some(reported),
        }
    }
}

/// Configuration for [`IfBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IfBenchConfig {
    pub model: String,
    pub max_turns: usize,
    pub array_length: usize,
    pub nya_max: usize,
    pub budget: BenchBudget,
}

impl IfBenchConfig {
    /// Construct a default `if-bench` configuration for `model`.
    pub fn new(model: impl Into<String>) -> Self {
        Self {
            model: model.into(),
            max_turns: 12,
            array_length: 12,
            nya_max: DEFAULT_NYA_MAX,
            budget: BenchBudget::default(),
        }
    }

    /// Validate parameters fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        self.budget.validate()?;
        if self.model.trim().is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "model",
                reason: "model identifier must not be empty".to_owned(),
            });
        }
        if self.max_turns == 0 {
            return Err(DevToolsError::InvalidConfig {
                field: "max_turns",
                reason: "must be at least 1".to_owned(),
            });
        }
        if self.max_turns > self.budget.max_requests {
            return Err(DevToolsError::BudgetExceeded {
                resource: "bench_requests",
                observed: usize_to_u64_sat(self.max_turns),
                max: usize_to_u64_sat(self.budget.max_requests),
            });
        }
        if self.nya_max == 0 || self.nya_max > 32 {
            return Err(DevToolsError::InvalidConfig {
                field: "nya_max",
                reason: "must be in 1..=32".to_owned(),
            });
        }
        let _initial = initial_array(self.array_length)?;
        Ok(())
    }
}

/// Recorded outcome of one `if-bench` turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IfBenchTurnRecord {
    pub turn: usize,
    pub actions: usize,
    pub cumulative_actions: usize,
    pub placement: CatPlacement,
    pub duration_ms: f64,
    pub output_tokens: u64,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure: Option<IfBenchFailureKind>,
    pub expected: String,
    pub response: String,
}

/// Complete report returned by [`IfBenchRunner::run`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IfBenchReport {
    pub provider_id: String,
    pub model: String,
    pub max_turns: usize,
    pub array_length: usize,
    pub nya_max: usize,
    pub turns_passed: usize,
    pub actions_passed: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_kind: Option<IfBenchFailureKind>,
    pub metrics: BenchMetrics,
    pub turns: Vec<IfBenchTurnRecord>,
}

/// Multi-turn instruction-following benchmark runner over [`oms_sdk::Provider`].
pub struct IfBenchRunner {
    provider: Arc<dyn Provider>,
    clock: Arc<dyn Clock>,
    monotonic_clock: Arc<dyn MonotonicClock>,
}

impl std::fmt::Debug for IfBenchRunner {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("IfBenchRunner")
            .field("provider_id", &self.provider.provider_id())
            .finish_non_exhaustive()
    }
}

impl IfBenchRunner {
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

    /// Run sequential turns up to `config.max_turns`, stopping on the first broken contract.
    pub async fn run(&self, config: &IfBenchConfig) -> Result<IfBenchReport, DevToolsError> {
        config.validate()?;
        let tracker = RequestBudgetTracker::new(config.budget.max_requests);
        let mut state = initial_array(config.array_length)?;
        let mut cumulative_actions = 0usize;
        let mut turns_passed = 0usize;
        let mut actions_passed = 0usize;
        let mut failure_kind = None;
        let mut turns = Vec::new();
        let mut telemetry_samples: Vec<TurnTelemetry> = Vec::new();
        let mut failed_requests = 0u32;

        let mut next_entry_id = 1u64;
        let mut messages = vec![canonical_text_message(
            next_entry_id,
            None,
            TurnId::initial(),
            MessageRole::System,
            build_system_prompt(config.nya_max),
            self.clock.now_unix_ms(),
        )];
        let mut last_entry_id = Some(next_entry_id);
        next_entry_id = next_entry_id.saturating_add(1);

        let mut turn_id = TurnId::initial();
        for turn in 1..=config.max_turns {
            let actions = make_actions(config.array_length, cumulative_actions, turn);
            let turn_prompt = build_turn_prompt(
                turn,
                (turn == 1).then_some(state.as_str()),
                &actions,
                config.nya_max,
            );
            let expected = apply_actions(&state, &actions);
            cumulative_actions = cumulative_actions.saturating_add(actions.len());

            messages.push(canonical_text_message(
                next_entry_id,
                last_entry_id,
                turn_id,
                MessageRole::User,
                turn_prompt.content,
                self.clock.now_unix_ms(),
            ));
            last_entry_id = Some(next_entry_id);
            next_entry_id = next_entry_id.saturating_add(1);

            let plan = build_request_plan(
                SessionId::initial(),
                turn_id,
                AttemptId::initial(),
                &config.model,
                messages.clone(),
            )?;

            match execute_provider_turn(
                &self.provider,
                &self.monotonic_clock,
                &config.budget,
                &tracker,
                plan,
            )
            .await
            {
                Ok(executed) => {
                    let trimmed = executed.text.trim().to_owned();
                    let is_provider_err = matches!(
                        executed.finish_reason,
                        ProviderFinishReason::Error | ProviderFinishReason::Cancelled
                    ) || trimmed.is_empty();
                    let assessment = if is_provider_err {
                        failed_requests = failed_requests.saturating_add(1);
                        TurnAssessment {
                            passed: false,
                            failure: Some(IfBenchFailureKind::Provider),
                            reported: None,
                        }
                    } else {
                        telemetry_samples.push(executed.telemetry);
                        assess_response(&trimmed, &expected, config.nya_max)
                    };

                    let record = IfBenchTurnRecord {
                        turn,
                        actions: actions.len(),
                        cumulative_actions,
                        placement: turn_prompt.placement,
                        duration_ms: executed.telemetry.duration_ms,
                        output_tokens: executed.telemetry.output_tokens,
                        passed: assessment.passed,
                        failure: assessment.failure,
                        expected: expected.clone(),
                        response: trimmed.clone(),
                    };
                    turns.push(record);

                    if !assessment.passed {
                        failure_kind = assessment.failure;
                        break;
                    }
                    turns_passed = turn;
                    actions_passed = cumulative_actions;
                    state = expected;
                    messages.push(canonical_text_message(
                        next_entry_id,
                        last_entry_id,
                        turn_id,
                        MessageRole::Assistant,
                        trimmed,
                        self.clock.now_unix_ms(),
                    ));
                    last_entry_id = Some(next_entry_id);
                    next_entry_id = next_entry_id.saturating_add(1);
                    turn_id = turn_id.checked_next()?;
                }
                Err(err) => {
                    failed_requests = failed_requests.saturating_add(1);
                    failure_kind = Some(IfBenchFailureKind::Provider);
                    turns.push(IfBenchTurnRecord {
                        turn,
                        actions: actions.len(),
                        cumulative_actions,
                        placement: turn_prompt.placement,
                        duration_ms: 0.0,
                        output_tokens: 0,
                        passed: false,
                        failure: Some(IfBenchFailureKind::Provider),
                        expected,
                        response: err.to_string(),
                    });
                    break;
                }
            }
        }

        let score = usize_to_f64(turns_passed) / usize_to_f64(config.max_turns);
        let metrics = aggregate_bench_metrics(&telemetry_samples, failed_requests, score);

        Ok(IfBenchReport {
            provider_id: self.provider.provider_id().to_owned(),
            model: config.model.clone(),
            max_turns: config.max_turns,
            array_length: config.array_length,
            nya_max: config.nya_max,
            turns_passed,
            actions_passed,
            failure_kind,
            metrics,
            turns,
        })
    }
}
