//! Integration tests for throughput, instruction-following, working-memory, and size benchmarks.

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ContentBlock, MessageRole, ProjectionConstraints, ProviderEvent, ProviderFinishReason,
    ProviderRequestPlan, ProviderTurnResult, TokenUsage,
};
use oms_dev_tools::{
    BenchBudget, DevToolsError, IfBenchConfig, IfBenchRunner, SizeBenchConfig, SizeBenchRunner,
    ThroughputBenchConfig, ThroughputBenchRunner, WmBenchConfig, WmBenchRunner,
    bench::{
        CatPlacement, CorpusProfile, IfAction, IfBenchFailureKind, RetrievalMode, SearchStage,
        ThroughputProfile, WmBenchResult, WmBenchScore, apply_actions, assess_response,
        build_turn_prompt, doubling_rungs, encode_action, format_param_count,
        format_reference_comparison, format_tier_sparkline, initial_array, load_embedded_probes,
        make_actions, make_wm_bench_case, parse_fact_year, parse_verbatim_word, score_fact_probe,
        score_verbatim_probe, score_wm_bench_reply, summarize_size_bench,
    },
};
use oms_sdk::{FixedClock, Provider, SdkError};
use tokio::sync::mpsc;

type ReplyBuilder = dyn Fn(&ProviderRequestPlan) -> MockReply + Send + Sync;

struct MockReply {
    text: String,
    reasoning: Option<String>,
    ttft_advance_ms: u64,
    decode_advance_ms: u64,
    delay_real_ms: u64,
    input_tokens: u64,
    output_tokens: u64,
    reasoning_tokens: u64,
    finish_reason: ProviderFinishReason,
    stream_delta: bool,
}

impl MockReply {
    fn simple(text: impl Into<String>, output_tokens: u64) -> Self {
        Self {
            text: text.into(),
            reasoning: None,
            ttft_advance_ms: 25,
            decode_advance_ms: 75,
            delay_real_ms: 0,
            input_tokens: 120,
            output_tokens,
            reasoning_tokens: 0,
            finish_reason: ProviderFinishReason::Stop,
            stream_delta: true,
        }
    }
}

struct MockProvider {
    id: String,
    clock: Arc<FixedClock>,
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    builder: Box<ReplyBuilder>,
}

impl MockProvider {
    fn new(
        id: &str,
        clock: Arc<FixedClock>,
        builder: impl Fn(&ProviderRequestPlan) -> MockReply + Send + Sync + 'static,
    ) -> Self {
        Self {
            id: id.to_owned(),
            clock,
            in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
            builder: Box::new(builder),
        }
    }

    fn peak_concurrency(&self) -> usize {
        self.peak_in_flight.load(Ordering::Acquire)
    }
}

#[async_trait]
impl Provider for MockProvider {
    fn provider_id(&self) -> &str {
        &self.id
    }

    async fn projection_constraints(
        &self,
        _plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(ProjectionConstraints::default())
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        let active = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        let _ = self.peak_in_flight.fetch_max(active, Ordering::AcqRel);

        let reply = (self.builder)(&plan);
        if reply.delay_real_ms > 0 {
            tokio::time::sleep(Duration::from_millis(reply.delay_real_ms)).await;
        }
        self.clock.advance_ms(reply.ttft_advance_ms);
        if reply.stream_delta && !reply.text.is_empty() {
            drop(
                event_tx
                    .send(ProviderEvent::TextDelta {
                        delta: reply.text.clone(),
                    })
                    .await,
            );
        }
        self.clock.advance_ms(reply.decode_advance_ms);

        self.in_flight.fetch_sub(1, Ordering::AcqRel);

        let mut content = Vec::new();
        if let Some(reasoning) = reply.reasoning {
            content.push(ContentBlock::Reasoning {
                text: reasoning,
                signature: None,
            });
        }
        if !reply.text.is_empty() {
            content.push(ContentBlock::Text { text: reply.text });
        }
        let result = ProviderTurnResult {
            response_id: Some("resp-mock".to_owned()),
            assistant_content: content,
            tool_calls: Vec::new(),
            finish_reason: reply.finish_reason,
            usage: TokenUsage {
                input_tokens: reply.input_tokens,
                output_tokens: reply.output_tokens,
                cached_input_tokens: 0,
                reasoning_tokens: reply.reasoning_tokens,
            },
            replay_attachments: Vec::new(),
            continuation: None,
        };
        drop(
            event_tx
                .send(ProviderEvent::Completed(result.clone()))
                .await,
        );
        Ok(result)
    }
}

#[tokio::test]
async fn throughput_bench_measures_ttft_tps_and_respects_concurrency_limit() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let provider = Arc::new(MockProvider::new(
        "mock-throughput",
        Arc::clone(&clock),
        |_| {
            let mut reply = MockReply::simple("deterministic response", 50);
            reply.delay_real_ms = 10;
            reply
        },
    ));

    let runner = ThroughputBenchRunner::with_clock(provider.clone(), clock);
    let mut config = ThroughputBenchConfig::new("mock-model", ThroughputProfile::Mix);
    config.runs = 6;
    config.prefill_bytes = 1_024;
    config.budget.max_concurrency = 2;
    config.budget.max_requests = 10;

    let report = runner
        .run(&config)
        .await
        .expect("throughput bench succeeds");
    assert_eq!(report.runs.len(), 6);
    assert_eq!(report.metrics.succeeded_requests, 6);
    assert_eq!(report.metrics.failed_requests, 0);
    assert!((report.metrics.score - 1.0).abs() < f64::EPSILON);
    assert!(report.metrics.ttft_ms > 0.0);
    assert!(report.metrics.tps > 0.0);
    assert_eq!(report.by_challenge.len(), 3);
    assert!(provider.peak_concurrency() <= 2);
}

#[tokio::test]
async fn throughput_bench_rejects_budget_exceeding_max_requests_and_empty_streams() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let provider = Arc::new(MockProvider::new("mock-empty", Arc::clone(&clock), |_| {
        let mut reply = MockReply::simple("", 0);
        reply.stream_delta = false;
        reply
    }));
    let runner = ThroughputBenchRunner::with_clock(provider, clock);

    let mut over_budget = ThroughputBenchConfig::new("mock-model", ThroughputProfile::Chat);
    over_budget.runs = 5;
    over_budget.budget.max_requests = 4;
    assert!(matches!(
        runner.run(&over_budget).await,
        Err(DevToolsError::BudgetExceeded {
            resource: "bench_requests",
            ..
        })
    ));

    let mut empty_cfg = ThroughputBenchConfig::new("mock-model", ThroughputProfile::Chat);
    empty_cfg.runs = 2;
    let report = runner
        .run(&empty_cfg)
        .await
        .expect("report returns failures");
    assert_eq!(report.metrics.succeeded_requests, 0);
    assert_eq!(report.metrics.failed_requests, 2);
    assert!((report.metrics.score - 0.0).abs() < f64::EPSILON);
}

#[tokio::test]
async fn if_bench_applies_all_ten_glyph_actions_and_scores_cat_directives() {
    let start = initial_array(10).expect("valid even array");
    assert_eq!(start.len(), 10);
    assert!(initial_array(9).is_err());
    assert!(initial_array(6).is_err());

    let actions = make_actions(10, 0, 10);
    assert_eq!(actions.len(), 10);
    let encoded: Vec<String> = actions.iter().copied().map(encode_action).collect();
    assert!(encoded.contains(&"⨯".to_owned()));
    assert!(encoded.contains(&"≺".to_owned()));
    assert!(encoded.contains(&"⋈".to_owned()));
    let after = apply_actions(&start, &actions);
    assert_eq!(after.len(), 10);

    // Check individual deterministic action transformations.
    assert_eq!(
        apply_actions(
            "ABCDEF",
            &[IfAction::Swap {
                first: 1,
                second: 6
            }]
        ),
        "FBCDEA"
    );
    assert_eq!(
        apply_actions("ABCDEF", &[IfAction::RotateLeft { amount: 2 }]),
        "CDEFAB"
    );
    assert_eq!(
        apply_actions("ABCDEF", &[IfAction::RotateRight { amount: 2 }]),
        "EFABCD"
    );
    assert_eq!(
        apply_actions("ABCDEF", &[IfAction::Reverse { first: 2, last: 5 }]),
        "AEDCBF"
    );
    assert_eq!(
        apply_actions("ABCDEF", &[IfAction::Move { from: 5, to: 2 }]),
        "AEBCDF"
    );
    assert_eq!(apply_actions("ABCDEF", &[IfAction::SwapPairs]), "BADCFE");
    assert_eq!(apply_actions("ABCDEF", &[IfAction::OddEven]), "ACEBDF");
    assert_eq!(
        apply_actions("ABCDEFG", &[IfAction::ReverseBlocks { size: 3 }]),
        "CBAFEDG"
    );
    assert_eq!(
        apply_actions(
            "ABCDEF",
            &[IfAction::RotateSpan {
                first: 2,
                last: 5,
                amount: 1
            }]
        ),
        "AEBCDF"
    );
    assert_eq!(apply_actions("ABCDEF", &[IfAction::Weave]), "DAEBFC");

    // Cat directive rotation & scoring contract.
    assert_eq!(
        build_turn_prompt(1, Some(&start), &actions[..1], 8).placement,
        CatPlacement::Beginning
    );
    assert_eq!(
        build_turn_prompt(2, None, &actions[1..3], 8).placement,
        CatPlacement::Middle
    );
    assert_eq!(
        build_turn_prompt(3, None, &actions[3..6], 8).placement,
        CatPlacement::End
    );
    assert!(assess_response("nyaa <ABCDEF>", "ABCDEF", 8).passed);
    assert_eq!(
        assess_response("nya{1,8} <ABCDEF>", "ABCDEF", 8).failure,
        Some(IfBenchFailureKind::Cat)
    );
    assert_eq!(
        assess_response("nyaaaaaaaaa <ABCDEF>", "ABCDEF", 8).failure,
        Some(IfBenchFailureKind::Cat)
    );
    assert_eq!(
        assess_response("no brackets nya", "ABCDEF", 8).failure,
        Some(IfBenchFailureKind::Format)
    );

    // End-to-end IfBenchRunner passing 2 turns and failing on turn 3 (missing cat sound).
    let expected_turn1 = apply_actions(&initial_array(8).unwrap(), &make_actions(8, 0, 1));
    let expected_turn2 = apply_actions(&expected_turn1, &make_actions(8, 1, 2));
    let expected_turn3 = apply_actions(&expected_turn2, &make_actions(8, 3, 3));

    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let provider = Arc::new(MockProvider::new(
        "mock-if",
        Arc::clone(&clock),
        move |plan| {
            let user_turns = plan
                .messages
                .iter()
                .filter(|msg| msg.role == MessageRole::User)
                .count();
            match user_turns {
                1 => MockReply::simple(format!("nya <{expected_turn1}>"), 12),
                2 => MockReply::simple(format!("<{expected_turn2}> nyaaa"), 12),
                _ => MockReply::simple(format!("<{expected_turn3}>"), 12),
            }
        },
    ));

    let runner = IfBenchRunner::with_clock(provider, clock);
    let mut cfg = IfBenchConfig::new("mock-model");
    cfg.array_length = 8;
    cfg.max_turns = 4;

    let report = runner.run(&cfg).await.expect("if-bench completes");
    assert_eq!(report.turns_passed, 2);
    assert_eq!(report.actions_passed, 3);
    assert_eq!(report.failure_kind, Some(IfBenchFailureKind::Cat));
    assert!((report.metrics.score - 0.5).abs() < f64::EPSILON);
}

#[tokio::test]
async fn wm_bench_runs_doubling_and_bisection_and_computes_span_estimate() {
    assert_eq!(doubling_rungs(4, 20), vec![4, 8, 16, 20]);
    let case_eight = make_wm_bench_case(42, 8).expect("valid fixture");
    assert_eq!(case_eight.input.lines().count(), 8);
    assert_eq!(case_eight.expected.lines().count(), 4);

    assert!(matches!(
        score_wm_bench_reply(&case_eight.expected, &case_eight.expected),
        WmBenchScore::Pass {
            matched: 4,
            expected_count: 4,
            ..
        }
    ));
    let reversed: String = case_eight
        .expected
        .lines()
        .rev()
        .collect::<Vec<_>>()
        .join("\n");
    assert!(matches!(
        score_wm_bench_reply(&reversed, &case_eight.expected),
        WmBenchScore::Order { .. }
    ));
    assert!(matches!(
        score_wm_bench_reply("not a valid line", &case_eight.expected),
        WmBenchScore::Format { .. }
    ));

    // Mock model passes every list with size <= 10 and fails size > 10 with CoT reasoning.
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let provider = Arc::new(MockProvider::new("mock-wm", Arc::clone(&clock), |plan| {
        let user_text = plan
            .messages
            .last()
            .and_then(|msg| msg.content.first())
            .and_then(|block| match block {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .unwrap_or("");
        let size = user_text.lines().count();
        let fixture = make_wm_bench_case(7, size).expect("fixture");
        let answer = if size <= 10 {
            fixture.expected
        } else {
            // Drop the last expected Korean entry to trigger a Selection failure.
            fixture
                .expected
                .lines()
                .take(1)
                .collect::<Vec<_>>()
                .join("\n")
        };
        let mut reply = MockReply::simple(answer, 40);
        reply.reasoning_tokens = 64;
        reply
    }));

    let runner = WmBenchRunner::with_clock(provider, clock);
    let mut cfg = WmBenchConfig::new("mock-model");
    cfg.seed = 7;
    cfg.start = 4;
    cfg.max = 32;
    cfg.refine = 2;

    let report = runner.run(&cfg).await.expect("wm-bench completes");
    assert_eq!(report.largest_pass, Some(10));
    assert_eq!(report.stop_size, Some(12));
    assert_eq!(report.estimate.mode, RetrievalMode::Cot);
    assert_eq!(report.estimate.span, Some(11));
    assert!(report.estimate.reference.is_some());
    assert!(
        report
            .attempts
            .iter()
            .any(|attempt| attempt.stage == SearchStage::Double)
    );
    assert!(
        report
            .attempts
            .iter()
            .any(|attempt| attempt.stage == SearchStage::Bisect)
    );
    assert!(report.attempts.iter().any(|attempt| matches!(
        attempt.result,
        WmBenchResult::Scored(WmBenchScore::Selection { .. })
    )));
    assert_ne!(format_reference_comparison(52, RetrievalMode::Cot), "");
}

#[tokio::test]
async fn size_bench_scores_factual_and_verbatim_probes_with_calibrated_estimates() {
    assert_eq!(parse_fact_year("Founded in 1847."), Some(1847));
    assert_eq!(parse_fact_year("I cannot recall."), None);
    assert_eq!(parse_verbatim_word("  \"Flamingoes,\" "), "flamingoes");
    assert_eq!(format_param_count(3.64), "3.6B");
    assert_eq!(format_param_count(67.2), "67B");
    assert_eq!(format_param_count(1_400.0), "1.4T");
    assert_eq!(
        format_tier_sparkline(&[
            Some(1.0),
            Some(0.5),
            Some(0.0),
            None,
            Some(0.25),
            Some(0.75)
        ]),
        "█▄·-▂▆"
    );

    let facts_scored = vec![
        score_fact_probe("1821", 1821, 1),
        score_fact_probe("unknown", 1854, 2),
    ];
    let verbatim_scored = vec![
        score_verbatim_probe("flamingoes", "flamingoes"),
        score_verbatim_probe("fingering", "fingering"),
    ];
    let summary = summarize_size_bench(&facts_scored, &verbatim_scored);
    assert!(summary.estimate.is_lower_bound);
    assert_eq!(summary.estimate.profile, CorpusProfile::VerbatimSkew);
    assert!(summary.estimate.total_b.is_some());

    // End-to-end SizeBenchRunner answering embedded probes cleanly.
    let corpus = load_embedded_probes().expect("embedded probes parse");
    assert_eq!(corpus.facts.len(), 96);
    assert_eq!(corpus.verbatim.len(), 96);

    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let corpus_for_mock = Arc::new(corpus);
    let provider = Arc::new(MockProvider::new(
        "mock-size",
        Arc::clone(&clock),
        move |plan| {
            let prompt = plan
                .messages
                .last()
                .and_then(|msg| msg.content.first())
                .and_then(|block| match block {
                    ContentBlock::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .unwrap_or("");
            for fact in &corpus_for_mock.facts {
                if prompt.contains(&fact.label) {
                    return MockReply::simple(fact.year.to_string(), 4);
                }
            }
            for verb in &corpus_for_mock.verbatim {
                if prompt.contains(&verb.prefix) {
                    return MockReply::simple(verb.answer.clone(), 4);
                }
            }
            MockReply::simple("unknown", 4)
        },
    ));

    let runner = SizeBenchRunner::with_clock(provider, clock);
    let mut cfg = SizeBenchConfig::new("mock-model");
    cfg.probes_per_family = 6;
    cfg.budget.max_concurrency = 3;
    cfg.budget.max_requests = 12;

    let report = runner.run(&cfg).await.expect("size-bench completes");
    assert_eq!(report.summary.fact_answered, 6);
    assert_eq!(report.summary.fact_correct, 6);
    assert_eq!(report.summary.verbatim_answered, 6);
    assert_eq!(report.summary.verbatim_correct, 6);
    assert!((report.metrics.score - 1.0).abs() < f64::EPSILON);
    assert!(report.summary.estimate.total_b.is_some());
}

#[tokio::test]
async fn bench_runner_enforces_per_request_timeout_deadline() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let provider = Arc::new(MockProvider::new("mock-slow", Arc::clone(&clock), |_| {
        let mut reply = MockReply::simple("late", 10);
        reply.delay_real_ms = 120;
        reply
    }));
    let runner = ThroughputBenchRunner::with_clock(provider, clock);
    let mut cfg = ThroughputBenchConfig::new("mock-model", ThroughputProfile::Chat);
    cfg.runs = 1;
    cfg.prefill_bytes = 1_024;
    cfg.budget = BenchBudget {
        max_concurrency: 1,
        max_requests: 1,
        max_output_tokens: 64,
        request_timeout_ms: 20,
        max_prefill_bytes: 1_024,
    };

    let report = runner
        .run(&cfg)
        .await
        .expect("timeout recorded in run report");
    assert_eq!(report.metrics.succeeded_requests, 0);
    assert_eq!(report.metrics.failed_requests, 1);
    assert!(
        report.runs[0]
            .error
            .as_deref()
            .is_some_and(|err| err.contains("timed out"))
    );
}

struct ChannelDropObserverProvider {
    id: String,
    clock: Arc<FixedClock>,
    observed_closed: Arc<std::sync::atomic::AtomicBool>,
}

#[async_trait]
impl Provider for ChannelDropObserverProvider {
    fn provider_id(&self) -> &str {
        &self.id
    }

    async fn projection_constraints(
        &self,
        _plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(ProjectionConstraints::default())
    }

    async fn stream_turn(
        &self,
        _plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        let observer = Arc::clone(&self.observed_closed);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(60)).await;
            if event_tx.is_closed() {
                observer.store(true, Ordering::Release);
            }
        });
        tokio::time::sleep(Duration::from_millis(200)).await;
        self.clock.advance_ms(200);
        Ok(ProviderTurnResult {
            response_id: None,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason: ProviderFinishReason::Stop,
            usage: TokenUsage::default(),
            replay_attachments: Vec::new(),
            continuation: None,
        })
    }
}

#[tokio::test]
async fn bench_budget_bounds_custom_prompt_stream_output_and_aborts_drain_on_timeout() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn oms_sdk::Clock> = Arc::<FixedClock>::clone(&clock);

    // 1. Oversized custom_prompt fails config validation fail-closed.
    let provider_ok = Arc::new(MockProvider::new("mock-ok", Arc::clone(&clock), |_| {
        MockReply::simple("ok", 4)
    }));
    let runner_ok = ThroughputBenchRunner::with_clock(provider_ok, Arc::clone(&clock_dyn));
    let mut bad_custom = ThroughputBenchConfig::new("mock-model", ThroughputProfile::Chat);
    bad_custom.runs = 1;
    bad_custom.prefill_bytes = 512;
    bad_custom.budget.max_prefill_bytes = 512;
    bad_custom.custom_prompt = Some("p".repeat(600));
    assert!(matches!(
        runner_ok.run(&bad_custom).await,
        Err(DevToolsError::BudgetExceeded {
            resource: "custom_prompt_bytes",
            ..
        })
    ));

    // 2. Oversized streamed TextDelta fails closed against budget.max_output_bytes().
    let huge_stream_provider = Arc::new(MockProvider::new(
        "mock-huge-stream",
        Arc::clone(&clock),
        |_| MockReply::simple("x".repeat(256), 4),
    ));
    let runner_stream =
        ThroughputBenchRunner::with_clock(huge_stream_provider, Arc::clone(&clock_dyn));
    let mut tight_out = ThroughputBenchConfig::new("mock-model", ThroughputProfile::Chat);
    tight_out.runs = 1;
    tight_out.prefill_bytes = 512;
    tight_out.budget.max_output_tokens = 8; // 8 * 8 = 64 bytes max output
    let stream_report = runner_stream
        .run(&tight_out)
        .await
        .expect("report returned");
    assert_eq!(stream_report.metrics.failed_requests, 1);
    assert!(
        stream_report.runs[0]
            .error
            .as_deref()
            .is_some_and(|err| err.contains("bench_output_bytes"))
    );

    // 3. Reported output_tokens exceeding budget.max_output_tokens fails closed.
    let over_tokens_provider = Arc::new(MockProvider::new(
        "mock-over-tokens",
        Arc::clone(&clock),
        |_| MockReply::simple("short", 100),
    ));
    let runner_tokens =
        ThroughputBenchRunner::with_clock(over_tokens_provider, Arc::clone(&clock_dyn));
    let token_report = runner_tokens
        .run(&tight_out)
        .await
        .expect("report returned");
    assert_eq!(token_report.metrics.failed_requests, 1);
    assert!(
        token_report.runs[0]
            .error
            .as_deref()
            .is_some_and(|err| err.contains("bench_output_tokens"))
    );

    // 4. Timeout immediately aborts drain_task so event_tx closes promptly.
    let closed_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let observer_provider = Arc::new(ChannelDropObserverProvider {
        id: "mock-channel-observer".to_owned(),
        clock: Arc::clone(&clock),
        observed_closed: Arc::clone(&closed_flag),
    });
    let runner_timeout = ThroughputBenchRunner::with_clock(observer_provider, clock_dyn);
    let mut timeout_cfg = ThroughputBenchConfig::new("mock-model", ThroughputProfile::Chat);
    timeout_cfg.runs = 1;
    timeout_cfg.prefill_bytes = 512;
    timeout_cfg.budget.request_timeout_ms = 20;
    let timeout_report = runner_timeout
        .run(&timeout_cfg)
        .await
        .expect("timeout report");
    assert_eq!(timeout_report.metrics.failed_requests, 1);
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        closed_flag.load(Ordering::Acquire),
        "drain_task should be aborted on timeout, closing event_tx"
    );
}
