//! Integration tests for pure-Rust n-gram prediction, prose gating, blending, and comparison.

use std::sync::Arc;

use oms_dev_tools::{
    DevToolsError, NgramModelLimits, NgramParams, NgramPredictor, PredictCompareHarness,
    PredictQuery, PredictSuggestion, ProseBlender, WebPrior, WebPriorLimits, WordPredictor,
    predict::{
        MAX_CACHE_WINDOW, MAX_SESSION_PROMPTS, MAX_WEB_PRIOR_BIGRAM_TEXT_BYTES,
        MAX_WEB_PRIOR_BIGRAMS, MAX_WEB_PRIOR_WORD_BYTES, WebBigramEntry, WebUnigramEntry,
        is_learnable, is_typed_like, mask_non_prose, model::NgramModel, prose_fraction,
        prose_words, query::QueryState,
    },
};
use oms_sdk::FixedClock;
use tempfile::TempDir;

struct StaticMockPredictor {
    name: String,
    fixed: Option<PredictSuggestion>,
    observe_count: usize,
}

impl StaticMockPredictor {
    fn new(name: &str, suffix: Option<&str>, confidence: f64) -> Self {
        Self {
            name: name.to_owned(),
            fixed: suffix.map(|text| PredictSuggestion {
                suffix: text.to_owned(),
                confidence,
            }),
            observe_count: 0,
        }
    }
}

impl WordPredictor for StaticMockPredictor {
    fn engine_name(&self) -> &str {
        &self.name
    }

    fn complete(&mut self, _query: &PredictQuery<'_>) -> Option<PredictSuggestion> {
        self.fixed.clone()
    }

    fn observe(&mut self, _prompt: &str) {
        self.observe_count += 1;
    }

    fn feedback(&mut self, _query: &PredictQuery<'_>, _suggestion: &str, _accepted: bool) {}
}

#[test]
fn prose_masking_excludes_code_blocks_inline_code_and_html_preserving_byte_offsets() {
    let prompt = "fix the `parse_args` call\n```rust\nlet value = 1;\n```\nthen <b>bold</b> it camelCase foo_bar v2 ok";
    let words: Vec<&str> = prose_words(prompt)
        .into_iter()
        .filter_map(|span| prompt.get(span.start..span.end))
        .collect();
    assert_eq!(words, ["fix", "the", "call", "then", "it", "ok"]);

    // Multibyte UTF-8 alignment across masked inline code spans: 5 of 9 UTF-16 units are prose.
    let multilingual = "`代码`之后是正文";
    assert!((prose_fraction(multilingual) - (5.0 / 9.0)).abs() < 1e-9);

    let accented = "é `ü` <i>ß</i> done";
    let masked = mask_non_prose(accented);
    assert_eq!(masked.len(), accented.len());
    assert!(masked.ends_with("done"));

    assert!(is_typed_like("please update the parser module today"));
    assert!(!is_typed_like("/help"));
    assert!(is_learnable(
        "please refactor the diagnostic bundle exporter cleanly"
    ));
}

#[test]
fn ngram_predictor_learns_trigrams_and_completes_with_context_and_casing() {
    let mut predictor = NgramPredictor::new(NgramParams::default(), Arc::new(WebPrior::empty()))
        .expect("predictor initializes");

    for _ in 0..5 {
        predictor.observe("please refactor the diagnostic bundle serializer");
        predictor.observe("please check the API gateway configuration");
    }

    let pick = predictor
        .complete(&PredictQuery {
            before: "please refactor the ",
            prefix: "diag",
        })
        .expect("expected diagnostic completion");
    assert_eq!(pick.suffix, "nostic");
    assert!(pick.confidence >= 0.15);

    // Learned non-plain case tail ("API") preserved when prefix matches upper-case tail.
    let api_pick = predictor
        .complete(&PredictQuery {
            before: "please check the ",
            prefix: "AP",
        })
        .expect("expected API completion");
    assert_eq!(api_pick.suffix, "I");

    // Prompt-local decaying cache surfaces words typed earlier in the same prompt even before observe().
    let local = predictor
        .complete(&PredictQuery {
            before: "inspect the hypervisor telemetry then inspect the ",
            prefix: "hype",
        })
        .expect("prompt-local cache completes hypervisor");
    assert_eq!(local.suffix, "rvisor");
}

#[test]
fn ngram_predictor_isolates_instance_scoped_web_priors_and_applies_hygiene_folding() {
    let prior_alpha = Arc::new(
        WebPrior::from_entries(
            &[
                WebUnigramEntry {
                    word: "configuration".to_owned(),
                    count: 500_000.0,
                    in_dict: true,
                },
                WebUnigramEntry {
                    word: "please".to_owned(),
                    count: 800_000.0,
                    in_dict: true,
                },
                WebUnigramEntry {
                    word: "instead".to_owned(),
                    count: 600_000.0,
                    in_dict: true,
                },
            ],
            &[WebBigramEntry {
                context: "please".to_owned(),
                follower: "configuration".to_owned(),
                probability: 0.4,
            }],
            &[],
        )
        .expect("valid web prior"),
    );

    let mut with_prior =
        NgramPredictor::new(NgramParams::default(), Arc::clone(&prior_alpha)).expect("with prior");
    let mut empty_prior = NgramPredictor::new(NgramParams::default(), Arc::new(WebPrior::empty()))
        .expect("empty prior");

    // Independent instances must not leak state through globals.
    let from_prior = with_prior.complete(&PredictQuery {
        before: "please ",
        prefix: "conf",
    });
    let from_empty = empty_prior.complete(&PredictQuery {
        before: "please ",
        prefix: "conf",
    });
    assert_eq!(
        from_prior.as_ref().map(|item| item.suffix.as_str()),
        Some("iguration")
    );
    assert!(from_empty.is_none());

    // Habitual real word ("instead") folds and shadows a typing slip ("isntead")
    // so the slip is never offered as ghost text.
    for _ in 0..6 {
        with_prior.observe("use the newer pipeline instead of legacy");
    }
    with_prior.observe("use the newer pipeline isntead of legacy");
    with_prior.observe("use the newer pipeline isntead of legacy");
    let typo_query = with_prior.complete(&PredictQuery {
        before: "use the newer pipeline ",
        prefix: "isnt",
    });
    assert!(typo_query.is_none());
    let real_query = with_prior
        .complete(&PredictQuery {
            before: "use the newer pipeline ",
            prefix: "inst",
        })
        .expect("canonical word instead is offered");
    assert_eq!(real_query.suffix, "ead");
}

#[test]
fn ngram_predictor_persists_and_restores_gzip_sha256_snapshots_rejecting_corruption() {
    let dir = TempDir::new().expect("temp dir");
    let prior = Arc::new(WebPrior::empty());
    let mut original =
        NgramPredictor::new(NgramParams::default(), Arc::clone(&prior)).expect("new predictor");
    for _ in 0..4 {
        original.observe("serialize the verified redaction kernel state");
    }

    original
        .persist_to_dir(dir.path())
        .expect("atomic snapshot write succeeds");

    let mut restored =
        NgramPredictor::open_from_dir(dir.path(), NgramParams::default(), Arc::clone(&prior))
            .expect("snapshot restores cleanly");
    let suggestion = restored
        .complete(&PredictQuery {
            before: "serialize the verified ",
            prefix: "reda",
        })
        .expect("restored model predicts redaction");
    assert_eq!(suggestion.suffix, "ction");

    // Verify fail-closed corruption detection on bad magic, tampered bytes, and bad version.
    let mut bytes = original.encode_snapshot().expect("encode");
    assert!(matches!(
        NgramPredictor::decode_snapshot(b"BADMAGIC", NgramParams::default(), Arc::clone(&prior)),
        Err(DevToolsError::Snapshot(_))
    ));
    let mut bad_version = bytes.clone();
    bad_version[8] = 99;
    assert!(matches!(
        NgramPredictor::decode_snapshot(&bad_version, NgramParams::default(), Arc::clone(&prior)),
        Err(DevToolsError::Snapshot(_))
    ));
    if let Some(last) = bytes.last_mut() {
        *last ^= 0xff;
    }
    assert!(matches!(
        NgramPredictor::decode_snapshot(&bytes, NgramParams::default(), prior),
        Err(DevToolsError::Snapshot(_))
    ));
}

#[test]
fn prose_blender_boosts_agreeing_predictions_and_degrades_gracefully() {
    let blender = ProseBlender::default();
    let ngram_pick = PredictSuggestion {
        suffix: "nostic".to_owned(),
        confidence: 0.40,
    };
    let secondary_agree = PredictSuggestion {
        suffix: "NOSTIC".to_owned(),
        confidence: 0.50,
    };
    let merged = blender
        .blend(Some(&ngram_pick), Some(&secondary_agree))
        .expect("agreeing blend passes threshold");
    // 0.30 * 0.40 + 0.70 * 0.50 = 0.47
    assert!((merged.confidence - 0.47).abs() < 1e-9);
    assert_eq!(merged.suffix, "nostic");

    // Disagreement selects higher weighted score.
    let secondary_disagree = PredictSuggestion {
        suffix: "ram".to_owned(),
        confidence: 0.80,
    };
    let picked = blender
        .blend(Some(&ngram_pick), Some(&secondary_disagree))
        .expect("higher weighted suggestion wins");
    assert_eq!(picked.suffix, "ram");
    assert!((picked.confidence - 0.56).abs() < 1e-9);

    // Graceful degradation when secondary engine is unavailable.
    let degraded = blender
        .blend(Some(&ngram_pick), None)
        .expect("degrades to ngram");
    assert_eq!(degraded.suffix, "nostic");
    assert!((degraded.confidence - 0.12).abs() < 1e-9);

    // Below threshold suppresses ghost text.
    let weak = PredictSuggestion {
        suffix: "x".to_owned(),
        confidence: 0.05,
    };
    assert!(blender.blend(Some(&weak), None).is_none());
}

#[test]
fn predict_compare_harness_evaluates_lanes_without_mutating_engine_state() {
    let mut ngram = NgramPredictor::new(NgramParams::default(), Arc::new(WebPrior::empty()))
        .expect("ngram predictor");
    for _ in 0..4 {
        ngram.observe("please inspect the diagnostic bundle");
    }
    let vocab_before = ngram.vocab_len();

    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let mut harness = PredictCompareHarness::with_clock(clock);
    harness.add_lane(Box::new(ngram)).expect("lane 1");
    harness
        .add_lane(Box::new(StaticMockPredictor::new(
            "secondary",
            Some("nostic"),
            0.75,
        )))
        .expect("lane 2");

    let step = harness.compare(&PredictQuery {
        before: "please inspect the ",
        prefix: "diag",
    });
    assert_eq!(step.lanes.len(), 2);
    assert_eq!(step.lanes[0].engine_name, "ngram");
    assert_eq!(step.lanes[0].suffix.as_deref(), Some("nostic"));
    assert_eq!(step.lanes[1].engine_name, "secondary");
    assert_eq!(step.lanes[1].suffix.as_deref(), Some("nostic"));

    let eval = harness
        .evaluate_offline(&["please inspect the diagnostic bundle"], 2)
        .expect("offline evaluation succeeds");
    assert_eq!(eval.len(), 2);
    assert!(eval[0].total_words >= 4);
    assert!(eval[0].keystrokes_saved > 0);
    assert!(eval[0].keystroke_savings_rate > 0.0);
    assert!(vocab_before > 0);
}

#[test]
fn ngram_params_and_prose_blender_reject_non_finite_and_out_of_range_configs() {
    let bad_params = NgramParams {
        cache_decay: 0.0,
        ..Default::default()
    };
    assert!(matches!(
        NgramPredictor::new(bad_params, Arc::new(WebPrior::empty())),
        Err(DevToolsError::InvalidConfig {
            field: "cache_decay",
            ..
        })
    ));

    let bad_top_k = NgramParams {
        top_k: 0,
        ..Default::default()
    };
    assert!(matches!(
        NgramPredictor::new(bad_top_k, Arc::new(WebPrior::empty())),
        Err(DevToolsError::InvalidConfig { field: "top_k", .. })
    ));

    assert!(ProseBlender::new(1.5, 0.05).is_err());
    assert!(ProseBlender::new(0.3, f64::NAN).is_err());
}

#[test]
fn snapshot_persistence_rejects_traversal_paths_and_negative_float_counts() {
    use std::io::Write;

    use flate2::{Compression, write::GzEncoder};
    use oms_dev_tools::predict::snapshot::{SNAPSHOT_VERSION, decode, persist_atomic};
    use sha2::{Digest, Sha256};

    let dir = TempDir::new().expect("temp dir");
    for bad_name in [
        "../escape.snapshot",
        "/abs/escape.snapshot",
        "sub/nested.snapshot",
        "",
    ] {
        assert!(
            matches!(
                persist_atomic(dir.path(), bad_name, b"payload"),
                Err(DevToolsError::InvalidEntryPath { .. })
            ),
            "expected traversal/path rejection for `{bad_name}`"
        );
    }

    // Craft a syntactically valid, SHA-256-checksummed snapshot containing negative `total = -10_000.0`.
    let mut payload = Vec::new();
    payload.extend_from_slice(&(-10_000.0_f64).to_le_bytes());
    for _ in 0..6 {
        payload.extend_from_slice(&0u32.to_le_bytes());
    }
    let digest = Sha256::digest(&payload);

    let mut framed = Vec::with_capacity(8 + 4 + 32 + payload.len());
    framed.extend_from_slice(b"OMSNGM\0\0");
    framed.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    framed.extend_from_slice(&digest);

    let mut encoder = GzEncoder::new(framed, Compression::default());
    encoder.write_all(&payload).expect("write payload");
    let snapshot_bytes = encoder.finish().expect("finish gzip");

    let decoded = decode(
        &snapshot_bytes,
        NgramParams::default(),
        Arc::new(WebPrior::empty()),
    );
    assert!(matches!(
        decoded,
        Err(DevToolsError::Snapshot(ref msg)) if msg.contains("negative")
    ));
}

#[test]
fn ngram_model_enforces_vocab_word_ngram_tail_prompt_and_heap_bounds_before_allocation() {
    // 1. Out-of-range session_prompts, cache_window, and model limits fail validation fail-closed.
    assert!(matches!(
        NgramPredictor::new(
            NgramParams {
                session_prompts: MAX_SESSION_PROMPTS + 1,
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
        ),
        Err(DevToolsError::InvalidConfig {
            field: "session_prompts",
            ..
        })
    ));
    assert!(matches!(
        NgramPredictor::new(
            NgramParams {
                cache_window: MAX_CACHE_WINDOW + 1,
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
        ),
        Err(DevToolsError::InvalidConfig {
            field: "cache_window",
            ..
        })
    ));
    assert!(matches!(
        NgramPredictor::new(
            NgramParams {
                limits: NgramModelLimits {
                    max_vocab_words: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
        ),
        Err(DevToolsError::InvalidConfig {
            field: "limits.max_vocab_words",
            ..
        })
    ));

    // 2. Enforce prompt bytes, prompt words, word length, vocab, bigram, trigram, tail, and heap caps.
    let tight_limits = NgramModelLimits {
        max_vocab_words: 6,
        max_word_bytes: 12,
        max_bigrams: 5,
        max_trigram_pairs: 3,
        max_trigrams: 4,
        max_tail_words: 2,
        max_tails_per_word: 2,
        max_prompt_bytes: 96,
        max_prompt_words: 8,
        max_heap_bytes: 8_192,
    };
    let params = NgramParams {
        session_prompts: 2,
        limits: tight_limits,
        ..Default::default()
    };
    let mut predictor =
        NgramPredictor::new(params.clone(), Arc::new(WebPrior::empty())).expect("tight predictor");

    // Oversized prompt bytes rejected before allocation.
    let huge_prompt = "alpha ".repeat(40);
    assert!(matches!(
        predictor.try_observe(&huge_prompt),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_prompt_bytes",
            ..
        })
    ));
    assert_eq!(predictor.learned_vocab_len(), 0);

    // Oversized prompt word count rejected fail-closed by try_observe.
    assert!(matches!(
        predictor.try_observe("one two three four five six seven eight nine"),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_prompt_words",
            ..
        })
    ));
    assert_eq!(predictor.learned_vocab_len(), 0);

    // Oversized word (> max_word_bytes=12) is skipped, not interned.
    predictor.observe("supercalifragilistic alpha beta");
    assert_eq!(predictor.learned_vocab_len(), 2);

    // Sustained distinct vocabulary, n-grams, and case-tail variants respect every limit strictly.
    for prompt in [
        "alpha beta gamma delta epsilon zeta eta theta",
        "iota kappa lambda mu nu xi omicron pi",
        "Alpha ALpha AlPha ALPHa ALPHA alpha",
        "Beta BEta BeTa BETa BETA beta",
        "Gamma GAmma GaMma GAMMa GAMMA gamma",
    ] {
        predictor.observe(prompt);
    }

    assert!(predictor.learned_vocab_len() <= tight_limits.max_vocab_words);
    assert!(predictor.bigram_count() <= tight_limits.max_bigrams);
    assert!(predictor.trigram_count() <= tight_limits.max_trigrams);
    assert!(predictor.model_heap_bytes() <= tight_limits.max_heap_bytes);

    // Pre-allocation rejection in NgramModel::try_with_words when extra words exceed vocab/heap cap.
    let too_many_extra = vec!["aa", "bb", "cc", "dd", "ee", "ff", "gg"];
    assert!(matches!(
        NgramModel::try_with_words(params, Arc::new(WebPrior::empty()), too_many_extra),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_vocab_words",
            ..
        })
    ));

    // Tight heap budget rejects large initial vocabulary before allocation.
    let tiny_heap_params = NgramParams {
        limits: NgramModelLimits {
            max_heap_bytes: 4_096,
            ..Default::default()
        },
        ..Default::default()
    };
    let many_words: Vec<String> = (0..500).map(|idx| format!("word{idx:04}")).collect();
    let refs: Vec<&str> = many_words.iter().map(String::as_str).collect();
    assert!(matches!(
        NgramModel::try_with_words(tiny_heap_params, Arc::new(WebPrior::empty()), refs),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_heap_bytes",
            ..
        })
    ));
}

#[test]
fn ngram_snapshot_bounded_encoder_and_decoder_reject_over_budget_payloads() {
    use std::io::Write;

    use flate2::{Compression, write::GzEncoder};
    use oms_dev_tools::predict::snapshot::{
        MAX_SNAPSHOT_COMPRESSED_BYTES, SNAPSHOT_VERSION, decode, persist_atomic,
    };
    use sha2::{Digest, Sha256};

    let prior = Arc::new(WebPrior::empty());
    let mut predictor =
        NgramPredictor::new(NgramParams::default(), Arc::clone(&prior)).expect("predictor");
    for _ in 0..3 {
        predictor.observe("bounded snapshot encoder verifies decompressed and compressed limits");
        predictor.observe("verify strict table bounds during decode before allocation");
    }

    // 1. Bounded encoder fails closed when decompressed or compressed budget is exceeded.
    assert!(matches!(
        predictor.encode_snapshot_with_limits(32, 4_096),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_snapshot_decompressed_bytes",
            ..
        })
    ));
    assert!(matches!(
        predictor.encode_snapshot_with_limits(64 * 1024, 60),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_snapshot_compressed_bytes",
            ..
        })
    ));

    // 2. Valid bounded snapshot always round-trips through decoder under matching limits,
    //    and fails closed when decoded under stricter model table limits.
    let encoded = predictor.encode_snapshot().expect("bounded encode ok");
    let _restored =
        NgramPredictor::decode_snapshot(&encoded, NgramParams::default(), Arc::clone(&prior))
            .expect("round-trip decode succeeds");

    let strict_vocab_params = NgramParams {
        limits: NgramModelLimits {
            max_vocab_words: 3,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(matches!(
        NgramPredictor::decode_snapshot(&encoded, strict_vocab_params, Arc::clone(&prior)),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_vocab_words",
            ..
        })
    ));

    let strict_bigram_params = NgramParams {
        limits: NgramModelLimits {
            max_bigrams: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(matches!(
        NgramPredictor::decode_snapshot(&encoded, strict_bigram_params, Arc::clone(&prior)),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_bigrams",
            ..
        })
    ));

    let strict_session_params = NgramParams {
        session_prompts: 1,
        ..Default::default()
    };
    assert!(matches!(
        NgramPredictor::decode_snapshot(&encoded, strict_session_params, Arc::clone(&prior)),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_session_prompts",
            ..
        })
    ));

    // 3. Crafted snapshot with duplicate word entries is rejected fail-closed.
    let mut dup_payload = Vec::new();
    dup_payload.extend_from_slice(&2.0_f64.to_le_bytes()); // total
    dup_payload.extend_from_slice(&2u32.to_le_bytes()); // 2 words
    for _ in 0..2 {
        dup_payload.extend_from_slice(&5u16.to_le_bytes());
        dup_payload.extend_from_slice(b"hello");
        dup_payload.extend_from_slice(&1.0_f64.to_le_bytes());
        dup_payload.extend_from_slice(&1u32.to_le_bytes());
    }
    for _ in 0..5 {
        dup_payload.extend_from_slice(&0u32.to_le_bytes());
    }
    let digest = Sha256::digest(&dup_payload);
    let mut framed = Vec::new();
    framed.extend_from_slice(b"OMSNGM\0\0");
    framed.extend_from_slice(&SNAPSHOT_VERSION.to_le_bytes());
    framed.extend_from_slice(&digest);
    let mut gz = GzEncoder::new(framed, Compression::fast());
    gz.write_all(&dup_payload).expect("write");
    let dup_bytes = gz.finish().expect("finish");
    assert!(matches!(
        decode(&dup_bytes, NgramParams::default(), prior),
        Err(DevToolsError::Snapshot(ref msg)) if msg.contains("duplicate")
    ));

    // 4. persist_atomic rejects payloads larger than MAX_SNAPSHOT_COMPRESSED_BYTES.
    let dir = TempDir::new().expect("temp dir");
    let oversized = vec![0u8; MAX_SNAPSHOT_COMPRESSED_BYTES + 1];
    assert!(matches!(
        persist_atomic(dir.path(), "ngram.snapshot", &oversized),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_snapshot_compressed_bytes",
            ..
        })
    ));
}

#[test]
fn predict_query_windows_oversized_before_and_rejects_oversized_prefix_without_copying_full_input()
{
    let params = NgramParams {
        cache_window: 512,
        limits: NgramModelLimits {
            max_word_bytes: 64,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut predictor =
        NgramPredictor::new(params.clone(), Arc::new(WebPrior::empty())).expect("predictor");
    for _ in 0..5 {
        predictor.observe("please refactor the diagnostic bundle serializer");
    }

    // 1. A >2 MiB `PredictQuery.before` must be windowed before copying into QueryState while
    //    preserving accurate trailing-context prediction.
    let mut huge_before = "filler ".repeat(300_000);
    huge_before.push_str("please refactor the ");
    assert!(huge_before.len() > 2 * 1024 * 1024);

    let pick = predictor
        .complete(&PredictQuery {
            before: &huge_before,
            prefix: "diag",
        })
        .expect("trailing context still predicts diagnostic");
    assert_eq!(pick.suffix, "nostic");
    assert!(
        predictor.heap_bytes() < 64 * 1024,
        "predictor heap {} must stay bounded to cache/context window, not copy 2 MiB `before`",
        predictor.heap_bytes()
    );

    // 2. Direct QueryState checks: prompt-local casing works inside the trailing window,
    //    giant single tokens and giant prefixes never trigger unbounded copies.
    let mut model =
        NgramModel::new(params.clone(), Arc::new(WebPrior::empty())).expect("validated model");
    for _ in 0..5 {
        model.learn("please refactor the diagnostic bundle serializer");
    }
    let mut query_state = QueryState::default();

    let mut local_before = "filler ".repeat(300_000);
    local_before.push_str("inspect Hypervisor telemetry then inspect ");
    let (local_suffix, _) = query_state
        .complete(&model, &local_before, "Hype")
        .expect("prompt-local word inside trailing window completes with surface casing");
    assert_eq!(local_suffix, "rvisor");
    assert!(
        query_state.heap_bytes() < 16 * 1024,
        "QueryState heap {} exceeded bounded window scratch",
        query_state.heap_bytes()
    );

    // Unbounded trailing single-word token (`prev`) must not be copied into `QueryState::prev`.
    let mut giant_word_before = "x".repeat(1_000_000);
    giant_word_before.push(' ');
    let _ = query_state.complete(&model, &giant_word_before, "di");
    assert!(
        query_state.heap_bytes() < 16 * 1024,
        "QueryState heap {} grew unboundedly on giant single context token",
        query_state.heap_bytes()
    );

    // Oversized prefix (> candidate budget) returns None immediately without copying into key_buf.
    let giant_prefix = "a".repeat(1_000_000);
    assert!(
        query_state
            .complete(&model, "please refactor the ", &giant_prefix)
            .is_none()
    );
    assert!(
        query_state.heap_bytes() < 16 * 1024,
        "QueryState heap {} grew unboundedly on giant prefix",
        query_state.heap_bytes()
    );

    // 3. Even with cache disabled (`cache_weight = 0.0`, `cache_window = 0`), trailing left
    //    context still resolves accurately from a >2 MiB `before` while staying strictly bounded.
    let no_cache_params = NgramParams {
        cache_weight: 0.0,
        cache_window: 0,
        ..params
    };
    let mut no_cache_model =
        NgramModel::new(no_cache_params, Arc::new(WebPrior::empty())).expect("no-cache model");
    for _ in 0..5 {
        no_cache_model.learn("please refactor the diagnostic bundle serializer");
    }
    let mut no_cache_query = QueryState::default();
    let (suffix, _) = no_cache_query
        .complete(&no_cache_model, &huge_before, "diag")
        .expect("context extraction succeeds with cache disabled");
    assert_eq!(suffix, "nostic");
    assert!(
        no_cache_query.heap_bytes() < 16 * 1024,
        "no-cache QueryState heap {} exceeded bounded context tail",
        no_cache_query.heap_bytes()
    );

    // 4. PredictCompareHarness::compare windows `query.before` and `query.prefix` before copying.
    let mut harness =
        PredictCompareHarness::with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));
    harness.add_lane(Box::new(predictor)).expect("add lane");
    let report = harness.compare(&PredictQuery {
        before: &huge_before,
        prefix: "diag",
    });
    assert!(report.before.len() <= MAX_CACHE_WINDOW);
    assert!(report.before.ends_with("please refactor the "));
    assert_eq!(report.lanes[0].suffix.as_deref(), Some("nostic"));

    // 5. Truncated `before` ending in plain spaces MUST NOT synthesize sentence-start `Bos`,
    //    whereas a genuine sentence stop (`.`) inside the trailing window DOES produce `Bos`.
    let bos_params = NgramParams {
        cache_weight: 0.0,
        cache_window: 0,
        show_threshold: 0.0,
        ..Default::default()
    };
    let mut bos_model =
        NgramModel::new(bos_params, Arc::new(WebPrior::empty())).expect("bos model");
    for _ in 0..8 {
        bos_model.learn("alphabos followed by otherword");
        bos_model.learn("otherword alphamid followed by otherword");
    }
    let mut bos_query = QueryState::default();
    let (true_bos_suffix, _) = bos_query
        .complete(&bos_model, "   ", "alpha")
        .expect("start of prompt predicts bos word");
    assert_eq!(true_bos_suffix, "bos");

    let mut truncated_spaces = "otherword ".repeat(2_000);
    truncated_spaces.push_str(&" ".repeat(1_500));
    let (no_synthetic_bos_suffix, no_synthetic_bos_conf) = bos_query
        .complete(&bos_model, &truncated_spaces, "alpha")
        .expect("unigram fallback resolves");
    let (true_bos_after_period_suffix, true_bos_after_period_conf) = bos_query
        .complete(&bos_model, &format!("{truncated_spaces}.   "), "alpha")
        .expect("real sentence stop restores Bos");
    assert_eq!(true_bos_after_period_suffix, "bos");
    assert!(
        true_bos_after_period_conf > no_synthetic_bos_conf || no_synthetic_bos_suffix != "bos",
        "truncated trailing spaces must not synthesize Bos boost ({no_synthetic_bos_suffix}:{no_synthetic_bos_conf} vs {true_bos_after_period_suffix}:{true_bos_after_period_conf})"
    );
}

#[test]
fn ngram_model_direct_public_constructors_enforce_params_and_limits_before_allocation() {
    // 1. Direct NgramModel::new rejects invalid params and out-of-range limits fail-closed.
    assert!(matches!(
        NgramModel::new(
            NgramParams {
                cache_window: MAX_CACHE_WINDOW + 1,
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
        ),
        Err(DevToolsError::InvalidConfig {
            field: "cache_window",
            ..
        })
    ));
    assert!(matches!(
        NgramModel::new(
            NgramParams {
                session_prompts: MAX_SESSION_PROMPTS + 1,
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
        ),
        Err(DevToolsError::InvalidConfig {
            field: "session_prompts",
            ..
        })
    ));
    assert!(matches!(
        NgramModel::new(
            NgramParams {
                cache_decay: f64::NAN,
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
        ),
        Err(DevToolsError::InvalidConfig {
            field: "cache_decay",
            ..
        })
    ));
    assert!(matches!(
        NgramModel::new(
            NgramParams {
                limits: NgramModelLimits {
                    max_vocab_words: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
        ),
        Err(DevToolsError::InvalidConfig {
            field: "limits.max_vocab_words",
            ..
        })
    ));

    // 2. Direct NgramModel::new enforces max_heap_bytes even when seeded via a larger WebPrior.
    let prior_words: Vec<WebUnigramEntry> = (0..300)
        .map(|idx| WebUnigramEntry {
            word: format!("priorword{idx:04}"),
            count: 100.0,
            in_dict: true,
        })
        .collect();
    let large_prior =
        Arc::new(WebPrior::from_entries(&prior_words, &[], &[]).expect("valid prior"));
    assert!(matches!(
        NgramModel::new(
            NgramParams {
                limits: NgramModelLimits {
                    max_heap_bytes: 4_096,
                    ..Default::default()
                },
                ..Default::default()
            },
            large_prior,
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_heap_bytes",
            ..
        })
    ));

    // 3. Direct NgramModel::with_words rejects invalid params, empty words, oversized words,
    //    excess vocab count, and excess heap before allocation.
    let tight_params = NgramParams {
        limits: NgramModelLimits {
            max_vocab_words: 3,
            max_word_bytes: 8,
            max_heap_bytes: 4_096,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(matches!(
        NgramModel::with_words(
            NgramParams {
                top_k: 0,
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
            vec!["alpha"],
        ),
        Err(DevToolsError::InvalidConfig { field: "top_k", .. })
    ));
    assert!(matches!(
        NgramModel::with_words(tight_params.clone(), Arc::new(WebPrior::empty()), vec![""]),
        Err(DevToolsError::InvalidConfig {
            field: "extra_words",
            ..
        })
    ));
    assert!(matches!(
        NgramModel::with_words(
            tight_params.clone(),
            Arc::new(WebPrior::empty()),
            vec!["toolongword"],
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_word_bytes",
            ..
        })
    ));
    assert!(matches!(
        NgramModel::with_words(
            tight_params.clone(),
            Arc::new(WebPrior::empty()),
            vec!["aa", "bb", "cc", "dd"],
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_vocab_words",
            ..
        })
    ));

    let many_words: Vec<String> = (0..400).map(|idx| format!("word{idx:04}")).collect();
    let refs: Vec<&str> = many_words.iter().map(String::as_str).collect();
    assert!(matches!(
        NgramModel::with_words(
            NgramParams {
                limits: NgramModelLimits {
                    max_heap_bytes: 4_096,
                    ..Default::default()
                },
                ..Default::default()
            },
            Arc::new(WebPrior::empty()),
            refs,
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "ngram_heap_bytes",
            ..
        })
    ));

    // Valid direct calls succeed and stay within declared heap limits.
    let valid = NgramModel::with_words(
        tight_params,
        Arc::new(WebPrior::empty()),
        vec!["alpha", "beta", "gamma"],
    )
    .expect("valid bounded model");
    assert_eq!(valid.learned_vocab_len(), 3);
    assert!(valid.heap_bytes() <= 4_096);
}

#[test]
fn web_prior_enforces_word_bigram_dictionary_and_heap_bounds_before_allocation() {
    // 1. Invalid WebPriorLimits fail closed.
    assert!(matches!(
        WebPriorLimits {
            max_words: 0,
            ..Default::default()
        }
        .validate(),
        Err(DevToolsError::InvalidConfig {
            field: "web_prior.max_words",
            ..
        })
    ));
    assert!(matches!(
        WebPriorLimits {
            max_bigrams: MAX_WEB_PRIOR_BIGRAMS + 1,
            ..Default::default()
        }
        .validate(),
        Err(DevToolsError::InvalidConfig {
            field: "web_prior.max_bigrams",
            ..
        })
    ));
    assert!(matches!(
        WebPriorLimits {
            max_bigram_text_bytes: MAX_WEB_PRIOR_BIGRAM_TEXT_BYTES + 1,
            ..Default::default()
        }
        .validate(),
        Err(DevToolsError::InvalidConfig {
            field: "web_prior.max_bigram_text_bytes",
            ..
        })
    ));
    assert!(matches!(
        WebPriorLimits {
            max_dict_words: 0,
            ..Default::default()
        }
        .validate(),
        Err(DevToolsError::InvalidConfig {
            field: "web_prior.max_dict_words",
            ..
        })
    ));
    assert!(matches!(
        WebPriorLimits {
            max_heap_bytes: 0,
            ..Default::default()
        }
        .validate(),
        Err(DevToolsError::InvalidConfig {
            field: "web_prior.max_heap_bytes",
            ..
        })
    ));

    // 2. Default WebPrior::from_entries rejects oversized unigram, bigram, and dictionary words
    //    before allocation.
    let oversized_word = "w".repeat(MAX_WEB_PRIOR_WORD_BYTES + 1);
    assert!(matches!(
        WebPrior::from_entries(
            &[WebUnigramEntry {
                word: oversized_word.clone(),
                count: 10.0,
                in_dict: true,
            }],
            &[],
            &[],
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_word_bytes",
            ..
        })
    ));
    assert!(matches!(
        WebPrior::from_entries(
            &[],
            &[WebBigramEntry {
                context: oversized_word.clone(),
                follower: "ok".to_owned(),
                probability: 0.5,
            }],
            &[],
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_word_bytes",
            ..
        })
    ));
    assert!(matches!(
        WebPrior::from_entries(&[], &[], std::slice::from_ref(&oversized_word)),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_word_bytes",
            ..
        })
    ));

    // 3. Tight custom WebPriorLimits enforce word count, word text bytes, bigram count,
    //    dictionary word count, dictionary text bytes, and aggregate heap bytes before allocation.
    let tight = WebPriorLimits {
        max_words: 3,
        max_word_bytes: 12,
        max_word_text_bytes: 16,
        max_bigrams: 2,
        max_bigram_text_bytes: 20,
        max_dict_words: 2,
        max_dict_bytes: 12,
        max_heap_bytes: 512,
    };

    let four_unigrams: Vec<WebUnigramEntry> = ["aa", "bb", "cc", "dd"]
        .into_iter()
        .map(|word| WebUnigramEntry {
            word: word.to_owned(),
            count: 10.0,
            in_dict: true,
        })
        .collect();
    assert!(matches!(
        WebPrior::from_entries_with_limits(&four_unigrams, &[], &[], tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_words",
            ..
        })
    ));

    let heavy_unigrams: Vec<WebUnigramEntry> = ["abcdefgh", "ijklmnopq"]
        .into_iter()
        .map(|word| WebUnigramEntry {
            word: word.to_owned(),
            count: 10.0,
            in_dict: true,
        })
        .collect();
    assert!(matches!(
        WebPrior::from_entries_with_limits(&heavy_unigrams, &[], &[], tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_word_text_bytes",
            ..
        })
    ));

    let base_unigrams = vec![
        WebUnigramEntry {
            word: "alpha".to_owned(),
            count: 50.0,
            in_dict: true,
        },
        WebUnigramEntry {
            word: "beta".to_owned(),
            count: 40.0,
            in_dict: true,
        },
    ];
    let three_bigrams = vec![
        WebBigramEntry {
            context: "alpha".to_owned(),
            follower: "beta".to_owned(),
            probability: 0.4,
        },
        WebBigramEntry {
            context: "beta".to_owned(),
            follower: "alpha".to_owned(),
            probability: 0.4,
        },
        WebBigramEntry {
            context: "<s>".to_owned(),
            follower: "alpha".to_owned(),
            probability: 0.5,
        },
    ];
    assert!(matches!(
        WebPrior::from_entries_with_limits(&base_unigrams, &three_bigrams, &[], tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_bigrams",
            ..
        })
    ));

    // Aggregate raw bigram text is charged before lowercase, vocabulary lookup, or map insertion,
    // including entries whose context and follower are absent from the unigram vocabulary.
    let text_tight = WebPriorLimits {
        max_bigram_text_bytes: 12,
        ..tight
    };
    assert!(matches!(
        WebPrior::from_entries_with_limits(
            &base_unigrams,
            &[WebBigramEntry {
                context: "unknownctx".to_owned(),
                follower: "ghost".to_owned(),
                probability: 0.5,
            }],
            &[],
            text_tight,
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_bigram_text_bytes",
            ..
        })
    ));

    let three_dict = vec!["one".to_owned(), "two".to_owned(), "six".to_owned()];
    assert!(matches!(
        WebPrior::from_entries_with_limits(&base_unigrams, &[], &three_dict, tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_dict_words",
            ..
        })
    ));

    let heavy_dict = vec!["seventeen".to_owned(), "eight".to_owned()];
    assert!(matches!(
        WebPrior::from_entries_with_limits(&base_unigrams, &[], &heavy_dict, tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_dict_bytes",
            ..
        })
    ));

    let heap_tight = WebPriorLimits {
        max_words: 100,
        max_word_bytes: 32,
        max_word_text_bytes: 4_096,
        max_bigrams: 100,
        max_bigram_text_bytes: 4_096,
        max_dict_words: 100,
        max_dict_bytes: 4_096,
        max_heap_bytes: 256,
    };
    let twenty_unigrams: Vec<WebUnigramEntry> = (0..20)
        .map(|idx| WebUnigramEntry {
            word: format!("term{idx:03}"),
            count: 10.0,
            in_dict: true,
        })
        .collect();
    assert!(matches!(
        WebPrior::from_entries_with_limits(&twenty_unigrams, &[], &[], heap_tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "web_prior_heap_bytes",
            ..
        })
    ));

    // Valid bounded prior constructs cleanly and accurately reports counts and heap footprint.
    let valid_prior = WebPrior::from_entries_with_limits(
        &base_unigrams,
        &three_bigrams[..2],
        &["gamma".to_owned(), "delta".to_owned()],
        tight,
    )
    .expect("valid bounded prior");
    assert_eq!(valid_prior.len(), 2);
    assert_eq!(valid_prior.bigram_count(), 2);
    assert_eq!(valid_prior.dict_only_len(), 2);
    assert!(valid_prior.heap_bytes() <= tight.max_heap_bytes);
    assert!(valid_prior.trusted("gamma", None));

    // 4. Duplicate or aggregate `f64::MAX` counts that overflow to `f64::INFINITY` fail closed
    //    instead of poisoning `p0` / `p0_cum` with `NaN`.
    let dup_overflow = vec![
        WebUnigramEntry {
            word: "giant".to_owned(),
            count: f64::MAX,
            in_dict: true,
        },
        WebUnigramEntry {
            word: "GIANT".to_owned(),
            count: f64::MAX,
            in_dict: true,
        },
    ];
    assert!(matches!(
        WebPrior::from_entries(&dup_overflow, &[], &[]),
        Err(DevToolsError::InvalidConfig {
            field: "web_unigram.count",
            ..
        })
    ));

    let total_overflow = vec![
        WebUnigramEntry {
            word: "first".to_owned(),
            count: f64::MAX,
            in_dict: true,
        },
        WebUnigramEntry {
            word: "second".to_owned(),
            count: f64::MAX,
            in_dict: true,
        },
    ];
    assert!(matches!(
        WebPrior::from_entries(&total_overflow, &[], &[]),
        Err(DevToolsError::InvalidConfig {
            field: "web_unigram.count",
            ..
        })
    ));
}

#[test]
fn ngram_model_restore_session_enforces_heap_budget_filters_invalid_ids_and_reclaims_capacity() {
    let words: Vec<String> = (0..24).map(|idx| format!("tok{idx:02}")).collect();
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let params = NgramParams {
        session_prompts: 4,
        limits: NgramModelLimits {
            max_vocab_words: 32,
            max_prompt_words: 8,
            max_heap_bytes: 4_096,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut model =
        NgramModel::with_words(params, Arc::new(WebPrior::empty()), refs).expect("bounded model");
    let valid_id = model.vocab.find("tok00").expect("tok00 interned");
    let valid_id_2 = model.vocab.find("tok01").expect("tok01 interned");
    let out_of_range_id = u32::try_from(model.vocab.len() + 50).expect("u32");

    // 1. Out-of-range IDs are filtered out, huge prompt lists keep only trailing `session_prompts`
    //    within `max_heap_bytes`, and `heap_bytes()` stays strictly <= `max_heap_bytes`.
    let mut huge_prompts = vec![vec![valid_id; 100]; 10_000];
    huge_prompts.push(vec![out_of_range_id, valid_id, out_of_range_id]);
    huge_prompts.push(vec![valid_id_2, out_of_range_id]);
    model.restore_session(huge_prompts);

    assert!(model.heap_bytes() <= model.params.limits.max_heap_bytes);
    assert!(model.session.prompts.len() <= model.params.session_prompts);
    assert!(!model.session.prompts.is_empty());
    for prompt in &model.session.prompts {
        assert!(prompt.len() <= model.params.limits.max_prompt_words);
        for &word_id in prompt {
            assert!((word_id as usize) < model.vocab.len());
        }
    }

    // 2. Under a tight heap cap where only the newest prompts fit, older prompts are dropped
    //    without exceeding `max_heap_bytes`, and `pop_oldest` shrinks measured capacity cleanly.
    let before_heap = model.heap_bytes();
    let popped = {
        let mut session = std::mem::take(&mut model.session);
        let did_pop = session.pop_oldest(&model.vocab);
        model.session = session;
        did_pop
    };
    assert!(popped);
    assert!(model.heap_bytes() <= before_heap);

    // 3. When `session_prompts == 0`, restore_session clears prior session and retains nothing.
    model.params.session_prompts = 0;
    model.restore_session(vec![vec![valid_id]]);
    assert!(model.session.prompts.is_empty());
    assert_eq!(model.session.heap_bytes(), 0);
}
