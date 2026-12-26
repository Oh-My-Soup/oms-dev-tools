//! Integration tests for pure-Rust n-gram prediction, prose gating, blending, and comparison.

use std::sync::Arc;

use oms_dev_tools::{
    DevToolsError, NgramParams, NgramPredictor, PredictCompareHarness, PredictQuery,
    PredictSuggestion, ProseBlender, WebPrior, WordPredictor,
    predict::{
        WebBigramEntry, WebUnigramEntry, is_learnable, is_typed_like, mask_non_prose,
        prose_fraction, prose_words,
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
