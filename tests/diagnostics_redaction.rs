//! Integration tests for redaction-kernel enforcement, SSE ring buffers, debug bundles,
//! SIGUSR2 protocol handling, repaint profiling, system prompt dumps, licenses, and smoke checks.

use std::{collections::BTreeMap, io::Read, path::PathBuf, sync::Arc, time::Duration};

use async_trait::async_trait;
use flate2::read::GzDecoder;
use oms_dev_tools::{
    DebugReportBundle, DevToolsError, DiagnosticRedactor, LicenseReport, RawSseRingBuffer,
    RenderRepaintProfiler, Sigusr2DebugHandler, SmokeTestRunner, SystemPromptDump,
    diagnostics::{
        DebugAction, DebugActionOutput, DebugBundleLimits, DiagnosticSystemInfo, LicenseNotice,
        RawSseBufferConfig, RawSseDelta, RawSseEventInput, RawSseRecord, RawSseResponseMeta,
        RedactionRuleSpec, RepaintProfilerLimits, SmokeCheck, SmokeCheckOutcome,
        SystemPromptDumpOptions, SystemPromptSection, ToolPromptEntry, parse_debug_request,
        parse_debug_result, system_prompt::SystemPromptSectionKind, verify_ready_record,
    },
};
use oms_sdk::{Clock, FixedClock};
use serde_json::json;
use tar::Archive;
use tempfile::TempDir;

#[test]
fn redactor_scrubs_explicit_secrets_api_keys_bearer_tokens_and_private_paths() {
    let custom_secret = "custom-tenant-credential-991122";
    let redactor = DiagnosticRedactor::with_rules(
        vec![
            RedactionRuleSpec::secret(custom_secret),
            RedactionRuleSpec::private_path("/srv/private-vault"),
        ],
        4_096,
    )
    .expect("valid redactor");

    // Debug formatting must never leak registered secret literals.
    let debug_text = format!("{redactor:?}");
    assert!(!debug_text.contains(custom_secret));

    let jwt_sample = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signaturevalue123456";
    let payload = format!(
        "Authorization: Bearer tok_supersecretvalue123456\n\
         spaced: Bearer  tok_doublespace998877\n\
         tabbed: Bearer\ttok_tabseparated554433\n\
         openai=sk-proj-abc1234567890xyz\n\
         anthropic=sk-ant-9876543210abcdef\n\
         github=ghp_1234567890abcdefghij\n\
         jwt={jwt_sample}\n\
         json={{\"api_key\": \"unprefixed_json_secret_777\", \"api-key\": \"hyphen_secret_888\"}}\n\
         escaped={{\\\"api_key\\\":\\\"escaped_json_secret_999\\\"}}\n\
         custom={custom_secret}\n\
         home=/home/alice/project and /Users/bob/src and /srv/private-vault/key.pem"
    );
    let scrubbed = redactor.redact_text(&payload).expect("redaction succeeds");
    for forbidden in [
        "tok_supersecretvalue123456",
        "tok_doublespace998877",
        "tok_tabseparated554433",
        "sk-proj-abc1234567890xyz",
        "sk-ant-9876543210abcdef",
        "ghp_1234567890abcdefghij",
        jwt_sample,
        "unprefixed_json_secret_777",
        "hyphen_secret_888",
        "escaped_json_secret_999",
        custom_secret,
        "/home/alice",
        "/Users/bob",
        "/srv/private-vault",
    ] {
        assert!(
            !scrubbed.contains(forbidden),
            "secret `{forbidden}` leaked into `{scrubbed}`"
        );
    }
    assert!(scrubbed.contains("[REDACTED]"));
    assert!(scrubbed.contains("[REDACTED_PATH]"));

    // Binary payloads with invalid UTF-8 bytes must still scrub embedded ASCII secrets.
    let mut mixed_bytes = vec![0xff, 0xfe, b' '];
    mixed_bytes.extend_from_slice(b"sk-proj-binaryleak1234567890");
    let scrubbed_bytes = redactor
        .redact_bytes(&mixed_bytes)
        .expect("binary redaction succeeds");
    let lossy = String::from_utf8_lossy(&scrubbed_bytes);
    assert!(!lossy.contains("sk-proj-binaryleak1234567890"));
    assert!(lossy.contains("[REDACTED]"));

    // Oversized PEM private keys (> max_pattern_bytes) and Authorization: Token headers
    // must be scrubbed in balanced chunks through oms-redaction-kernel, never silently dropped.
    let small_cap_redactor =
        DiagnosticRedactor::with_rules(vec![RedactionRuleSpec::secret("explicit_tok_1234")], 128)
            .expect("small cap redactor");
    let pem_body = "MIIEowIBAAKCAQEA".repeat(32);
    let pem_payload = format!(
        "Authorization: Token opaque_auth_token_998877\n\
         -----BEGIN RSA PRIVATE KEY-----\n{pem_body}\n-----END RSA PRIVATE KEY-----\n\
         trailing=sk-ant-afterpem1234567890"
    );
    let scrubbed_pem = small_cap_redactor
        .redact_text(&pem_payload)
        .expect("oversized PEM redaction succeeds");
    assert!(!scrubbed_pem.contains("opaque_auth_token_998877"));
    assert!(!scrubbed_pem.contains("MIIEowIBAAKCAQEA"));
    assert!(!scrubbed_pem.contains("sk-ant-afterpem1234567890"));
    assert!(scrubbed_pem.contains("[REDACTED]"));

    // Truncated PEM key without END trailer must also be scrubbed fail-closed.
    let truncated_pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw";
    let scrubbed_trunc = small_cap_redactor
        .redact_text(truncated_pem)
        .expect("truncated PEM redacted");
    assert!(!scrubbed_trunc.contains("MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw"));

    // Embedded URL credentials (scheme://user:password@host) must be scrubbed without
    // corrupting unrelated words or non-credential URLs.
    let url_payload = "db=postgres://admin:supersecret@db.internal:5432/app \
                       api=https://user:pass@api.example.com/v1 \
                       safe=https://example.com:8443/pass";
    let scrubbed_url = small_cap_redactor
        .redact_text(url_payload)
        .expect("URL credential redaction succeeds");
    assert!(!scrubbed_url.contains("supersecret"));
    assert!(!scrubbed_url.contains(":pass@"));
    assert!(scrubbed_url.contains("postgres://admin:[REDACTED]@db.internal:5432/app"));
    assert!(scrubbed_url.contains("https://user:[REDACTED]@api.example.com/v1"));
    assert!(scrubbed_url.contains("https://example.com:8443/pass"));
}

#[test]
fn redactor_handles_binary_pem_ansi_boundaries_special_kv_and_multiline_sse_pem() {
    let redactor = DiagnosticRedactor::new().expect("redactor");

    // 1. Binary buffer with invalid UTF-8 bytes inside complete & truncated PEM blocks and URL userinfo.
    let mut binary_pem = Vec::new();
    binary_pem.extend_from_slice(b"-----BEGIN PRIVATE KEY-----\nMIIEvQIBADAN");
    binary_pem.push(0xff);
    binary_pem.extend_from_slice(b"BODYDATA\n-----END PRIVATE KEY-----\ntrailer ");
    binary_pem.extend_from_slice(b"postgres://admin:bin");
    binary_pem.push(0xfe);
    binary_pem.extend_from_slice(b"secret@db.internal/app");
    let scrubbed_bin = redactor
        .redact_bytes(&binary_pem)
        .expect("binary PEM & URL redacted");
    let bin_lossy = String::from_utf8_lossy(&scrubbed_bin);
    assert!(!bin_lossy.contains("MIIEvQIBADAN"));
    assert!(!bin_lossy.contains("BODYDATA"));
    assert!(!bin_lossy.contains("secret@db.internal"));
    assert!(bin_lossy.contains("postgres://admin:[REDACTED]@db.internal/app"));

    let mut trunc_bin_pem = Vec::new();
    trunc_bin_pem.extend_from_slice(b"-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK");
    trunc_bin_pem.push(0xff);
    trunc_bin_pem.extend_from_slice(b"TRUNCATED");
    let scrubbed_trunc_bin = redactor
        .redact_bytes(&trunc_bin_pem)
        .expect("truncated binary PEM redacted");
    let trunc_lossy = String::from_utf8_lossy(&scrubbed_trunc_bin);
    assert!(!trunc_lossy.contains("MIIEowIBAAK"));
    assert!(!trunc_lossy.contains("TRUNCATED"));

    // 2. ANSI SGR/CSI prefixes and special-character KV / tilde Bearer secrets.
    let ansi_and_special = "\x1b[31mBearer tok~12345678\x1b[0m\n\
        \x1b[1;31msk-ant-ansi1234567890\x1b[0m\n\
        \x1b[31mpassword=p@ss!w0rd#2026\x1b[0m\n\
        {\"password\": \"q@ss!w0rd#2026\"}\n\
        {\\\"password\\\":\\\"esc@p3!#2026\\\"}\n\
        api_key=val$123*456&safe=ok";
    let scrubbed_ansi = redactor
        .redact_text(ansi_and_special)
        .expect("ANSI and special KV redacted");
    for leaked in [
        "tok~12345678",
        "sk-ant-ansi1234567890",
        "p@ss!w0rd#2026",
        "w0rd#2026",
        "q@ss!w0rd#2026",
        "esc@p3!#2026",
        "val$123*456",
    ] {
        assert!(
            !scrubbed_ansi.contains(leaked),
            "secret `{leaked}` leaked in `{scrubbed_ansi}`"
        );
    }
    assert!(scrubbed_ansi.contains("&safe=ok"));

    // 3. Multi-line PEM block split across RawSseEventInput::raw_lines must scrub all body lines.
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
    let mut ring = RawSseRingBuffer::with_config(RawSseBufferConfig::default(), redactor, clock)
        .expect("ring");
    ring.record_event(&RawSseEventInput {
        provider: Some("openai".to_owned()),
        model: None,
        api: None,
        request_id: Some("req-pem".to_owned()),
        event: Some("delta".to_owned()),
        raw_lines: vec![
            "data: -----BEGIN PRIVATE KEY-----".to_owned(),
            "data: MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw".to_owned(),
            "data: -----END PRIVATE KEY-----".to_owned(),
        ],
    })
    .expect("record multiline PEM event");
    let wire = ring.to_raw_text().expect("render wire");
    assert!(!wire.contains("MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw"));
    assert!(!wire.contains("BEGIN PRIVATE KEY"));
    assert!(wire.contains("[REDACTED]"));

    // Mirror delta `apply` must also redact multi-line PEM frames across joined lines.
    let raw_delta = RawSseDelta {
        records: vec![RawSseRecord::Event {
            sequence: 99,
            timestamp_unix_ms: 1_700_000_000_001,
            provider: Some("openai".to_owned()),
            model: None,
            api: None,
            request_id: Some("req-delta-pem".to_owned()),
            event: Some("delta".to_owned()),
            raw_lines: vec![
                "data: -----BEGIN RSA PRIVATE KEY-----".to_owned(),
                "data: MIIEowIBAAKCAQEA9988776655".to_owned(),
                "data: -----END RSA PRIVATE KEY-----".to_owned(),
            ],
            truncated: false,
            original_bytes: 120,
        }],
        dropped_records: 0,
        dropped_bytes: 0,
        total_events: 1,
        last_updated_at_unix_ms: Some(1_700_000_000_001),
    };
    ring.apply(raw_delta).expect("apply multiline PEM delta");
    let wire_after = ring.to_raw_text().expect("render wire after apply");
    assert!(!wire_after.contains("MIIEowIBAAKCAQEA9988776655"));
}

#[tokio::test]
async fn sigusr2_handler_rejects_oversized_ready_and_request_control_files() {
    let dir = TempDir::new().expect("temp dir");
    let signal_dir = dir.path().join("signals");
    let reports_dir = dir.path().join("reports");
    std::fs::create_dir_all(&signal_dir).expect("create signal dir");
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));

    let handler = Sigusr2DebugHandler::with_identity(
        55_555,
        1_700_000_000_000,
        signal_dir.clone(),
        reports_dir,
        clock,
    );

    // Oversized > 16 KiB ready file with valid JSON prefix must fail verification cleanly.
    let oversized_ready = format!(
        "{{\"pid\":55555,\"started_at_unix_ms\":1700000000000}}{}",
        " ".repeat(20_000)
    );
    std::fs::write(handler.ready_path(), oversized_ready).expect("write oversized ready");
    assert!(!verify_ready_record(&signal_dir, 55_555, 1_700_000_000_000).expect("verify ok"));

    // Oversized > 16 KiB request file must fail closed with BudgetExceeded and be removed.
    let oversized_req = format!("{{\"action\":\"report\"}}{}", " ".repeat(20_000));
    std::fs::write(handler.request_path(), oversized_req).expect("write oversized request");
    let err = handler
        .handle_signal_once(|_, _| async {
            Ok(DebugActionOutput {
                path: PathBuf::from("unused"),
                summary: None,
            })
        })
        .await;
    assert!(matches!(
        err,
        Err(DevToolsError::BudgetExceeded {
            resource: "debug_request_bytes",
            ..
        })
    ));
    assert!(!handler.request_path().exists());
}

#[test]
fn raw_sse_ring_buffer_redacts_on_ingest_and_emit_while_enforcing_fifo_and_compaction_caps() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<FixedClock>::clone(&clock);
    let secret = "sk-live-sse-secret-abcdef123456";
    let redactor = DiagnosticRedactor::with_rules(vec![RedactionRuleSpec::secret(secret)], 4_096)
        .expect("valid redactor");

    let config = RawSseBufferConfig {
        max_events: 3,
        max_bytes: 4_096,
        max_event_bytes: 1_024,
    };
    let mut ring = RawSseRingBuffer::with_config(config, redactor.clone(), Arc::clone(&clock_dyn))
        .expect("ring initializes");

    let seq1 = ring
        .record_response(&RawSseResponseMeta {
            status: 200,
            provider: Some("openai".to_owned()),
            model: Some("gpt-5".to_owned()),
            api: Some("responses".to_owned()),
            request_id: Some(format!("req-{secret}")),
            transport: Some("http".to_owned()),
        })
        .expect("record response");
    assert_eq!(seq1, 1);

    // Oversized JSON payload with huge tool description gets compacted/trimmed within max_event_bytes.
    let huge_desc = "x".repeat(2_000);
    let oversized_line = format!(
        "data: {{\"tools\":[{{\"name\":\"shell\",\"description\":\"{huge_desc}\"}}],\"key\":\"{secret}\"}}"
    );
    ring.record_event(&RawSseEventInput {
        provider: Some("openai".to_owned()),
        model: Some("gpt-5".to_owned()),
        api: Some("responses".to_owned()),
        request_id: Some("req-2".to_owned()),
        event: Some("response.created".to_owned()),
        raw_lines: vec![oversized_line],
    })
    .expect("record oversized event");

    for idx in 0..3u32 {
        clock.advance_ms(10);
        ring.record_event(&RawSseEventInput {
            provider: Some("openai".to_owned()),
            model: Some("gpt-5".to_owned()),
            api: Some("responses".to_owned()),
            request_id: Some("req-2".to_owned()),
            event: Some("delta".to_owned()),
            raw_lines: vec![format!(
                "data: {{\"idx\":{idx},\"bearer\":\"Bearer {secret}\"}}"
            )],
        })
        .expect("record delta");
    }

    assert!(ring.len() <= 3);
    assert!(ring.dropped_records() >= 2);
    assert!(ring.total_bytes() <= config.max_bytes);

    let wire = ring.to_raw_text().expect("render raw text");
    assert!(wire.contains(": oms-debug-dropped "));
    assert!(!wire.contains(secret));

    let per_request = ring
        .to_request_text("openai", "req-2")
        .expect("request capture")
        .expect("events present");
    assert!(!per_request.contains(secret));

    // Mirror delta apply enforces local redaction too.
    let delta = ring.since(0);
    let mut mirror =
        RawSseRingBuffer::with_config(config, redactor.clone(), Arc::clone(&clock_dyn))
            .expect("mirror");
    mirror.apply(delta).expect("apply delta");
    assert!(!mirror.to_raw_text().expect("mirror wire").contains(secret));

    // Minimal valid budget (max_bytes=512, max_event_bytes=256) strictly bounds oversized
    // response metadata (preventing newline injection or draining to 0) and oversized single events.
    let tight_cfg = RawSseBufferConfig {
        max_events: 4,
        max_bytes: 512,
        max_event_bytes: 256,
    };
    let mut tight =
        RawSseRingBuffer::with_config(tight_cfg, redactor, clock).expect("tight buffer");
    let huge_req_id = format!("req-{}\ndata: injected", "a".repeat(2_048));
    tight
        .record_response(&RawSseResponseMeta {
            status: 200,
            provider: Some("p".repeat(1_024)),
            model: Some("m".repeat(1_024)),
            api: Some("a".repeat(1_024)),
            request_id: Some(huge_req_id),
            transport: Some("t".repeat(1_024)),
        })
        .expect("oversized response metadata bounded");
    assert_eq!(tight.len(), 1);
    assert!(tight.total_bytes() <= tight_cfg.max_bytes);
    let tight_wire = tight.to_raw_text().expect("tight wire");
    assert!(!tight_wire.contains("\ndata: injected"));

    tight
        .record_event(&RawSseEventInput {
            provider: Some("openai".to_owned()),
            model: None,
            api: None,
            request_id: Some("r1".to_owned()),
            event: None,
            raw_lines: vec![format!("data: {}", "z".repeat(10_000))],
        })
        .expect("oversized event strictly clamped");
    assert!(!tight.is_empty());
    assert!(tight.total_bytes() <= tight_cfg.max_bytes);
}

#[test]
fn debug_report_bundle_scrubs_every_entry_through_redaction_kernel_and_rejects_traversal() {
    let dir = TempDir::new().expect("temp dir");
    let secret = "sk-ant-bundle-top-secret-987654321";
    let redactor = DiagnosticRedactor::with_rules(vec![RedactionRuleSpec::secret(secret)], 4_096)
        .expect("redactor");
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));

    let mut sse = RawSseRingBuffer::with_config(
        RawSseBufferConfig::default(),
        redactor.clone(),
        Arc::clone(&clock),
    )
    .expect("sse");
    sse.record_event(&RawSseEventInput {
        provider: Some("anthropic".to_owned()),
        model: Some("claude-sonnet".to_owned()),
        api: Some("messages".to_owned()),
        request_id: Some("req-1".to_owned()),
        event: Some("message_delta".to_owned()),
        raw_lines: vec![format!("data: {{\"secret\":\"{secret}\"}}")],
    })
    .expect("record sse");

    let mut profiler = RenderRepaintProfiler::with_clock(
        format!("/home/carol/session-{secret}"),
        120,
        40,
        RepaintProfilerLimits::default(),
        Arc::clone(&clock),
    )
    .expect("profiler");
    profiler.record_frame(12, 4_096, 3).expect("frame");
    let profile_report = profiler.finish();

    let mut dump = SystemPromptDump::default();
    dump.push_section(SystemPromptSection {
        kind: SystemPromptSectionKind::Base,
        label: "base".to_owned(),
        content: format!("System key {secret} at /home/carol/workspace"),
    });

    let mut bundle =
        DebugReportBundle::with_limits(redactor, Arc::clone(&clock), DebugBundleLimits::default())
            .expect("bundle");

    // Path traversal must fail closed.
    assert!(matches!(
        bundle.add_entry("../escape.txt", b"bad"),
        Err(DevToolsError::InvalidEntryPath { .. })
    ));
    assert!(matches!(
        bundle.add_entry("/abs/path.txt", b"bad"),
        Err(DevToolsError::InvalidEntryPath { .. })
    ));

    let info = DiagnosticSystemInfo::collect("0.2.0", "/home/carol/workspace");
    bundle.add_system_info(&info).expect("system info");

    let mut env = BTreeMap::new();
    env.insert("OPENAI_API_KEY".to_owned(), secret.to_owned());
    env.insert("SAFE_VAR".to_owned(), format!("contains {secret}"));
    bundle.add_sanitized_env(&env).expect("env");
    bundle
        .add_config(&json!({ "token": secret, "home": "/Users/carol/repo" }))
        .expect("config");
    bundle
        .add_session_transcript(&format!("{{\"text\":\"Bearer {secret}\"}}\n"))
        .expect("session");
    bundle
        .add_logs(&format!(
            "ERROR auth failed with {secret} in /home/carol/app"
        ))
        .expect("logs");
    bundle.add_raw_sse("main-agent", &sse).expect("raw sse");
    bundle
        .add_repaint_profile(&profile_report)
        .expect("profile");
    bundle
        .add_system_prompt_dump(&dump, &SystemPromptDumpOptions::default())
        .expect("system prompt");

    let written = bundle
        .write_to_dir(dir.path(), Some("diagnostic-report.tar.gz"))
        .expect("write archive");
    assert!(written.path.exists());
    assert!(written.files.contains(&"system.json".to_owned()));
    assert!(written.files.contains(&"env.json".to_owned()));
    assert!(written.files.contains(&"raw-sse/main-agent.txt".to_owned()));
    assert!(written.files.contains(&"system-prompt.txt".to_owned()));

    // Unpack every single entry from the written .tar.gz and verify ZERO secret or home-path leakage.
    let archive_bytes = std::fs::read(&written.path).expect("read archive");
    let gz = GzDecoder::new(archive_bytes.as_slice());
    let mut tar = Archive::new(gz);
    let mut verified_entries = 0usize;
    for entry_res in tar.entries().expect("tar entries") {
        let mut entry = entry_res.expect("entry");
        let mut content = String::new();
        entry.read_to_string(&mut content).expect("utf8 entry");
        assert!(
            !content.contains(secret),
            "secret leaked in archive entry: {content}"
        );
        assert!(
            !content.contains("/home/carol") && !content.contains("/Users/carol"),
            "private path leaked in archive entry: {content}"
        );
        verified_entries += 1;
    }
    assert_eq!(verified_entries, written.files.len());
}

#[test]
fn system_prompt_dump_redacts_every_emitted_byte_and_fails_closed_on_unknown_tools() {
    let secret = "ghp_promptsecretvalue1234567890";
    let redactor = DiagnosticRedactor::new().expect("redactor");
    let mut dump = SystemPromptDump::default();
    dump.push_section(SystemPromptSection {
        kind: SystemPromptSectionKind::Base,
        label: "base".to_owned(),
        content: format!("Base instructions referencing {secret}"),
    });
    dump.push_section(SystemPromptSection {
        kind: SystemPromptSectionKind::Project,
        label: "project".to_owned(),
        content: "Project context in /home/dave/repo".to_owned(),
    });
    dump.push_tool(ToolPromptEntry {
        name: "read".to_owned(),
        description: format!("Reads files safely without leaking {secret}"),
        parameters_schema: json!({ "type": "object" }),
        examples: vec![format!("read /Users/dave/file with Bearer {secret}")],
    });

    let sys_opts = SystemPromptDumpOptions {
        include_project: false,
        ..Default::default()
    };
    let rendered = dump
        .render_text(&sys_opts, &redactor)
        .expect("render system prompt");
    assert!(!rendered.contains(secret));
    assert!(!rendered.contains("Project context"));

    let tool_opts = SystemPromptDumpOptions {
        tool_prompts: Some(vec!["read".to_owned()]),
        ..Default::default()
    };
    let tool_rendered = dump
        .render_text(&tool_opts, &redactor)
        .expect("render tool prompt");
    assert!(tool_rendered.contains("# Tool: read"));
    assert!(!tool_rendered.contains(secret));
    assert!(!tool_rendered.contains("/Users/dave"));

    // Unknown tool fails closed.
    let bad_opts = SystemPromptDumpOptions {
        tool_prompts: Some(vec!["nonexistent_tool".to_owned()]),
        ..Default::default()
    };
    assert!(matches!(
        dump.render_text(&bad_opts, &redactor),
        Err(DevToolsError::UnknownIdentifier { kind: "tool", .. })
    ));
}

#[tokio::test]
async fn sigusr2_handler_enforces_single_flight_ready_guard_and_confined_request_protocol() {
    let dir = TempDir::new().expect("temp dir");
    let signal_dir = dir.path().join("signals");
    let reports_dir = dir.path().join("reports");
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));

    let handler = Sigusr2DebugHandler::with_identity(
        42_424,
        1_700_000_000_000,
        signal_dir.clone(),
        reports_dir.clone(),
        Arc::clone(&clock),
    );
    handler.advertise_ready().expect("advertise ready");
    assert!(verify_ready_record(&signal_dir, 42_424, 1_700_000_000_000).expect("verify"));
    assert!(!verify_ready_record(&signal_dir, 42_424, 9_999).expect("reject wrong start time"));

    // Validate request parser bounds.
    assert_eq!(
        parse_debug_request(None).expect("default").action,
        DebugAction::Profile
    );
    assert!(parse_debug_request(Some(r#"{"action":"profile","seconds":999}"#)).is_err());

    // Write valid <pid>.json request and verify single-flight busy rejection on concurrent signal.
    std::fs::write(
        handler.request_path(),
        r#"{"action":"report","id":"req-abc"}"#,
    )
    .expect("write request");

    let handler_clone = handler.clone();
    let first = tokio::spawn(async move {
        handler_clone
            .handle_signal_once(|req, out_dir| async move {
                tokio::time::sleep(Duration::from_millis(40)).await;
                assert_eq!(req.action, DebugAction::Report);
                Ok(DebugActionOutput {
                    path: out_dir.join("bundle.tar.gz"),
                    summary: Some("bundle created".to_owned()),
                })
            })
            .await
    });

    // Wait briefly so the first handler acquires the instance busy guard.
    tokio::time::sleep(Duration::from_millis(10)).await;
    let second = handler
        .handle_signal_once(|_, _| async {
            Ok(DebugActionOutput {
                path: PathBuf::from("unused"),
                summary: None,
            })
        })
        .await
        .expect("busy call returns Ok(None)");
    assert!(second.is_none());

    let first_res = first
        .await
        .expect("join")
        .expect("handle ok")
        .expect("result present");
    assert!(first_res.ok);
    assert_eq!(first_res.id.as_deref(), Some("req-abc"));

    let done_raw = std::fs::read_to_string(handler.done_path()).expect("done file written");
    let parsed_done = parse_debug_result(&done_raw).expect("valid done json");
    assert_eq!(parsed_done, first_res);

    // Malformed request echoes client id in error result and consumes the request file.
    std::fs::write(
        handler.request_path(),
        r#"{"action":"unknown_op","id":"req-bad"}"#,
    )
    .expect("write bad request");
    let bad_res = handler
        .handle_signal_once(|_, _| async {
            Ok(DebugActionOutput {
                path: PathBuf::from("unused"),
                summary: None,
            })
        })
        .await
        .expect("handler catches malformed request")
        .expect("result emitted");
    assert!(!bad_res.ok);
    assert_eq!(bad_res.id.as_deref(), Some("req-bad"));
    assert!(!handler.request_path().exists());

    handler.remove_ready().expect("remove ready");
    assert!(!verify_ready_record(&signal_dir, 42_424, 1_700_000_000_000).expect("removed"));
}

#[tokio::test]
async fn sigusr2_handler_redacts_and_sanitizes_done_fields_on_success_error_and_malformed_requests()
{
    let dir = TempDir::new().expect("temp dir");
    let signal_dir = dir.path().join("signals");
    let reports_dir = dir.path().join("reports");
    std::fs::create_dir_all(&signal_dir).expect("create signal dir");
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));

    let custom_secret = "tenant-signal-secret-424242";
    let custom_path = "/srv/private-signal-vault";
    let redactor = DiagnosticRedactor::with_rules(
        vec![
            RedactionRuleSpec::secret(custom_secret),
            RedactionRuleSpec::private_path(custom_path),
        ],
        4_096,
    )
    .expect("custom redactor");

    let handler = Sigusr2DebugHandler::with_identity(
        77_777,
        1_700_000_000_000,
        signal_dir.clone(),
        reports_dir.clone(),
        Arc::clone(&clock),
    )
    .with_redactor(redactor);

    // 1. Success path: secrets, private paths, split-by-ANSI secrets, and terminal escapes in
    //    request id, output path, and summary must all be scrubbed in returned & persisted output.
    std::fs::write(
        handler.request_path(),
        format!(
            "{{\"action\":\"report\",\"id\":\"req-sk-proj-idsecret1234567890-{custom_secret}-\\u001b[31m\\u202e\"}}"
        ),
    )
    .expect("write success request");

    let success_res = handler
        .handle_signal_once(|_, _| async move {
            Ok(DebugActionOutput {
                path: PathBuf::from(format!(
                    "/home/alice/reports/{custom_path}/bundle-sk-ant-pathsecret123456-\x1b]0;spoof\x07.tar.gz"
                )),
                summary: Some(format!(
                    "done Bearer tok_summarysecret998877 db=postgres://admin:dbpass99@db.local/app \
                     split=sk-\x1b[0mant-splitsecret1234567890 custom={custom_secret} \u{202E}ok"
                )),
            })
        })
        .await
        .expect("handler ok")
        .expect("result present");
    assert!(success_res.ok);
    let done_success = std::fs::read_to_string(handler.done_path()).expect("read done success");
    assert_eq!(
        parse_debug_result(&done_success).expect("parse done success"),
        success_res
    );
    for forbidden in [
        "sk-proj-idsecret1234567890",
        "sk-ant-pathsecret123456",
        "tok_summarysecret998877",
        "dbpass99",
        "sk-ant-splitsecret1234567890",
        custom_secret,
        custom_path,
        "/home/alice",
        "\x1b",
        "\u{202E}",
        "\x07",
    ] {
        assert!(
            !done_success.contains(forbidden),
            "secret or escape `{forbidden:?}` leaked in success <pid>.done: {done_success}"
        );
    }
    assert!(done_success.contains("[REDACTED]"));
    assert!(done_success.contains("[REDACTED_PATH]"));

    // 2. Executor error path: secrets/paths/escapes in error string and request id are scrubbed.
    std::fs::write(
        handler.request_path(),
        "{\"action\":\"profile\",\"id\":\"err-ghp_reqidsecret1234567890\"}",
    )
    .expect("write error request");
    let err_res = handler
        .handle_signal_once(|_, _| async move {
            Err(DevToolsError::InvalidConfig {
                field: "profile",
                reason: format!(
                    "failed using sk-ant-execerrsecret1234567890 at /Users/bob/key {custom_secret} \x1b[31mboom\u{202E}"
                ),
            })
        })
        .await
        .expect("handler ok")
        .expect("error result present");
    assert!(!err_res.ok);
    let done_err = std::fs::read_to_string(handler.done_path()).expect("read done err");
    assert_eq!(
        parse_debug_result(&done_err).expect("parse done err"),
        err_res
    );
    for forbidden in [
        "ghp_reqidsecret1234567890",
        "sk-ant-execerrsecret1234567890",
        "/Users/bob",
        custom_secret,
        "\x1b",
        "\u{202E}",
    ] {
        assert!(
            !done_err.contains(forbidden),
            "secret or escape `{forbidden:?}` leaked in error <pid>.done: {done_err}"
        );
    }

    // 3. Malformed request path: secrets in malformed JSON / unknown action / request id are scrubbed.
    std::fs::write(
        handler.request_path(),
        format!(
            "{{\"action\":\"sk-ant-badactionsecret1234567890\",\"id\":\"bad-Bearer tok_malformed998877-{custom_secret}-\\u001b[31m\"}}"
        ),
    )
    .expect("write malformed request");
    let malformed_res = handler
        .handle_signal_once(|_, _| async {
            Ok(DebugActionOutput {
                path: PathBuf::from("unused"),
                summary: None,
            })
        })
        .await
        .expect("handler catches malformed request")
        .expect("malformed result present");
    assert!(!malformed_res.ok);
    let done_malformed = std::fs::read_to_string(handler.done_path()).expect("read done malformed");
    assert_eq!(
        parse_debug_result(&done_malformed).expect("parse done malformed"),
        malformed_res
    );
    for forbidden in [
        "sk-ant-badactionsecret1234567890",
        "tok_malformed998877",
        custom_secret,
        "\x1b",
    ] {
        assert!(
            !done_malformed.contains(forbidden),
            "secret or escape `{forbidden:?}` leaked in malformed <pid>.done: {done_malformed}"
        );
    }

    // 3b. Malformed JSON with unknown field carrying a secret must not leak via serde error text.
    std::fs::write(
        handler.request_path(),
        "{\"action\":\"report\",\"sk-ant-unknownfieldsecret1234567890\":1}",
    )
    .expect("write unknown-field request");
    let unknown_field_res = handler
        .handle_signal_once(|_, _| async {
            Ok(DebugActionOutput {
                path: PathBuf::from("unused"),
                summary: None,
            })
        })
        .await
        .expect("handler catches unknown field")
        .expect("unknown field result present");
    assert!(!unknown_field_res.ok);
    let done_unknown = std::fs::read_to_string(handler.done_path()).expect("read done unknown");
    assert!(!done_unknown.contains("sk-ant-unknownfieldsecret1234567890"));
    assert!(done_unknown.contains("[REDACTED]"));

    // 4. Default handler (without explicit with_redactor) still enforces structural redaction.
    let default_handler = Sigusr2DebugHandler::with_identity(
        77_778,
        1_700_000_000_000,
        signal_dir,
        reports_dir,
        clock,
    );
    std::fs::write(
        default_handler.request_path(),
        "{\"action\":\"memory\",\"id\":\"default-sk-proj-structsecret123456\"}",
    )
    .expect("write default handler request");
    let default_res = default_handler
        .handle_signal_once(|_, _| async {
            Ok(DebugActionOutput {
                path: PathBuf::from("/home/carol/mem.json"),
                summary: Some("ok sk-ant-defaultsecret1234567890".to_owned()),
            })
        })
        .await
        .expect("default handler ok")
        .expect("result present");
    assert!(default_res.ok);
    let done_default =
        std::fs::read_to_string(default_handler.done_path()).expect("read done default");
    assert!(!done_default.contains("sk-proj-structsecret123456"));
    assert!(!done_default.contains("sk-ant-defaultsecret1234567890"));
    assert!(!done_default.contains("/home/carol"));
}

#[test]
fn debug_report_bundle_enforces_entry_count_and_byte_budgets_fail_closed() {
    let redactor = DiagnosticRedactor::new().expect("redactor");
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
    let mut bundle = DebugReportBundle::with_limits(
        redactor,
        clock,
        DebugBundleLimits {
            max_entries: 2,
            max_entry_bytes: 32,
            max_total_bytes: 48,
        },
    )
    .expect("bundle");

    bundle
        .add_entry("first.txt", b"0123456789abcdef0123456789")
        .expect("first fits");
    assert!(matches!(
        bundle.add_entry("too_big.txt", &[b'x'; 40]),
        Err(DevToolsError::BudgetExceeded {
            resource: "debug_bundle_entry_bytes",
            ..
        })
    ));
    assert!(matches!(
        bundle.add_entry("total_overflow.txt", &[b'y'; 30]),
        Err(DevToolsError::BudgetExceeded {
            resource: "debug_bundle_total_bytes",
            ..
        })
    ));
    bundle
        .add_entry("second.txt", b"small")
        .expect("second fits");
    assert!(matches!(
        bundle.add_entry("third.txt", b"x"),
        Err(DevToolsError::BudgetExceeded {
            resource: "debug_bundle_entries",
            ..
        })
    ));
}

#[test]
fn render_repaint_profiler_aggregates_frame_stats_and_scrubs_regexp_frames() {
    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<FixedClock>::clone(&clock);
    let mut profiler = RenderRepaintProfiler::with_clock(
        "session-\x1b[31minjected",
        120,
        40,
        RepaintProfilerLimits {
            max_frames: 4,
            max_function_samples: 4,
        },
        clock_dyn,
    )
    .expect("profiler");
    profiler.set_transcript_counts(100, 40, 350);
    profiler.set_startup_timings(15, 25, 35, 12_000, 8);

    let measured = profiler
        .measure_frame(|| {
            clock.advance_ms(18);
            (10_240, 6)
        })
        .expect("measured frame");
    assert_eq!(measured.duration_ms, 18);
    profiler.record_frame(10, 10_240, 5).expect("frame 2");
    profiler.record_frame(30, 10_240, 7).expect("frame 3");
    profiler.record_frame(22, 10_240, 6).expect("frame 4");
    assert!(matches!(
        profiler.record_frame(5, 100, 1),
        Err(DevToolsError::BudgetExceeded {
            resource: "repaint_frames",
            ..
        })
    ));

    profiler
        .record_function_sample("RegExp:secret_pattern", "vm:1", 2_500, 10)
        .expect("regexp sample");
    profiler
        .record_function_sample("layout_rows", "src/ui.rs:42", 4_500, 20)
        .expect("normal sample");

    let report = profiler.finish();
    let stats = report.repaint_stats.as_ref().expect("stats present");
    assert_eq!(stats.count, 4);
    assert_eq!(stats.min_ms, 10);
    assert_eq!(stats.max_ms, 30);
    assert_eq!(stats.bytes_per_frame, 10_240);

    let md = report.to_markdown();
    assert!(!md.contains('\x1b'));
    assert!(!md.contains("secret_pattern"));
    assert!(md.contains("(regexp)"));
    assert!(md.contains("layout_rows"));
}

struct HangingSmokeCheck {
    name: String,
}

#[async_trait]
impl SmokeCheck for HangingSmokeCheck {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self) -> Result<String, DevToolsError> {
        tokio::time::sleep(Duration::from_millis(200)).await;
        Ok("never".to_owned())
    }
}

#[tokio::test]
async fn license_report_and_offline_smoke_runner_succeed_deterministically() {
    let mut licenses = LicenseReport::default_oms();
    licenses.add_notice(LicenseNotice {
        component: "flate2".to_owned(),
        license_spdx: "MIT OR Apache-2.0".to_owned(),
        text: "Compression library notice".to_owned(),
    });
    let text = licenses.render_text();
    assert!(text.contains("OMS License and Third-Party Notices"));
    assert!(text.contains("MIT License"));
    assert!(text.contains("flate2"));
    assert_eq!(licenses.content_digest(), licenses.content_digest());

    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
    let runner = SmokeTestRunner::with_builtin_checks(5_000, Arc::clone(&clock))
        .expect("builtin smoke checks");
    assert_eq!(runner.check_count(), 4);
    let report = runner.run_all().await;
    assert!(report.all_passed(), "smoke report failed: {report:?}");
    assert_eq!(report.passed, 4);
    assert_eq!(report.failed, 0);

    // Timeout enforcement on a slow smoke check.
    let mut timeout_runner = SmokeTestRunner::with_clock(20, clock).expect("short timeout runner");
    timeout_runner
        .register(Arc::new(HangingSmokeCheck {
            name: "hanging_check".to_owned(),
        }))
        .expect("register");
    let timeout_report = timeout_runner.run_all().await;
    assert!(!timeout_report.all_passed());
    assert_eq!(
        timeout_report.results[0].outcome,
        SmokeCheckOutcome::TimedOut
    );
}
