//! Redacted diagnostics, raw SSE ring buffers, live signal handling, repaint profiling,
//! system prompt dumping, license reporting, and offline smoke tests.
//!
//! Every byte persisted or emitted by [`DebugReportBundle`], [`RawSseRingBuffer`], and
//! [`SystemPromptDump`] passes through [`DiagnosticRedactor`], which delegates directly
//! to the formally verified `oms-redaction-kernel`.

pub mod bundle;
pub mod license;
pub mod profiler;
pub mod raw_sse;
pub mod redaction;
pub mod signal;
pub mod smoke;
pub mod system_prompt;

pub use self::{
    bundle::{
        BuiltDebugBundle, DebugBundleLimits, DebugReportBundle, DiagnosticSystemInfo,
        WrittenDebugBundle,
    },
    license::{LicenseNotice, LicenseReport},
    profiler::{
        FrameSample, FunctionSample, RenderRepaintProfiler, RenderRepaintReport,
        RepaintProfilerLimits, RepaintStats,
    },
    raw_sse::{
        RawSseBufferConfig, RawSseDelta, RawSseEventInput, RawSseRecord, RawSseResponseMeta,
        RawSseRingBuffer, RawSseSnapshot,
    },
    redaction::{DiagnosticRedactor, RedactionRuleSpec},
    signal::{
        DEBUG_ACTIONS, DEFAULT_PROFILE_SECONDS, DebugAction, DebugActionOutput, DebugReadyRecord,
        DebugRequest, DebugResult, MAX_PROFILE_SECONDS, Sigusr2DebugHandler, parse_debug_request,
        parse_debug_result, verify_ready_record,
    },
    smoke::{SmokeCheck, SmokeCheckOutcome, SmokeCheckResult, SmokeTestReport, SmokeTestRunner},
    system_prompt::{
        SystemPromptDump, SystemPromptDumpOptions, SystemPromptSection, SystemPromptSectionKind,
        ToolDescriptionMode, ToolPromptEntry,
    },
};
