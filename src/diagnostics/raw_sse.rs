//! Bounded FIFO ring buffer for raw provider HTTP responses and SSE frames.
//!
//! Every recorded header, identifier, and event payload passes through
//! [`DiagnosticRedactor`] (`oms-redaction-kernel`) on ingestion AND on emission,
//! with deterministic tool-schema compaction and head+tail elision on oversized frames.

use std::{collections::VecDeque, sync::Arc};

use oms_sdk::{Clock, SystemClock};
use serde::{Deserialize, Serialize};

use crate::{
    diagnostics::redaction::DiagnosticRedactor, error::DevToolsError, num::usize_to_u64_sat,
};

/// Default maximum retained records in [`RawSseRingBuffer`].
pub const DEFAULT_MAX_RAW_SSE_EVENTS: usize = 1_000;

/// Hard upper bound on `max_events` (`CS-37`).
pub const MAX_RAW_SSE_EVENTS_LIMIT: usize = 10_000;

/// Default maximum total retained bytes across all records in [`RawSseRingBuffer`].
pub const DEFAULT_MAX_RAW_SSE_BYTES: usize = 512 * 1024;

/// Hard upper bound on `max_bytes` (`CS-37`).
pub const MAX_RAW_SSE_BYTES_LIMIT: usize = 8 * 1024 * 1024;

/// Default maximum byte budget per single SSE event record.
pub const DEFAULT_MAX_RAW_SSE_EVENT_BYTES: usize = 64 * 1024;

/// Hard upper bound on `max_event_bytes` (`CS-37`).
pub const MAX_RAW_SSE_EVENT_BYTES_LIMIT: usize = 512 * 1024;

/// Reserved bytes for elision marker overhead inside over-budget events.
const ELIDED_MARKER_RESERVE: usize = 56;

/// Maximum characters preserved for individual tool schema/description fields during compaction.
const MAX_COMPACT_TOOL_FIELD_CHARS: usize = 200;

/// Maximum byte length preserved for any single metadata field (`provider`, `model`, `request_id`, etc.).
const MAX_METADATA_FIELD_BYTES: usize = 256;

/// Fixed formatting overhead for a `RawSseRecord::Response` header line.
const RESPONSE_HEADER_FIXED_OVERHEAD: usize = 112;

/// Bounds governing [`RawSseRingBuffer`] memory consumption (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawSseBufferConfig {
    /// Maximum number of retained records before FIFO eviction.
    pub max_events: usize,
    /// Maximum aggregate byte count across all retained records.
    pub max_bytes: usize,
    /// Maximum byte count retained for any single SSE event record.
    pub max_event_bytes: usize,
}

impl Default for RawSseBufferConfig {
    fn default() -> Self {
        Self {
            max_events: DEFAULT_MAX_RAW_SSE_EVENTS,
            max_bytes: DEFAULT_MAX_RAW_SSE_BYTES,
            max_event_bytes: DEFAULT_MAX_RAW_SSE_EVENT_BYTES,
        }
    }
}

impl RawSseBufferConfig {
    /// Validate buffer bounds fail-closed (`CS-34`, `CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        if self.max_events == 0 || self.max_events > MAX_RAW_SSE_EVENTS_LIMIT {
            return Err(DevToolsError::InvalidConfig {
                field: "max_events",
                reason: format!("must be in 1..={MAX_RAW_SSE_EVENTS_LIMIT}"),
            });
        }
        if self.max_bytes < 512 || self.max_bytes > MAX_RAW_SSE_BYTES_LIMIT {
            return Err(DevToolsError::InvalidConfig {
                field: "max_bytes",
                reason: format!("must be in 512..={MAX_RAW_SSE_BYTES_LIMIT}"),
            });
        }
        if self.max_event_bytes < 256 || self.max_event_bytes > MAX_RAW_SSE_EVENT_BYTES_LIMIT {
            return Err(DevToolsError::InvalidConfig {
                field: "max_event_bytes",
                reason: format!("must be in 256..={MAX_RAW_SSE_EVENT_BYTES_LIMIT}"),
            });
        }
        if self.max_event_bytes > self.max_bytes {
            return Err(DevToolsError::InvalidConfig {
                field: "max_event_bytes",
                reason: "must not exceed max_bytes".to_owned(),
            });
        }
        Ok(())
    }
}

/// Metadata captured when a provider HTTP/WebSocket response begins.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawSseResponseMeta {
    pub status: u16,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub api: Option<String>,
    pub request_id: Option<String>,
    pub transport: Option<String>,
}

/// Input frame pushed into [`RawSseRingBuffer::record_event`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawSseEventInput {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub api: Option<String>,
    pub request_id: Option<String>,
    pub event: Option<String>,
    pub raw_lines: Vec<String>,
}

/// A single redacted record retained inside [`RawSseRingBuffer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RawSseRecord {
    Response {
        sequence: u64,
        timestamp_unix_ms: u64,
        status: u16,
        provider: Option<String>,
        model: Option<String>,
        api: Option<String>,
        request_id: Option<String>,
        transport: Option<String>,
    },
    Event {
        sequence: u64,
        timestamp_unix_ms: u64,
        provider: Option<String>,
        model: Option<String>,
        api: Option<String>,
        request_id: Option<String>,
        event: Option<String>,
        raw_lines: Vec<String>,
        truncated: bool,
        original_bytes: usize,
    },
}

impl RawSseRecord {
    /// Monotonic sequence number of this record.
    pub const fn sequence(&self) -> u64 {
        match self {
            Self::Response { sequence, .. } | Self::Event { sequence, .. } => *sequence,
        }
    }

    /// Timestamp in milliseconds since Unix epoch.
    pub const fn timestamp_unix_ms(&self) -> u64 {
        match self {
            Self::Response {
                timestamp_unix_ms, ..
            }
            | Self::Event {
                timestamp_unix_ms, ..
            } => *timestamp_unix_ms,
        }
    }

    /// Provider identifier associated with this record, if any.
    pub fn provider(&self) -> Option<&str> {
        match self {
            Self::Response { provider, .. } | Self::Event { provider, .. } => provider.as_deref(),
        }
    }

    /// Request correlation identifier associated with this record, if any.
    pub fn request_id(&self) -> Option<&str> {
        match self {
            Self::Response { request_id, .. } | Self::Event { request_id, .. } => {
                request_id.as_deref()
            }
        }
    }

    /// Format this record as wire-style SSE lines.
    pub fn format_lines(&self) -> Vec<String> {
        match self {
            Self::Response {
                timestamp_unix_ms,
                status,
                provider,
                model,
                api,
                request_id,
                transport,
                ..
            } => {
                let mut fields = vec![
                    "oms-response".to_owned(),
                    format!("ts_ms={timestamp_unix_ms}"),
                    format!("status={status}"),
                ];
                if let Some(val) = provider {
                    fields.push(format!("provider={val}"));
                }
                if let Some(val) = model {
                    fields.push(format!("model={val}"));
                }
                if let Some(val) = api {
                    fields.push(format!("api={val}"));
                }
                if let Some(val) = request_id {
                    fields.push(format!("request_id={val}"));
                }
                if let Some(val) = transport {
                    fields.push(format!("transport={val}"));
                }
                vec![format!(": {}", fields.join(" "))]
            }
            Self::Event { raw_lines, .. } => raw_lines.clone(),
        }
    }
}

/// Point-in-time snapshot of [`RawSseRingBuffer`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawSseSnapshot {
    pub records: Vec<RawSseRecord>,
    pub dropped_records: u64,
    pub dropped_bytes: u64,
    pub total_events: u64,
    pub last_updated_at_unix_ms: Option<u64>,
}

/// Incremental delta returned by [`RawSseRingBuffer::since`] and applied via [`RawSseRingBuffer::apply`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawSseDelta {
    pub records: Vec<RawSseRecord>,
    pub dropped_records: u64,
    pub dropped_bytes: u64,
    pub total_events: u64,
    pub last_updated_at_unix_ms: Option<u64>,
}

struct StoredRecord {
    record: RawSseRecord,
    byte_cost: usize,
}

/// Bounded, redacting ring buffer for provider SSE diagnostics.
pub struct RawSseRingBuffer {
    config: RawSseBufferConfig,
    redactor: DiagnosticRedactor,
    clock: Arc<dyn Clock>,
    records: VecDeque<StoredRecord>,
    total_bytes: usize,
    dropped_records: u64,
    dropped_bytes: u64,
    total_events: u64,
    last_updated_at_unix_ms: Option<u64>,
    next_sequence: u64,
    revision: u64,
}

impl std::fmt::Debug for RawSseRingBuffer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RawSseRingBuffer")
            .field("config", &self.config)
            .field("retained_records", &self.records.len())
            .field("total_bytes", &self.total_bytes)
            .field("dropped_records", &self.dropped_records)
            .field("dropped_bytes", &self.dropped_bytes)
            .field("total_events", &self.total_events)
            .field("revision", &self.revision)
            .finish_non_exhaustive()
    }
}

impl RawSseRingBuffer {
    /// Construct a new bounded ring buffer with default limits and [`SystemClock`].
    pub fn new(redactor: DiagnosticRedactor) -> Result<Self, DevToolsError> {
        Self::with_config(
            RawSseBufferConfig::default(),
            redactor,
            Arc::new(SystemClock),
        )
    }

    /// Construct a new bounded ring buffer with explicit limits, redactor, and injected [`Clock`].
    pub fn with_config(
        config: RawSseBufferConfig,
        redactor: DiagnosticRedactor,
        clock: Arc<dyn Clock>,
    ) -> Result<Self, DevToolsError> {
        config.validate()?;
        Ok(Self {
            config,
            redactor,
            clock,
            records: VecDeque::new(),
            total_bytes: 0,
            dropped_records: 0,
            dropped_bytes: 0,
            total_events: 0,
            last_updated_at_unix_ms: None,
            next_sequence: 1,
            revision: 0,
        })
    }

    /// Current revision counter (incremented on every mutation).
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    /// Number of currently retained records.
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Returns `true` when no records are retained.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Current retained byte total.
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Number of records evicted due to count or byte budgets.
    pub const fn dropped_records(&self) -> u64 {
        self.dropped_records
    }

    /// Number of bytes evicted due to count or byte budgets.
    pub const fn dropped_bytes(&self) -> u64 {
        self.dropped_bytes
    }

    /// Total number of SSE event frames recorded (including evicted ones).
    pub const fn total_events(&self) -> u64 {
        self.total_events
    }

    /// Record a provider response header record after passing all fields through `oms-redaction-kernel`.
    pub fn record_response(&mut self, meta: &RawSseResponseMeta) -> Result<u64, DevToolsError> {
        let sequence = self.allocate_sequence()?;
        let timestamp_unix_ms = self.clock.now_unix_ms();
        let field_cap = max_metadata_field_bytes(self.config.max_bytes);
        let record = RawSseRecord::Response {
            sequence,
            timestamp_unix_ms,
            status: meta.status,
            provider: redact_opt(&self.redactor, meta.provider.as_deref(), field_cap)?,
            model: redact_opt(&self.redactor, meta.model.as_deref(), field_cap)?,
            api: redact_opt(&self.redactor, meta.api.as_deref(), field_cap)?,
            request_id: redact_opt(&self.redactor, meta.request_id.as_deref(), field_cap)?,
            transport: redact_opt(&self.redactor, meta.transport.as_deref(), field_cap)?,
        };
        let byte_cost = record_byte_cost(&record);
        self.push_record(record, byte_cost);
        Ok(sequence)
    }

    /// Record a raw SSE event frame after passing every byte through `oms-redaction-kernel`
    /// and enforcing `max_event_bytes` compaction/elision.
    pub fn record_event(&mut self, input: &RawSseEventInput) -> Result<u64, DevToolsError> {
        let sequence = self.allocate_sequence()?;
        let timestamp_unix_ms = self.clock.now_unix_ms();
        let field_cap = max_metadata_field_bytes(self.config.max_bytes);

        let redacted_lines = redact_raw_lines(&self.redactor, &input.raw_lines)?;
        let trimmed = trim_raw_lines(redacted_lines, self.config.max_event_bytes);

        let record = RawSseRecord::Event {
            sequence,
            timestamp_unix_ms,
            provider: redact_opt(&self.redactor, input.provider.as_deref(), field_cap)?,
            model: redact_opt(&self.redactor, input.model.as_deref(), field_cap)?,
            api: redact_opt(&self.redactor, input.api.as_deref(), field_cap)?,
            request_id: redact_opt(&self.redactor, input.request_id.as_deref(), field_cap)?,
            event: redact_opt(&self.redactor, input.event.as_deref(), field_cap)?,
            raw_lines: trimmed.lines,
            truncated: trimmed.truncated,
            original_bytes: trimmed.original_bytes,
        };
        self.total_events = self.total_events.saturating_add(1);
        self.push_record(record, trimmed.byte_cost);
        Ok(sequence)
    }

    /// Snapshot all currently retained records and counters.
    pub fn snapshot(&self) -> RawSseSnapshot {
        RawSseSnapshot {
            records: self
                .records
                .iter()
                .map(|slot| slot.record.clone())
                .collect(),
            dropped_records: self.dropped_records,
            dropped_bytes: self.dropped_bytes,
            total_events: self.total_events,
            last_updated_at_unix_ms: self.last_updated_at_unix_ms,
        }
    }

    /// Extract records with `sequence > after_sequence` for remote mirroring.
    pub fn since(&self, after_sequence: u64) -> RawSseDelta {
        let records = self
            .records
            .iter()
            .filter(|slot| slot.record.sequence() > after_sequence)
            .map(|slot| slot.record.clone())
            .collect();
        RawSseDelta {
            records,
            dropped_records: self.dropped_records,
            dropped_bytes: self.dropped_bytes,
            total_events: self.total_events,
            last_updated_at_unix_ms: self.last_updated_at_unix_ms,
        }
    }

    /// Apply a delta from another buffer, re-redacting every incoming record through this
    /// buffer's `oms-redaction-kernel` instance and enforcing local byte/count limits.
    pub fn apply(&mut self, delta: RawSseDelta) -> Result<(), DevToolsError> {
        let mut changed = false;
        let field_cap = max_metadata_field_bytes(self.config.max_bytes);
        for record in delta.records {
            let redacted = redact_record(
                &self.redactor,
                record,
                self.config.max_event_bytes,
                field_cap,
            )?;
            let byte_cost = record_byte_cost(&redacted);
            self.next_sequence = self
                .next_sequence
                .max(redacted.sequence().saturating_add(1));
            self.last_updated_at_unix_ms = Some(redacted.timestamp_unix_ms());
            self.total_bytes = self.total_bytes.saturating_add(byte_cost);
            self.records.push_back(StoredRecord {
                record: redacted,
                byte_cost,
            });
            changed = true;
        }
        if changed {
            self.enforce_limits();
            self.revision = self.revision.saturating_add(1);
        }
        self.dropped_records = self.dropped_records.max(delta.dropped_records);
        self.dropped_bytes = self.dropped_bytes.max(delta.dropped_bytes);
        self.total_events = self.total_events.max(delta.total_events);
        if delta.last_updated_at_unix_ms.is_some() {
            self.last_updated_at_unix_ms = delta.last_updated_at_unix_ms;
        }
        Ok(())
    }

    /// Clear every retained record and reset counters.
    pub fn clear(&mut self) {
        self.records.clear();
        self.total_bytes = 0;
        self.dropped_records = 0;
        self.dropped_bytes = 0;
        self.total_events = 0;
        self.last_updated_at_unix_ms = None;
        self.revision = self.revision.saturating_add(1);
    }

    /// Render the entire retained window as wire-format SSE text, passing every emitted
    /// byte through `oms-redaction-kernel`.
    pub fn to_raw_text(&self) -> Result<String, DevToolsError> {
        let mut body = String::new();
        for (idx, slot) in self.records.iter().enumerate() {
            if idx > 0 {
                body.push('\n');
            }
            for line in slot.record.format_lines() {
                body.push_str(&line);
                body.push('\n');
            }
        }
        let full = if self.dropped_records == 0 {
            body
        } else {
            let header = format!(
                ": oms-debug-dropped records={} bytes={}\n\n",
                self.dropped_records, self.dropped_bytes
            );
            if body.is_empty() {
                header
            } else {
                format!("{header}{body}")
            }
        };
        self.redactor.redact_text(&full)
    }

    /// Render the retained capture scoped to a single `(provider, request_id)` pair,
    /// passing every emitted byte through `oms-redaction-kernel`.
    pub fn to_request_text(
        &self,
        provider: &str,
        request_id: &str,
    ) -> Result<Option<String>, DevToolsError> {
        let mut chunks = Vec::new();
        let mut events = 0usize;
        let mut truncated = 0usize;
        for slot in &self.records {
            if slot.record.provider() != Some(provider)
                || slot.record.request_id() != Some(request_id)
            {
                continue;
            }
            if let RawSseRecord::Event {
                truncated: is_truncated,
                ..
            } = slot.record
            {
                events = events.saturating_add(1);
                if is_truncated {
                    truncated = truncated.saturating_add(1);
                }
            }
            let mut text = slot.record.format_lines().join("\n");
            text.push('\n');
            chunks.push(text);
        }
        if events == 0 {
            return Ok(None);
        }
        let combined = format!(
            ": local-only payload capture; retained_events={events} truncated_events={truncated}\n\n{}",
            chunks.join("\n")
        );
        self.redactor.redact_text(&combined).map(Some)
    }

    fn allocate_sequence(&mut self) -> Result<u64, DevToolsError> {
        let seq = self.next_sequence;
        self.next_sequence = seq.checked_add(1).ok_or(DevToolsError::NumericOverflow {
            context: "raw_sse_sequence",
        })?;
        Ok(seq)
    }

    fn push_record(&mut self, record: RawSseRecord, byte_cost: usize) {
        self.last_updated_at_unix_ms = Some(record.timestamp_unix_ms());
        self.total_bytes = self.total_bytes.saturating_add(byte_cost);
        self.records.push_back(StoredRecord { record, byte_cost });
        self.enforce_limits();
        self.revision = self.revision.saturating_add(1);
    }

    fn enforce_limits(&mut self) {
        while self.records.len() > self.config.max_events
            || self.total_bytes > self.config.max_bytes
        {
            let Some(evicted) = self.records.pop_front() else {
                break;
            };
            self.total_bytes = self.total_bytes.saturating_sub(evicted.byte_cost);
            self.dropped_records = self.dropped_records.saturating_add(1);
            self.dropped_bytes = self
                .dropped_bytes
                .saturating_add(usize_to_u64_sat(evicted.byte_cost));
        }
    }
}

fn max_metadata_field_bytes(max_bytes: usize) -> usize {
    max_bytes
        .saturating_sub(RESPONSE_HEADER_FIXED_OVERHEAD)
        .checked_div(5)
        .unwrap_or(0)
        .min(MAX_METADATA_FIELD_BYTES)
}

fn redact_raw_lines(
    redactor: &DiagnosticRedactor,
    raw_lines: &[String],
) -> Result<Vec<String>, DevToolsError> {
    if raw_lines.is_empty() {
        return Ok(Vec::new());
    }
    let joined = raw_lines.join("\n");
    let scrubbed = redactor.redact_text(&joined)?;
    Ok(scrubbed.split('\n').map(str::to_owned).collect())
}

fn redact_opt(
    redactor: &DiagnosticRedactor,
    value: Option<&str>,
    max_field_bytes: usize,
) -> Result<Option<String>, DevToolsError> {
    value
        .map(|text| {
            let scrubbed = redactor.redact_text(text)?;
            let single_line: String = scrubbed
                .chars()
                .map(|ch| if ch.is_control() { ' ' } else { ch })
                .collect();
            Ok(truncate_utf8_prefix(&single_line, max_field_bytes).to_owned())
        })
        .transpose()
}

fn redact_record(
    redactor: &DiagnosticRedactor,
    record: RawSseRecord,
    max_event_bytes: usize,
    max_field_bytes: usize,
) -> Result<RawSseRecord, DevToolsError> {
    match record {
        RawSseRecord::Response {
            sequence,
            timestamp_unix_ms,
            status,
            provider,
            model,
            api,
            request_id,
            transport,
        } => Ok(RawSseRecord::Response {
            sequence,
            timestamp_unix_ms,
            status,
            provider: redact_opt(redactor, provider.as_deref(), max_field_bytes)?,
            model: redact_opt(redactor, model.as_deref(), max_field_bytes)?,
            api: redact_opt(redactor, api.as_deref(), max_field_bytes)?,
            request_id: redact_opt(redactor, request_id.as_deref(), max_field_bytes)?,
            transport: redact_opt(redactor, transport.as_deref(), max_field_bytes)?,
        }),
        RawSseRecord::Event {
            sequence,
            timestamp_unix_ms,
            provider,
            model,
            api,
            request_id,
            event,
            raw_lines,
            truncated,
            original_bytes,
        } => {
            let scrubbed = redact_raw_lines(redactor, &raw_lines)?;
            let trimmed = trim_raw_lines(scrubbed, max_event_bytes);
            Ok(RawSseRecord::Event {
                sequence,
                timestamp_unix_ms,
                provider: redact_opt(redactor, provider.as_deref(), max_field_bytes)?,
                model: redact_opt(redactor, model.as_deref(), max_field_bytes)?,
                api: redact_opt(redactor, api.as_deref(), max_field_bytes)?,
                request_id: redact_opt(redactor, request_id.as_deref(), max_field_bytes)?,
                event: redact_opt(redactor, event.as_deref(), max_field_bytes)?,
                raw_lines: trimmed.lines,
                truncated: truncated || trimmed.truncated,
                original_bytes: original_bytes.max(trimmed.original_bytes),
            })
        }
    }
}

struct TrimmedLines {
    lines: Vec<String>,
    truncated: bool,
    original_bytes: usize,
    byte_cost: usize,
}

fn count_lines_bytes(lines: &[String]) -> usize {
    lines.iter().fold(0usize, |acc, line| {
        acc.saturating_add(line.len().saturating_add(1))
    })
}

fn record_byte_cost(record: &RawSseRecord) -> usize {
    count_lines_bytes(&record.format_lines()).saturating_add(1)
}

fn trim_raw_lines(raw_lines: Vec<String>, max_event_bytes: usize) -> TrimmedLines {
    let original_bytes = count_lines_bytes(&raw_lines);
    if original_bytes.saturating_add(1) <= max_event_bytes {
        return TrimmedLines {
            lines: raw_lines,
            truncated: false,
            original_bytes,
            byte_cost: original_bytes.saturating_add(1),
        };
    }

    let marker = format!(": oms-debug-truncated original_bytes={original_bytes}");
    let marker_reserve = marker
        .len()
        .saturating_add(ELIDED_MARKER_RESERVE)
        .saturating_add(2);
    let budget = max_event_bytes.saturating_sub(marker_reserve).max(32);
    let mut lines = compact_tool_lines(&raw_lines).unwrap_or(raw_lines);
    let compacted_bytes = count_lines_bytes(&lines);
    if compacted_bytes > budget {
        lines = head_tail_trim(&lines, budget, compacted_bytes);
    }
    lines.push(marker);
    let mut byte_cost = count_lines_bytes(&lines).saturating_add(1);
    while byte_cost > max_event_bytes && lines.len() > 1 {
        drop(lines.remove(0));
        byte_cost = count_lines_bytes(&lines).saturating_add(1);
    }
    if byte_cost > max_event_bytes {
        if let Some(only_line) = lines.first_mut() {
            let max_line_len = max_event_bytes.saturating_sub(2);
            *only_line = truncate_utf8_prefix(only_line, max_line_len).to_owned();
        }
        byte_cost = count_lines_bytes(&lines).saturating_add(1);
    }
    TrimmedLines {
        lines,
        truncated: true,
        original_bytes,
        byte_cost,
    }
}

fn elide_chars(text: &str, max_chars: usize) -> String {
    let total_chars = text.chars().count();
    if total_chars <= max_chars {
        return text.to_owned();
    }
    let prefix: String = text.chars().take(max_chars).collect();
    let omitted = total_chars.saturating_sub(max_chars);
    format!("{prefix}… (+{omitted} chars)")
}

fn compact_tool_entry(value: &mut serde_json::Value) -> bool {
    let Some(obj) = value.as_object_mut() else {
        return false;
    };
    let mut changed = false;
    if let Some(function_val) = obj.get_mut("function") {
        if compact_tool_entry(function_val) {
            changed = true;
        }
    }
    for key in ["parameters", "input_schema"] {
        if let Some(schema_val) = obj.get_mut(key) {
            if !schema_val.is_null() {
                let serialized = schema_val.as_str().map_or_else(
                    || serde_json::to_string(schema_val).unwrap_or_default(),
                    str::to_owned,
                );
                if serialized.chars().count() > MAX_COMPACT_TOOL_FIELD_CHARS {
                    *schema_val = serde_json::Value::String(elide_chars(
                        &serialized,
                        MAX_COMPACT_TOOL_FIELD_CHARS,
                    ));
                    changed = true;
                }
            }
        }
    }
    if let Some(desc_val) = obj.get_mut("description") {
        if let Some(desc) = desc_val.as_str() {
            if desc.chars().count() > MAX_COMPACT_TOOL_FIELD_CHARS {
                *desc_val =
                    serde_json::Value::String(elide_chars(desc, MAX_COMPACT_TOOL_FIELD_CHARS));
                changed = true;
            }
        }
    }
    changed
}

fn compact_tools_deep(node: &mut serde_json::Value) -> bool {
    match node {
        serde_json::Value::Array(items) => {
            let mut changed = false;
            for item in items {
                if compact_tools_deep(item) {
                    changed = true;
                }
            }
            changed
        }
        serde_json::Value::Object(map) => {
            let mut changed = false;
            for (key, value) in map {
                if key == "tools" {
                    if let Some(tools) = value.as_array_mut() {
                        for tool in tools {
                            if compact_tool_entry(tool) {
                                changed = true;
                            }
                        }
                    }
                } else if compact_tools_deep(value) {
                    changed = true;
                }
            }
            changed
        }
        _ => false,
    }
}

fn compact_tool_lines(raw_lines: &[String]) -> Option<Vec<String>> {
    let mut changed = false;
    let mut out = Vec::with_capacity(raw_lines.len());
    for line in raw_lines {
        if let Some(rest) = line.strip_prefix("data:") {
            let payload = rest.strip_prefix(' ').unwrap_or(rest);
            if payload.len() > MAX_COMPACT_TOOL_FIELD_CHARS {
                if let Ok(mut parsed) = serde_json::from_str::<serde_json::Value>(payload) {
                    if compact_tools_deep(&mut parsed) {
                        if let Ok(reencoded) = serde_json::to_string(&parsed) {
                            out.push(format!("data: {reencoded}"));
                            changed = true;
                            continue;
                        }
                    }
                }
            }
        }
        out.push(line.clone());
    }
    changed.then_some(out)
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

fn truncate_utf8_suffix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut start = text.len().saturating_sub(max_bytes);
    while start < text.len() && !text.is_char_boundary(start) {
        start = start.saturating_add(1);
    }
    text.get(start..).unwrap_or("")
}

fn head_tail_trim(lines: &[String], budget: usize, total_bytes: usize) -> Vec<String> {
    let head_budget = budget / 2;
    let tail_budget = budget.saturating_sub(head_budget);

    let mut head_idx = 0usize;
    let mut head_rem = head_budget;
    let mut out = Vec::new();
    while let Some(line) = lines.get(head_idx) {
        let cost = line.len().saturating_add(1);
        if cost > head_rem {
            break;
        }
        head_rem = head_rem.saturating_sub(cost);
        out.push(line.clone());
        head_idx = head_idx.saturating_add(1);
    }

    let mut tail_rev = Vec::new();
    let mut tail_left = tail_budget;
    let mut tail_end = lines.len();
    while tail_end > head_idx {
        let candidate_idx = tail_end.saturating_sub(1);
        let Some(line) = lines.get(candidate_idx) else {
            break;
        };
        let cost = line.len().saturating_add(1);
        if cost > tail_left {
            break;
        }
        tail_left = tail_left.saturating_sub(cost);
        tail_rev.push(line.clone());
        tail_end = candidate_idx;
    }
    tail_rev.reverse();

    let mut elided = total_bytes
        .saturating_sub(count_lines_bytes(&out))
        .saturating_sub(count_lines_bytes(&tail_rev));

    if head_idx < tail_end {
        let first_straddle = lines.get(head_idx).map_or("", String::as_str);
        let last_straddle = lines
            .get(tail_end.saturating_sub(1))
            .map_or("", String::as_str);
        let head_slice = truncate_utf8_prefix(first_straddle, head_rem.saturating_sub(4));
        let tail_slice = truncate_utf8_suffix(last_straddle, tail_left.saturating_sub(4));
        elided = elided
            .saturating_sub(head_slice.len())
            .saturating_sub(tail_slice.len());
        if !head_slice.is_empty() {
            out.push(format!("{head_slice}…"));
        }
        out.push(format!(": oms-debug-elided bytes={elided}"));
        if !tail_slice.is_empty() {
            out.push(format!("…{tail_slice}"));
        }
    } else if elided > 0 {
        out.push(format!(": oms-debug-elided bytes={elided}"));
    }

    out.extend(tail_rev);
    out
}
