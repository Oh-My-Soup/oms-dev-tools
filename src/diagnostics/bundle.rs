//! Bounded, redacted `.tar.gz` diagnostic bundle builder.
//!
//! Every entry added to [`DebugReportBundle`] is validated for strict lexical path
//! containment, bounded by per-entry and total byte caps (`CS-37`), scrubbed through
//! `oms-redaction-kernel` (`CS-55`), and written atomically with owner-only permissions.

use std::{
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
};

use flate2::{Compression, write::GzEncoder};
use oms_contracts::{ContentDigest, RelativeResourcePath};
use oms_platform_user::private;
use oms_sdk::{Clock, SystemClock};
use serde::{Deserialize, Serialize};
use tar::{Builder, Header};

use crate::{
    diagnostics::{
        profiler::RenderRepaintReport,
        raw_sse::RawSseRingBuffer,
        redaction::DiagnosticRedactor,
        system_prompt::{SystemPromptDump, SystemPromptDumpOptions},
    },
    error::DevToolsError,
    num::usize_to_u64_sat,
};

/// Default maximum number of entries in a [`DebugReportBundle`].
pub const DEFAULT_MAX_BUNDLE_ENTRIES: usize = 128;

/// Hard upper bound on entries in a bundle (`CS-37`).
pub const MAX_BUNDLE_ENTRIES_LIMIT: usize = 1_024;

/// Default maximum byte size of any single bundle entry (2 MiB).
pub const DEFAULT_MAX_BUNDLE_ENTRY_BYTES: usize = 2 * 1024 * 1024;

/// Hard upper bound on any single bundle entry (8 MiB).
pub const MAX_BUNDLE_ENTRY_BYTES_LIMIT: usize = 8 * 1024 * 1024;

/// Default maximum aggregate uncompressed bytes across all bundle entries (16 MiB).
pub const DEFAULT_MAX_BUNDLE_TOTAL_BYTES: usize = 16 * 1024 * 1024;

/// Hard upper bound on total uncompressed bytes across a bundle (64 MiB).
pub const MAX_BUNDLE_TOTAL_BYTES_LIMIT: usize = 64 * 1024 * 1024;

/// Resource limits for [`DebugReportBundle`] (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugBundleLimits {
    pub max_entries: usize,
    pub max_entry_bytes: usize,
    pub max_total_bytes: usize,
}

impl Default for DebugBundleLimits {
    fn default() -> Self {
        Self {
            max_entries: DEFAULT_MAX_BUNDLE_ENTRIES,
            max_entry_bytes: DEFAULT_MAX_BUNDLE_ENTRY_BYTES,
            max_total_bytes: DEFAULT_MAX_BUNDLE_TOTAL_BYTES,
        }
    }
}

impl DebugBundleLimits {
    /// Validate bundle limits fail-closed.
    pub fn validate(&self) -> Result<(), DevToolsError> {
        if self.max_entries == 0 || self.max_entries > MAX_BUNDLE_ENTRIES_LIMIT {
            return Err(DevToolsError::InvalidConfig {
                field: "max_entries",
                reason: format!("must be in 1..={MAX_BUNDLE_ENTRIES_LIMIT}"),
            });
        }
        if self.max_entry_bytes == 0 || self.max_entry_bytes > MAX_BUNDLE_ENTRY_BYTES_LIMIT {
            return Err(DevToolsError::InvalidConfig {
                field: "max_entry_bytes",
                reason: format!("must be in 1..={MAX_BUNDLE_ENTRY_BYTES_LIMIT}"),
            });
        }
        if self.max_total_bytes == 0 || self.max_total_bytes > MAX_BUNDLE_TOTAL_BYTES_LIMIT {
            return Err(DevToolsError::InvalidConfig {
                field: "max_total_bytes",
                reason: format!("must be in 1..={MAX_BUNDLE_TOTAL_BYTES_LIMIT}"),
            });
        }
        if self.max_entry_bytes > self.max_total_bytes {
            return Err(DevToolsError::InvalidConfig {
                field: "max_entry_bytes",
                reason: "must not exceed max_total_bytes".to_owned(),
            });
        }
        Ok(())
    }
}

/// Sanitized host system metadata captured in `system.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticSystemInfo {
    pub os: String,
    pub arch: String,
    pub cpu_count: usize,
    pub app_version: String,
    pub working_dir: String,
    pub shell: Option<String>,
    pub terminal: Option<String>,
}

impl DiagnosticSystemInfo {
    /// Collect basic host metadata from Rust standard library primitives without invoking shells.
    pub fn collect(app_version: impl Into<String>, working_dir: impl Into<String>) -> Self {
        let cpu_count = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        Self {
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            cpu_count,
            app_version: app_version.into(),
            working_dir: working_dir.into(),
            shell: None,
            terminal: None,
        }
    }
}

/// Encoded `.tar.gz` bundle bytes and manifest metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltDebugBundle {
    pub files: Vec<String>,
    pub archive_bytes: Vec<u8>,
    pub archive_digest: ContentDigest,
    pub uncompressed_bytes: usize,
}

/// Result returned when writing a debug bundle to disk via owner-only atomic replacement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrittenDebugBundle {
    pub path: PathBuf,
    pub files: Vec<String>,
    pub archive_digest: ContentDigest,
    pub archive_bytes_len: usize,
}

/// Builder for redacted `.tar.gz` debug report bundles (`CS-37`, `CS-55`).
pub struct DebugReportBundle {
    redactor: DiagnosticRedactor,
    clock: Arc<dyn Clock>,
    limits: DebugBundleLimits,
    entries: BTreeMap<String, Vec<u8>>,
    total_bytes: usize,
}

impl std::fmt::Debug for DebugReportBundle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("DebugReportBundle")
            .field("limits", &self.limits)
            .field("entry_count", &self.entries.len())
            .field("total_bytes", &self.total_bytes)
            .finish_non_exhaustive()
    }
}

impl DebugReportBundle {
    /// Construct a new bundle with default limits and [`SystemClock`].
    pub fn new(redactor: DiagnosticRedactor) -> Result<Self, DevToolsError> {
        Self::with_limits(
            redactor,
            Arc::new(SystemClock),
            DebugBundleLimits::default(),
        )
    }

    /// Construct a new bundle with explicit redactor, injected [`Clock`], and byte/count limits.
    pub fn with_limits(
        redactor: DiagnosticRedactor,
        clock: Arc<dyn Clock>,
        limits: DebugBundleLimits,
    ) -> Result<Self, DevToolsError> {
        limits.validate()?;
        Ok(Self {
            redactor,
            clock,
            limits,
            entries: BTreeMap::new(),
            total_bytes: 0,
        })
    }

    /// Add `system.json` to the bundle after passing all bytes through `oms-redaction-kernel`.
    pub fn add_system_info(&mut self, info: &DiagnosticSystemInfo) -> Result<(), DevToolsError> {
        let json = serde_json::to_vec_pretty(info).map_err(|source| DevToolsError::Json {
            context: "debug_bundle.system_info",
            source,
        })?;
        self.add_entry("system.json", &json)
    }

    /// Add `env.json` with sensitive keys masked and all values passed through `oms-redaction-kernel`.
    pub fn add_sanitized_env(
        &mut self,
        env: &BTreeMap<String, String>,
    ) -> Result<(), DevToolsError> {
        let sanitized = self.redactor.sanitize_env(env)?;
        let json = serde_json::to_vec_pretty(&sanitized).map_err(|source| DevToolsError::Json {
            context: "debug_bundle.env",
            source,
        })?;
        self.add_entry("env.json", &json)
    }

    /// Add `config.json` to the bundle after redaction.
    pub fn add_config(&mut self, config: &serde_json::Value) -> Result<(), DevToolsError> {
        let json = serde_json::to_vec_pretty(config).map_err(|source| DevToolsError::Json {
            context: "debug_bundle.config",
            source,
        })?;
        self.add_entry("config.json", &json)
    }

    /// Add `session.jsonl` to the bundle after redaction.
    pub fn add_session_transcript(&mut self, jsonl: &str) -> Result<(), DevToolsError> {
        self.add_entry("session.jsonl", jsonl.as_bytes())
    }

    /// Add `logs.txt` to the bundle after redaction.
    pub fn add_logs(&mut self, logs: &str) -> Result<(), DevToolsError> {
        self.add_entry("logs.txt", logs.as_bytes())
    }

    /// Add `raw-sse/<agent>.txt` from a [`RawSseRingBuffer`] after redaction.
    pub fn add_raw_sse(
        &mut self,
        agent_id: &str,
        buffer: &RawSseRingBuffer,
    ) -> Result<(), DevToolsError> {
        let scrubbed_id = self.redactor.redact_text(agent_id)?;
        let safe_name = sanitize_archive_stem(&scrubbed_id)?;
        let text = buffer.to_raw_text()?;
        self.add_entry(&format!("raw-sse/{safe_name}.txt"), text.as_bytes())
    }

    /// Add `profile.json` and `profile.md` from a [`RenderRepaintReport`] after redaction.
    pub fn add_repaint_profile(
        &mut self,
        report: &RenderRepaintReport,
    ) -> Result<(), DevToolsError> {
        let json = serde_json::to_vec_pretty(report).map_err(|source| DevToolsError::Json {
            context: "debug_bundle.profile",
            source,
        })?;
        self.add_entry("profile.json", &json)?;
        self.add_entry("profile.md", report.to_markdown().as_bytes())
    }

    /// Add `system-prompt.txt` from a [`SystemPromptDump`] after redaction.
    pub fn add_system_prompt_dump(
        &mut self,
        dump: &SystemPromptDump,
        options: &SystemPromptDumpOptions,
    ) -> Result<(), DevToolsError> {
        let bytes = dump.render_bytes(options, &self.redactor)?;
        self.add_entry("system-prompt.txt", &bytes)
    }

    /// Add an arbitrary relative entry, enforcing path containment, byte/count caps, and
    /// `oms-redaction-kernel` scrubbing on every byte.
    pub fn add_entry(
        &mut self,
        relative_path: &str,
        raw_bytes: &[u8],
    ) -> Result<(), DevToolsError> {
        let validated = RelativeResourcePath::parse(relative_path).map_err(|err| {
            DevToolsError::InvalidEntryPath {
                path: relative_path.to_owned(),
                reason: err.to_string(),
            }
        })?;
        if validated.is_root() {
            return Err(DevToolsError::InvalidEntryPath {
                path: relative_path.to_owned(),
                reason: "entry path must not be empty".to_owned(),
            });
        }
        let key = validated.as_str().to_owned();
        if raw_bytes.len() > self.limits.max_entry_bytes {
            return Err(DevToolsError::BudgetExceeded {
                resource: "debug_bundle_entry_bytes",
                observed: usize_to_u64_sat(raw_bytes.len()),
                max: usize_to_u64_sat(self.limits.max_entry_bytes),
            });
        }

        // Scrub EVERY byte through oms-redaction-kernel before storing in the bundle.
        let redacted = self.redactor.redact_bytes(raw_bytes)?;
        if redacted.len() > self.limits.max_entry_bytes {
            return Err(DevToolsError::BudgetExceeded {
                resource: "debug_bundle_entry_bytes",
                observed: usize_to_u64_sat(redacted.len()),
                max: usize_to_u64_sat(self.limits.max_entry_bytes),
            });
        }

        let replacing_len = self.entries.get(&key).map_or(0, Vec::len);
        let next_entries = if self.entries.contains_key(&key) {
            self.entries.len()
        } else {
            self.entries.len().saturating_add(1)
        };
        if next_entries > self.limits.max_entries {
            return Err(DevToolsError::BudgetExceeded {
                resource: "debug_bundle_entries",
                observed: usize_to_u64_sat(next_entries),
                max: usize_to_u64_sat(self.limits.max_entries),
            });
        }

        let next_total = self
            .total_bytes
            .saturating_sub(replacing_len)
            .checked_add(redacted.len())
            .ok_or(DevToolsError::NumericOverflow {
                context: "debug_bundle_total_bytes",
            })?;
        if next_total > self.limits.max_total_bytes {
            return Err(DevToolsError::BudgetExceeded {
                resource: "debug_bundle_total_bytes",
                observed: usize_to_u64_sat(next_total),
                max: usize_to_u64_sat(self.limits.max_total_bytes),
            });
        }

        self.entries.insert(key, redacted);
        self.total_bytes = next_total;
        Ok(())
    }

    /// Borrow an already-redacted entry by relative archive path.
    pub fn entry_bytes(&self, relative_path: &str) -> Option<&[u8]> {
        self.entries.get(relative_path).map(Vec::as_slice)
    }

    /// Encode all entries into a deterministic, redacted `.tar.gz` archive in memory.
    pub fn build_tar_gz(&self) -> Result<BuiltDebugBundle, DevToolsError> {
        let mtime_secs = self.clock.now_unix_secs();
        let encoder = GzEncoder::new(Vec::new(), Compression::default());
        let mut tar_builder = Builder::new(encoder);
        let mut files = Vec::with_capacity(self.entries.len());
        let mut uncompressed_bytes = 0usize;

        for (name, bytes) in &self.entries {
            // Re-run through oms-redaction-kernel on emit as defense-in-depth (`CS-55`).
            let scrubbed = self.redactor.redact_bytes(bytes)?;
            let mut header = Header::new_gnu();
            header.set_size(usize_to_u64_sat(scrubbed.len()));
            header.set_mode(0o600);
            header.set_mtime(mtime_secs);
            header.set_cksum();
            tar_builder
                .append_data(&mut header, name, scrubbed.as_slice())
                .map_err(|source| DevToolsError::Io {
                    context: "debug_bundle.tar_append",
                    source,
                })?;
            files.push(name.clone());
            uncompressed_bytes = uncompressed_bytes.saturating_add(scrubbed.len());
        }

        let mut encoder = tar_builder
            .into_inner()
            .map_err(|source| DevToolsError::Io {
                context: "debug_bundle.tar_finish",
                source,
            })?;
        encoder.flush().map_err(|source| DevToolsError::Io {
            context: "debug_bundle.gzip_flush",
            source,
        })?;
        let archive_bytes = encoder.finish().map_err(|source| DevToolsError::Io {
            context: "debug_bundle.gzip_finish",
            source,
        })?;
        let archive_digest = ContentDigest::sha256_of(&archive_bytes);

        Ok(BuiltDebugBundle {
            files,
            archive_bytes,
            archive_digest,
            uncompressed_bytes,
        })
    }

    /// Build the redacted `.tar.gz` archive and write it atomically to `reports_dir` with
    /// owner-only (`0o600`) permissions via `oms-platform-user::private::replace_file`.
    pub fn write_to_dir(
        &self,
        reports_dir: &Path,
        filename: Option<&str>,
    ) -> Result<WrittenDebugBundle, DevToolsError> {
        let resolved_name = match filename {
            Some(custom) => validate_single_filename(custom)?,
            None => format!("oms-report-{}.tar.gz", self.clock.now_unix_ms()),
        };
        private::create_dir_all(reports_dir).map_err(|source| DevToolsError::Io {
            context: "debug_bundle.create_reports_dir",
            source,
        })?;
        let built = self.build_tar_gz()?;
        let output_path = reports_dir.join(&resolved_name);
        private::replace_file(&output_path, &built.archive_bytes).map_err(|source| {
            DevToolsError::Io {
                context: "debug_bundle.write_archive",
                source,
            }
        })?;
        Ok(WrittenDebugBundle {
            path: output_path,
            files: built.files,
            archive_digest: built.archive_digest,
            archive_bytes_len: built.archive_bytes.len(),
        })
    }
}

fn sanitize_archive_stem(raw: &str) -> Result<String, DevToolsError> {
    let cleaned: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .take(64)
        .collect();
    if cleaned.is_empty() {
        return Err(DevToolsError::InvalidEntryPath {
            path: raw.to_owned(),
            reason: "agent identifier must not be empty".to_owned(),
        });
    }
    Ok(cleaned)
}

fn validate_single_filename(name: &str) -> Result<String, DevToolsError> {
    let parsed =
        RelativeResourcePath::parse(name).map_err(|err| DevToolsError::InvalidEntryPath {
            path: name.to_owned(),
            reason: err.to_string(),
        })?;
    if parsed.is_root() || parsed.as_str().contains('/') {
        return Err(DevToolsError::InvalidEntryPath {
            path: name.to_owned(),
            reason: "filename must be a single relative path component".to_owned(),
        });
    }
    Ok(parsed.as_str().to_owned())
}
