//! Instance-scoped `SIGUSR2` debug protocol handler (`oms debug <pid>`).
//!
//! Zero process-global mutable statics (`CS-21`) and `#![forbid(unsafe_code)]`.
//! Reads `<pid>.json` requests through [`ConfinedRoot`], runs the requested action with
//! single-flight busy fencing, and atomically publishes `<pid>.done` via
//! `oms-platform-user::private::replace_file`.

use std::{
    future::Future,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use oms_platform_fs_safe::ConfinedRoot;
use oms_platform_user::private;
use oms_sdk::{Clock, SystemClock};
use serde::{Deserialize, Serialize};

use crate::error::DevToolsError;

/// All supported live debug actions.
pub const DEBUG_ACTIONS: [DebugAction; 3] = [
    DebugAction::Profile,
    DebugAction::Report,
    DebugAction::Memory,
];

/// Default CPU/repaint profile window in seconds when omitted from `<pid>.json`.
pub const DEFAULT_PROFILE_SECONDS: u32 = 10;

/// Maximum profile duration accepted by [`parse_debug_request`] (`CS-37`).
pub const MAX_PROFILE_SECONDS: u32 = 600;

/// Maximum byte size accepted for `<pid>.json` or `<pid>.ready` control files (`CS-37`).
const MAX_SIGNAL_CONTROL_BYTES: usize = 16 * 1024;

/// Debug action invoked on a live process over the signal file protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugAction {
    Profile,
    Report,
    Memory,
}

impl DebugAction {
    /// Canonical lowercase action name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Profile => "profile",
            Self::Report => "report",
            Self::Memory => "memory",
        }
    }
}

/// Validated debug request parsed from `<pid>.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugRequest {
    pub action: DebugAction,
    pub seconds: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

impl Default for DebugRequest {
    fn default() -> Self {
        Self {
            action: DebugAction::Profile,
            seconds: DEFAULT_PROFILE_SECONDS,
            id: None,
        }
    }
}

/// Capability advertisement written to `<pid>.ready` with a PID-reuse start-time guard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugReadyRecord {
    pub pid: u32,
    pub started_at_unix_ms: u64,
}

/// Output produced by an action runner for a [`DebugRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugActionOutput {
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// Outcome serialized atomically to `<pid>.done`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugResult {
    pub ok: bool,
    pub action: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDebugRequest {
    action: DebugAction,
    #[serde(default)]
    seconds: Option<u32>,
    #[serde(default)]
    id: Option<String>,
}

/// Parse and validate `<pid>.json` request text fail-closed.
///
/// An absent or whitespace-only payload maps to [`DebugRequest::default`].
pub fn parse_debug_request(raw: Option<&str>) -> Result<DebugRequest, DevToolsError> {
    let Some(trimmed) = raw.map(str::trim).filter(|text| !text.is_empty()) else {
        return Ok(DebugRequest::default());
    };
    if trimmed.len() > MAX_SIGNAL_CONTROL_BYTES {
        return Err(DevToolsError::BudgetExceeded {
            resource: "debug_request_bytes",
            observed: u64::try_from(trimmed.len()).unwrap_or(u64::MAX),
            max: u64::try_from(MAX_SIGNAL_CONTROL_BYTES).unwrap_or(u64::MAX),
        });
    }
    let parsed: RawDebugRequest =
        serde_json::from_str(trimmed).map_err(|source| DevToolsError::Json {
            context: "debug_request",
            source,
        })?;
    let seconds = parsed.seconds.unwrap_or(DEFAULT_PROFILE_SECONDS);
    if seconds == 0 || seconds > MAX_PROFILE_SECONDS {
        return Err(DevToolsError::InvalidConfig {
            field: "seconds",
            reason: format!("must be in 1..={MAX_PROFILE_SECONDS}, got {seconds}"),
        });
    }
    if let Some(ref req_id) = parsed.id {
        if req_id.len() > 256 || req_id.bytes().any(|byte| byte == 0) {
            return Err(DevToolsError::InvalidConfig {
                field: "id",
                reason: "request id must be <= 256 bytes without NUL".to_owned(),
            });
        }
    }
    Ok(DebugRequest {
        action: parsed.action,
        seconds,
        id: parsed.id,
    })
}

/// Parse `<pid>.done` result text if valid.
pub fn parse_debug_result(raw: &str) -> Result<DebugResult, DevToolsError> {
    if raw.len() > MAX_SIGNAL_CONTROL_BYTES {
        return Err(DevToolsError::BudgetExceeded {
            resource: "debug_result_bytes",
            observed: u64::try_from(raw.len()).unwrap_or(u64::MAX),
            max: u64::try_from(MAX_SIGNAL_CONTROL_BYTES).unwrap_or(u64::MAX),
        });
    }
    serde_json::from_str(raw).map_err(|source| DevToolsError::Json {
        context: "debug_result",
        source,
    })
}

/// Verify that `<pid>.ready` inside `signal_dir` matches both `pid` and `expected_started_at_unix_ms`.
pub fn verify_ready_record(
    signal_dir: &Path,
    pid: u32,
    expected_started_at_unix_ms: u64,
) -> Result<bool, DevToolsError> {
    let root = match ConfinedRoot::open(signal_dir) {
        Ok(root) => root,
        Err(err) if is_fs_not_found(&err) => return Ok(false),
        Err(err) => return Err(DevToolsError::FsSafe(err)),
    };
    let filename = format!("{pid}.ready");
    let read = match root.read_file_bounded(&filename, MAX_SIGNAL_CONTROL_BYTES) {
        Ok(read) => read,
        Err(err) if is_fs_not_found(&err) => return Ok(false),
        Err(err) => return Err(DevToolsError::FsSafe(err)),
    };
    if read.truncated {
        return Ok(false);
    }
    let Ok(record) = serde_json::from_slice::<DebugReadyRecord>(&read.bytes) else {
        return Ok(false);
    };
    Ok(record.pid == pid && record.started_at_unix_ms == expected_started_at_unix_ms)
}

fn is_fs_not_found(err: &oms_platform_fs_safe::FsSafeError) -> bool {
    matches!(err, oms_platform_fs_safe::FsSafeError::NotFound { .. })
        || matches!(
            err,
            oms_platform_fs_safe::FsSafeError::Io { source, .. }
                if source.kind() == std::io::ErrorKind::NotFound
        )
}

struct BusyGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::Release);
    }
}

/// Instance-scoped `SIGUSR2` debug protocol handler (zero process-global mutable statics).
#[derive(Clone)]
pub struct Sigusr2DebugHandler {
    pid: u32,
    started_at_unix_ms: u64,
    signal_dir: PathBuf,
    reports_dir: PathBuf,
    busy: Arc<AtomicBool>,
    clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for Sigusr2DebugHandler {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Sigusr2DebugHandler")
            .field("pid", &self.pid)
            .field("started_at_unix_ms", &self.started_at_unix_ms)
            .field("signal_dir", &self.signal_dir)
            .field("reports_dir", &self.reports_dir)
            .field("busy", &self.busy.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl Sigusr2DebugHandler {
    /// Create a new instance-scoped handler using [`SystemClock`] and the current process PID.
    pub fn new(signal_dir: PathBuf, reports_dir: PathBuf) -> Self {
        let clock: Arc<dyn Clock> = Arc::new(SystemClock);
        let started_at_unix_ms = clock.now_unix_ms();
        Self {
            pid: std::process::id(),
            started_at_unix_ms,
            signal_dir,
            reports_dir,
            busy: Arc::new(AtomicBool::new(false)),
            clock,
        }
    }

    /// Create a handler with explicit PID, start timestamp, and injected [`Clock`] for deterministic tests.
    pub fn with_identity(
        pid: u32,
        started_at_unix_ms: u64,
        signal_dir: PathBuf,
        reports_dir: PathBuf,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            pid,
            started_at_unix_ms,
            signal_dir,
            reports_dir,
            busy: Arc::new(AtomicBool::new(false)),
            clock,
        }
    }

    /// Path to `<pid>.json` request file.
    pub fn request_path(&self) -> PathBuf {
        self.signal_dir.join(format!("{}.json", self.pid))
    }

    /// Path to `<pid>.done` result file.
    pub fn done_path(&self) -> PathBuf {
        self.signal_dir.join(format!("{}.done", self.pid))
    }

    /// Path to `<pid>.ready` capability advertisement file.
    pub fn ready_path(&self) -> PathBuf {
        self.signal_dir.join(format!("{}.ready", self.pid))
    }

    /// Configured process identifier for this handler.
    pub const fn pid(&self) -> u32 {
        self.pid
    }

    /// Recorded process start timestamp for PID-reuse validation.
    pub const fn started_at_unix_ms(&self) -> u64 {
        self.started_at_unix_ms
    }

    /// Injected clock reference.
    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }

    /// Returns `true` while an action is actively executing on this handler instance.
    pub fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire)
    }

    /// Atomically publish `<pid>.ready` with owner-only permissions.
    pub fn advertise_ready(&self) -> Result<PathBuf, DevToolsError> {
        private::create_dir_all(&self.signal_dir).map_err(|source| DevToolsError::Io {
            context: "sigusr2.create_signal_dir",
            source,
        })?;
        let record = DebugReadyRecord {
            pid: self.pid,
            started_at_unix_ms: self.started_at_unix_ms,
        };
        let mut bytes =
            serde_json::to_vec_pretty(&record).map_err(|source| DevToolsError::Json {
                context: "sigusr2.ready_record",
                source,
            })?;
        bytes.push(b'\n');
        let path = self.ready_path();
        private::replace_file(&path, &bytes).map_err(|source| DevToolsError::Io {
            context: "sigusr2.write_ready",
            source,
        })?;
        Ok(path)
    }

    /// Remove `<pid>.ready` on shutdown if present.
    pub fn remove_ready(&self) -> Result<(), DevToolsError> {
        let root = match ConfinedRoot::open(&self.signal_dir) {
            Ok(root) => root,
            Err(err) if is_fs_not_found(&err) => return Ok(()),
            Err(err) => return Err(DevToolsError::FsSafe(err)),
        };
        let filename = format!("{}.ready", self.pid);
        match root.remove_file(&filename) {
            Ok(()) => Ok(()),
            Err(err) if is_fs_not_found(&err) => Ok(()),
            Err(err) => Err(DevToolsError::FsSafe(err)),
        }
    }

    /// Consume `<pid>.json` (if present), execute the action under single-flight busy fencing,
    /// and atomically publish `<pid>.done`.
    ///
    /// Returns `Ok(None)` if this handler instance is already executing another action.
    pub async fn handle_signal_once<F, Fut>(
        &self,
        executor: F,
    ) -> Result<Option<DebugResult>, DevToolsError>
    where
        F: FnOnce(DebugRequest, PathBuf) -> Fut,
        Fut: Future<Output = Result<DebugActionOutput, DevToolsError>>,
    {
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(None);
        }
        let _guard = BusyGuard {
            flag: Arc::clone(&self.busy),
        };

        let raw_request = self.take_request_file()?;
        let extracted_id = raw_request.as_deref().and_then(extract_request_id);

        let result = match parse_debug_request(raw_request.as_deref()) {
            Ok(request) => {
                let action_name = request.action.as_str().to_owned();
                let req_id = request.id.clone();
                match executor(request, self.reports_dir.clone()).await {
                    Ok(output) => DebugResult {
                        ok: true,
                        action: action_name,
                        path: Some(output.path),
                        summary: output.summary,
                        error: None,
                        id: req_id,
                    },
                    Err(err) => DebugResult {
                        ok: false,
                        action: action_name,
                        path: None,
                        summary: None,
                        error: Some(err.to_string()),
                        id: req_id,
                    },
                }
            }
            Err(err) => DebugResult {
                ok: false,
                action: "request".to_owned(),
                path: None,
                summary: None,
                error: Some(err.to_string()),
                id: extracted_id,
            },
        };

        private::create_dir_all(&self.signal_dir).map_err(|source| DevToolsError::Io {
            context: "sigusr2.create_signal_dir",
            source,
        })?;
        let mut payload =
            serde_json::to_vec_pretty(&result).map_err(|source| DevToolsError::Json {
                context: "sigusr2.encode_result",
                source,
            })?;
        payload.push(b'\n');
        private::replace_file(&self.done_path(), &payload).map_err(|source| DevToolsError::Io {
            context: "sigusr2.write_done",
            source,
        })?;

        Ok(Some(result))
    }

    /// Wait asynchronously for one OS `SIGUSR2` delivery on Unix platforms.
    ///
    /// Returns [`DevToolsError::UnsupportedPlatform`] on non-Unix platforms.
    #[cfg(unix)]
    pub async fn wait_for_sigusr2(&self) -> Result<(), DevToolsError> {
        let mut stream = tokio::signal::unix::signal(
            tokio::signal::unix::SignalKind::user_defined2(),
        )
        .map_err(|source| DevToolsError::Io {
            context: "sigusr2.register",
            source,
        })?;
        let _received = stream.recv().await;
        Ok(())
    }

    /// Non-Unix fallback: returns [`DevToolsError::UnsupportedPlatform`].
    #[cfg(not(unix))]
    pub async fn wait_for_sigusr2(&self) -> Result<(), DevToolsError> {
        let _pid = self.pid;
        tokio::task::yield_now().await;
        Err(DevToolsError::UnsupportedPlatform {
            capability: "SIGUSR2",
        })
    }

    fn take_request_file(&self) -> Result<Option<String>, DevToolsError> {
        let root = match ConfinedRoot::open(&self.signal_dir) {
            Ok(root) => root,
            Err(err) if is_fs_not_found(&err) => return Ok(None),
            Err(err) => return Err(DevToolsError::FsSafe(err)),
        };
        let filename = format!("{}.json", self.pid);
        let read = match root.read_file_bounded(&filename, MAX_SIGNAL_CONTROL_BYTES) {
            Ok(read) => read,
            Err(err) if is_fs_not_found(&err) => return Ok(None),
            Err(err) => return Err(DevToolsError::FsSafe(err)),
        };
        match root.remove_file(&filename) {
            Ok(()) => {}
            Err(err) if is_fs_not_found(&err) => {}
            Err(err) => return Err(DevToolsError::FsSafe(err)),
        }
        if read.truncated {
            return Err(DevToolsError::BudgetExceeded {
                resource: "debug_request_bytes",
                observed: read.total_size_bytes,
                max: u64::try_from(MAX_SIGNAL_CONTROL_BYTES).unwrap_or(u64::MAX),
            });
        }
        let text = String::from_utf8(read.bytes).map_err(|_| DevToolsError::InvalidConfig {
            field: "debug_request",
            reason: "request file must be valid UTF-8".to_owned(),
        })?;
        Ok(Some(text))
    }
}

fn extract_request_id(raw: &str) -> Option<String> {
    let parsed = serde_json::from_str::<serde_json::Value>(raw).ok()?;
    parsed.get("id")?.as_str().map(str::to_owned)
}
