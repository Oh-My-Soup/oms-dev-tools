//! Typed error surface for `oms-dev-tools`.

use oms_contracts::ContractError;
use oms_platform_fs_safe::FsSafeError;
use oms_redaction_kernel::RedactionKernelError;
use oms_sdk::SdkError;
use thiserror::Error;

/// Unified error type returned by all public APIs in `oms-dev-tools`.
#[derive(Debug, Error)]
pub enum DevToolsError {
    /// A caller-supplied configuration value or parameter was out of range or malformed.
    #[error("invalid configuration for `{field}`: {reason}")]
    InvalidConfig { field: &'static str, reason: String },

    /// A configured resource budget or pre-allocation cap was exceeded.
    #[error("budget exceeded for `{resource}`: observed {observed}, max {max}")]
    BudgetExceeded {
        resource: &'static str,
        observed: u64,
        max: u64,
    },

    /// A checked numeric operation overflowed its integer representation.
    #[error("numeric overflow while computing `{context}`")]
    NumericOverflow { context: &'static str },

    /// Underlying `oms-contracts` validation failure.
    #[error(transparent)]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` provider or runtime failure.
    #[error(transparent)]
    Sdk(#[from] SdkError),

    /// Underlying `oms-redaction-kernel` rule compilation or execution failure.
    #[error("redaction kernel error: {0:?}")]
    Redaction(RedactionKernelError),

    /// Confined filesystem access failed.
    #[error(transparent)]
    FsSafe(#[from] FsSafeError),

    /// Standard I/O error during archive encoding, snapshot serialization, or confined writes.
    #[error("i/o error during `{context}`: {source}")]
    Io {
        context: &'static str,
        #[source]
        source: std::io::Error,
    },

    /// JSON serialization or deserialization error.
    #[error("json error during `{context}`: {source}")]
    Json {
        context: &'static str,
        #[source]
        source: serde_json::Error,
    },

    /// A persisted snapshot failed magic, version, integrity, or structural validation.
    #[error("corrupt or incompatible snapshot: {0}")]
    Snapshot(String),

    /// A requested archive or file entry path violated lexical confinement rules.
    #[error("invalid confined entry path `{path}`: {reason}")]
    InvalidEntryPath { path: String, reason: String },

    /// An unknown tool, fixture, or surface identifier was requested.
    #[error("unknown {kind} `{name}`")]
    UnknownIdentifier { kind: &'static str, name: String },

    /// A benchmark request or smoke check exceeded its configured deadline.
    #[error("operation `{operation}` timed out after {timeout_ms} ms")]
    Timeout {
        operation: &'static str,
        timeout_ms: u64,
    },

    /// An operation is already running on this instance-scoped handler.
    #[error("handler is busy running `{action}`")]
    HandlerBusy { action: String },

    /// An OS-specific capability (such as Unix `SIGUSR2`) is unavailable on this platform.
    #[error("platform does not support `{capability}`")]
    UnsupportedPlatform { capability: &'static str },
}

impl From<RedactionKernelError> for DevToolsError {
    fn from(error: RedactionKernelError) -> Self {
        Self::Redaction(error)
    }
}
