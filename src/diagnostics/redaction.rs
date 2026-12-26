//! Mandatory pre-egress redaction engine backed by `oms-redaction-kernel`.
//!
//! Combines caller-registered literal secrets and private path prefixes with structural
//! token detection (API keys, bearer headers, secret query/config assignments, and home
//! directory paths), executing all replacements through `oms-redaction-kernel`.

use std::{collections::BTreeMap, fmt};

use oms_redaction_kernel::{LiteralRule, VerifiedMultiLiteralRedactor, redact_multi_whole_exec};

use crate::error::DevToolsError;

/// Default maximum byte length for a single redaction literal.
pub const DEFAULT_MAX_REDACTION_PATTERN_BYTES: usize = 4_096;

/// Hard upper bound on any single redaction literal (`CS-37`).
pub const MAX_REDACTION_PATTERN_BYTES: usize = 16_384;

/// Hard upper bound on total rules compiled per kernel pass (`CS-37`).
pub const MAX_REDACTION_RULES: usize = 2_048;

/// Maximum sequential structural-redaction passes before failing closed (`CS-37`, `CS-55`).
const MAX_REDACTION_PASSES: usize = 32;

/// Minimum `max_pattern_bytes` required to safely split oversized secrets into balanced chunks.
const MIN_CHUNKABLE_PATTERN_BYTES: usize = 32;

/// Default replacement placeholder for redacted secret literals.
pub const REDACTED_SECRET_PLACEHOLDER: &str = "[REDACTED]";

/// Default replacement placeholder for redacted private filesystem paths.
pub const REDACTED_PATH_PLACEHOLDER: &str = "[REDACTED_PATH]";

/// Sensitive environment variable key substrings (matched ASCII case-insensitively).
const SENSITIVE_ENV_MARKERS: &[&str] = &[
    "key",
    "secret",
    "token",
    "pass",
    "auth",
    "credential",
    "api",
    "private",
    "cookie",
    "session",
];

/// Well-known secret token prefixes detected structurally before kernel execution.
const SECRET_TOKEN_PREFIXES: &[&str] = &[
    "sk-ant-",
    "sk-proj-",
    "sk-live-",
    "sk-test-",
    "sk-",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "AIza",
    "xoxb-",
    "xoxp-",
    "xoxa-",
    "xoxs-",
    "AKIA",
    "ASIA",
];

/// Header/assignment keys whose immediately following secret value is scrubbed.
const ASSIGNMENT_KEYS: &[&str] = &[
    "authorization",
    "x-api-key",
    "api-key",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "client_secret",
    "password",
    "passwd",
    "secret",
    "token",
    "cookie",
    "set-cookie",
];

/// Caller-supplied literal secret or private path specification.
#[derive(Clone, PartialEq, Eq)]
pub struct RedactionRuleSpec {
    pattern: Vec<u8>,
    replacement: Vec<u8>,
}

impl RedactionRuleSpec {
    /// Create a literal secret rule replacing `pattern` with `replacement`.
    pub fn new(pattern: impl Into<Vec<u8>>, replacement: impl Into<Vec<u8>>) -> Self {
        Self {
            pattern: pattern.into(),
            replacement: replacement.into(),
        }
    }

    /// Create a literal rule replacing `secret` with `[REDACTED]`.
    pub fn secret(secret: impl AsRef<[u8]>) -> Self {
        Self {
            pattern: secret.as_ref().to_vec(),
            replacement: REDACTED_SECRET_PLACEHOLDER.as_bytes().to_vec(),
        }
    }

    /// Create a literal rule replacing a private path prefix with `[REDACTED_PATH]`.
    pub fn private_path(path: impl AsRef<str>) -> Self {
        Self {
            pattern: path.as_ref().as_bytes().to_vec(),
            replacement: REDACTED_PATH_PLACEHOLDER.as_bytes().to_vec(),
        }
    }
}

impl fmt::Debug for RedactionRuleSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RedactionRuleSpec")
            .field("pattern", &"<REDACTED>")
            .field("pattern_len", &self.pattern.len())
            .field("replacement_len", &self.replacement.len())
            .finish()
    }
}

/// Instance-scoped redactor guaranteeing every output byte passes through `oms-redaction-kernel`.
#[derive(Clone)]
pub struct DiagnosticRedactor {
    explicit_rules: Vec<LiteralRule>,
    compiled: VerifiedMultiLiteralRedactor,
    max_pattern_bytes: usize,
}

impl fmt::Debug for DiagnosticRedactor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DiagnosticRedactor")
            .field("explicit_rule_count", &self.explicit_rules.len())
            .field("max_pattern_bytes", &self.max_pattern_bytes)
            .finish_non_exhaustive()
    }
}

impl DiagnosticRedactor {
    /// Create a redactor with no explicit caller rules (structural token & path detection active).
    pub fn new() -> Result<Self, DevToolsError> {
        Self::with_rules(Vec::new(), DEFAULT_MAX_REDACTION_PATTERN_BYTES)
    }

    /// Create a redactor with explicit secret/path rules and a pattern length cap.
    pub fn with_rules(
        specs: Vec<RedactionRuleSpec>,
        max_pattern_bytes: usize,
    ) -> Result<Self, DevToolsError> {
        if max_pattern_bytes == 0 || max_pattern_bytes > MAX_REDACTION_PATTERN_BYTES {
            return Err(DevToolsError::InvalidConfig {
                field: "max_pattern_bytes",
                reason: format!("must be in 1..={MAX_REDACTION_PATTERN_BYTES}"),
            });
        }
        if specs.len() > MAX_REDACTION_RULES {
            return Err(DevToolsError::BudgetExceeded {
                resource: "redaction_rules",
                observed: u64::try_from(specs.len()).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_REDACTION_RULES).unwrap_or(u64::MAX),
            });
        }
        let mut explicit_rules = Vec::with_capacity(specs.len());
        for spec in specs {
            if spec.pattern.is_empty() {
                return Err(DevToolsError::InvalidConfig {
                    field: "redaction_rule.pattern",
                    reason: "pattern must not be empty".to_owned(),
                });
            }
            if spec.pattern.len() > max_pattern_bytes {
                return Err(DevToolsError::BudgetExceeded {
                    resource: "redaction_pattern_bytes",
                    observed: u64::try_from(spec.pattern.len()).unwrap_or(u64::MAX),
                    max: u64::try_from(max_pattern_bytes).unwrap_or(u64::MAX),
                });
            }
            if !explicit_rules
                .iter()
                .any(|existing: &LiteralRule| existing.pattern == spec.pattern)
            {
                explicit_rules.push(LiteralRule::new(spec.pattern, spec.replacement));
            }
        }
        let compiled =
            VerifiedMultiLiteralRedactor::new(explicit_rules.clone(), max_pattern_bytes)?;
        Ok(Self {
            explicit_rules,
            compiled,
            max_pattern_bytes,
        })
    }

    /// Add one more explicit literal rule to this redactor instance.
    pub fn add_rule(&mut self, spec: RedactionRuleSpec) -> Result<(), DevToolsError> {
        if spec.pattern.is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "redaction_rule.pattern",
                reason: "pattern must not be empty".to_owned(),
            });
        }
        if spec.pattern.len() > self.max_pattern_bytes {
            return Err(DevToolsError::BudgetExceeded {
                resource: "redaction_pattern_bytes",
                observed: u64::try_from(spec.pattern.len()).unwrap_or(u64::MAX),
                max: u64::try_from(self.max_pattern_bytes).unwrap_or(u64::MAX),
            });
        }
        if self
            .explicit_rules
            .iter()
            .any(|existing| existing.pattern == spec.pattern)
        {
            return Ok(());
        }
        let next_count = self.explicit_rules.len().saturating_add(1);
        if next_count > MAX_REDACTION_RULES {
            return Err(DevToolsError::BudgetExceeded {
                resource: "redaction_rules",
                observed: u64::try_from(next_count).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_REDACTION_RULES).unwrap_or(u64::MAX),
            });
        }
        let mut updated = self.explicit_rules.clone();
        updated.push(LiteralRule::new(spec.pattern, spec.replacement));
        let compiled = VerifiedMultiLiteralRedactor::new(updated.clone(), self.max_pattern_bytes)?;
        self.explicit_rules = updated;
        self.compiled = compiled;
        Ok(())
    }

    /// Number of explicitly registered literal rules.
    pub fn explicit_rule_count(&self) -> usize {
        self.explicit_rules.len()
    }

    /// Pass every byte of `input` through `oms-redaction-kernel`, scrubbing both explicit
    /// literal rules and structurally detected credentials/private paths across bounded
    /// passes. Fails closed rather than ever returning with detected secrets left unscrubbed.
    pub fn redact_bytes(&self, input: &[u8]) -> Result<Vec<u8>, DevToolsError> {
        // Pass 0: always execute all caller-registered explicit literal rules first.
        let mut current = self.compiled.redact_bytes(input);

        for _pass in 0..MAX_REDACTION_PASSES {
            let discovered = discover_structural_rules(&current, self.max_pattern_bytes)?;
            if discovered.rules.is_empty() {
                return Ok(current);
            }
            let next = redact_multi_whole_exec(&discovered.rules, &current)?;
            if next == current {
                return Err(DevToolsError::BudgetExceeded {
                    resource: "redaction_rules",
                    observed: u64::try_from(discovered.rules.len()).unwrap_or(u64::MAX),
                    max: u64::try_from(MAX_REDACTION_RULES).unwrap_or(u64::MAX),
                });
            }
            if !discovered.more_remaining {
                return Ok(next);
            }
            current = next;
        }

        // Fail closed if secrets remain after `MAX_REDACTION_PASSES` passes.
        let remaining = discover_structural_rules(&current, self.max_pattern_bytes)?;
        if !remaining.rules.is_empty() {
            return Err(DevToolsError::BudgetExceeded {
                resource: "redaction_passes",
                observed: u64::try_from(MAX_REDACTION_PASSES).unwrap_or(u64::MAX),
                max: u64::try_from(MAX_REDACTION_PASSES).unwrap_or(u64::MAX),
            });
        }
        Ok(current)
    }

    /// Pass a UTF-8 string through `oms-redaction-kernel`.
    pub fn redact_text(&self, input: &str) -> Result<String, DevToolsError> {
        let bytes = self.redact_bytes(input.as_bytes())?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Sanitize an environment map by masking sensitive variable names and passing every
    /// remaining value through `oms-redaction-kernel`.
    pub fn sanitize_env(
        &self,
        env: &BTreeMap<String, String>,
    ) -> Result<BTreeMap<String, String>, DevToolsError> {
        let mut out = BTreeMap::new();
        for (key, value) in env {
            let redacted = if is_sensitive_env_key(key) {
                REDACTED_SECRET_PLACEHOLDER.to_owned()
            } else {
                self.redact_text(value)?
            };
            out.insert(key.clone(), redacted);
        }
        Ok(out)
    }
}

/// Returns `true` if an environment variable name indicates a secret or credential.
pub fn is_sensitive_env_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    SENSITIVE_ENV_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

struct DiscoveredRules {
    rules: Vec<LiteralRule>,
    more_remaining: bool,
}

/// Scan `input` for PEM private keys, embedded URL credentials, well-known secret tokens,
/// JWTs, auth headers, secret key-value assignments, and private user home paths, returning
/// bounded `LiteralRule`s whose patterns are exact byte subslices of `input`.
fn discover_structural_rules(
    input: &[u8],
    max_pattern_bytes: usize,
) -> Result<DiscoveredRules, DevToolsError> {
    let mut discovered = DiscoveredRules {
        rules: Vec::new(),
        more_remaining: false,
    };

    // Scan raw bytes directly for PEM blocks and URL userinfo so embedded invalid UTF-8 bytes
    // never produce synthetic U+FFFD patterns that fail to match `input`.
    collect_pem_private_keys_bytes(input, max_pattern_bytes, &mut discovered)?;
    collect_url_credentials_bytes(input, max_pattern_bytes, &mut discovered)?;

    for chunk in input.utf8_chunks() {
        let text = chunk.valid();
        if text.is_empty() {
            continue;
        }
        collect_prefixed_tokens(text, max_pattern_bytes, &mut discovered)?;
        collect_jwt_tokens(text, max_pattern_bytes, &mut discovered)?;
        collect_bearer_tokens(text, max_pattern_bytes, &mut discovered)?;
        collect_assignment_secrets(text, max_pattern_bytes, &mut discovered)?;
        collect_private_home_paths(text, max_pattern_bytes, &mut discovered)?;
    }

    Ok(discovered)
}

fn push_unique_rule(
    discovered: &mut DiscoveredRules,
    candidate: &str,
    replacement: &[u8],
    max_pattern_bytes: usize,
) -> Result<(), DevToolsError> {
    push_unique_bytes(
        discovered,
        candidate.as_bytes(),
        replacement,
        max_pattern_bytes,
    )
}

fn push_unique_bytes(
    discovered: &mut DiscoveredRules,
    bytes: &[u8],
    replacement: &[u8],
    max_pattern_bytes: usize,
) -> Result<(), DevToolsError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if bytes.len() <= max_pattern_bytes {
        push_single_chunk(discovered, bytes, replacement);
        return Ok(());
    }
    if max_pattern_bytes < MIN_CHUNKABLE_PATTERN_BYTES {
        return Err(DevToolsError::BudgetExceeded {
            resource: "redaction_pattern_bytes",
            observed: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            max: u64::try_from(max_pattern_bytes).unwrap_or(u64::MAX),
        });
    }
    // Split oversized secrets (e.g. 8192-bit RSA PEM private keys) into balanced chunks
    // so every chunk is in `[max_pattern_bytes/2, max_pattern_bytes]` and every byte passes
    // through `oms-redaction-kernel`.
    let chunk_count = bytes.len().div_ceil(max_pattern_bytes);
    let base_len = bytes.len() / chunk_count;
    let extra = bytes.len() % chunk_count;
    let mut offset = 0usize;
    for idx in 0..chunk_count {
        let len = base_len.saturating_add(usize::from(idx < extra));
        let end = offset.saturating_add(len);
        if let Some(chunk) = bytes.get(offset..end) {
            push_single_chunk(discovered, chunk, replacement);
        }
        offset = end;
    }
    Ok(())
}

fn push_single_chunk(discovered: &mut DiscoveredRules, bytes: &[u8], replacement: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if discovered
        .rules
        .iter()
        .any(|existing| existing.pattern == bytes)
    {
        return;
    }
    if discovered.rules.len() >= MAX_REDACTION_RULES {
        discovered.more_remaining = true;
        return;
    }
    discovered
        .rules
        .push(LiteralRule::new(bytes.to_vec(), replacement.to_vec()));
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|win| win == needle)
}

fn collect_pem_private_keys_bytes(
    input: &[u8],
    max_pattern_bytes: usize,
    discovered: &mut DiscoveredRules,
) -> Result<(), DevToolsError> {
    const BEGIN_PREFIX: &[u8] = b"-----BEGIN ";
    const PRIVATE_KEY_MARKER: &[u8] = b"PRIVATE KEY-----";
    const END_PREFIX: &[u8] = b"-----END ";

    let mut cursor = 0usize;
    while let Some(slice) = input.get(cursor..) {
        let Some(rel_begin) = find_bytes(slice, BEGIN_PREFIX) else {
            break;
        };
        let start = cursor.saturating_add(rel_begin);
        let after_begin = start.saturating_add(BEGIN_PREFIX.len());
        let Some(header_slice) = input.get(after_begin..) else {
            break;
        };
        let Some(rel_marker) = find_bytes(header_slice, PRIVATE_KEY_MARKER) else {
            cursor = after_begin;
            continue;
        };
        // Header label must stay on a single short line (<= 64 bytes, no newlines).
        let label = header_slice.get(..rel_marker).unwrap_or(&[]);
        if label.len() > 64 || label.contains(&b'\n') || label.contains(&b'\r') {
            cursor = after_begin;
            continue;
        }
        let body_start = after_begin
            .saturating_add(rel_marker)
            .saturating_add(PRIVATE_KEY_MARKER.len());
        let mut expected_end =
            Vec::with_capacity(END_PREFIX.len() + label.len() + PRIVATE_KEY_MARKER.len());
        expected_end.extend_from_slice(END_PREFIX);
        expected_end.extend_from_slice(label);
        expected_end.extend_from_slice(PRIVATE_KEY_MARKER);

        let end = input
            .get(body_start..)
            .and_then(|rest| find_bytes(rest, &expected_end))
            .map_or(input.len(), |rel_end| {
                body_start
                    .saturating_add(rel_end)
                    .saturating_add(expected_end.len())
            });
        if let Some(block) = input.get(start..end) {
            push_unique_bytes(
                discovered,
                block,
                REDACTED_SECRET_PLACEHOLDER.as_bytes(),
                max_pattern_bytes,
            )?;
        }
        cursor = end.max(body_start);
    }
    Ok(())
}

fn is_url_authority_stop(byte: u8) -> bool {
    byte.is_ascii_whitespace()
        || byte < 0x20
        || byte == 0x7F
        || matches!(
            byte,
            b'/' | b'?' | b'#' | b'"' | b'\'' | b'<' | b'>' | b')' | b']' | b'}' | b'\\'
        )
}

fn has_valid_uri_scheme_before_bytes(bytes: &[u8], sep_start: usize) -> bool {
    let mut start = sep_start;
    while start > 0 {
        let prev = bytes.get(start.saturating_sub(1)).copied().unwrap_or(0);
        if prev.is_ascii_alphanumeric() || matches!(prev, b'+' | b'-' | b'.') {
            start = start.saturating_sub(1);
        } else {
            break;
        }
    }
    start < sep_start && bytes.get(start).is_some_and(u8::is_ascii_alphabetic)
}

fn collect_url_credentials_bytes(
    bytes: &[u8],
    max_pattern_bytes: usize,
    discovered: &mut DiscoveredRules,
) -> Result<(), DevToolsError> {
    let mut cursor = 0usize;
    while let Some(slice) = bytes.get(cursor..) {
        let Some(rel) = find_bytes(slice, b"://") else {
            break;
        };
        let sep_start = cursor.saturating_add(rel);
        let auth_start = sep_start.saturating_add(3);
        if !has_valid_uri_scheme_before_bytes(bytes, sep_start) {
            cursor = auth_start;
            continue;
        }
        let mut auth_end = auth_start;
        while let Some(&byte) = bytes.get(auth_end) {
            if is_url_authority_stop(byte) {
                break;
            }
            auth_end = auth_end.saturating_add(1);
        }
        if let Some(authority) = bytes.get(auth_start..auth_end) {
            if let Some(at_rel) = authority.iter().rposition(|&byte| byte == b'@') {
                if let Some(userinfo) = authority.get(..at_rel) {
                    if let Some(colon_rel) = userinfo.iter().position(|&byte| byte == b':') {
                        let pass = userinfo.get(colon_rel.saturating_add(1)..).unwrap_or(&[]);
                        if !pass.is_empty() && pass != REDACTED_SECRET_PLACEHOLDER.as_bytes() {
                            let mut pattern = Vec::with_capacity(pass.len().saturating_add(2));
                            pattern.push(b':');
                            pattern.extend_from_slice(pass);
                            pattern.push(b'@');
                            let replacement = format!(":{REDACTED_SECRET_PLACEHOLDER}@");
                            push_unique_bytes(
                                discovered,
                                &pattern,
                                replacement.as_bytes(),
                                max_pattern_bytes,
                            )?;
                        }
                    }
                }
            }
        }
        cursor = auth_end.max(auth_start);
    }
    Ok(())
}

fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'+' | b'/' | b'=' | b'~')
}

fn ends_with_ansi_csi(bytes: &[u8], offset: usize) -> bool {
    if offset < 3 {
        return false;
    }
    let Some(&final_byte) = bytes.get(offset.saturating_sub(1)) else {
        return false;
    };
    if !(0x40..=0x7E).contains(&final_byte) {
        return false;
    }
    let mut idx = offset.saturating_sub(2);
    let floor = offset.saturating_sub(64).max(1);
    loop {
        let Some(&byte) = bytes.get(idx) else {
            return false;
        };
        if byte == b'[' {
            return bytes.get(idx.saturating_sub(1)) == Some(&0x1B);
        }
        if !(0x20..=0x3F).contains(&byte) || idx <= floor {
            return false;
        }
        idx = idx.saturating_sub(1);
    }
}

fn is_token_boundary_before(text: &str, offset: usize) -> bool {
    if offset == 0 || ends_with_ansi_csi(text.as_bytes(), offset) {
        return true;
    }
    text.as_bytes()
        .get(offset.saturating_sub(1))
        .is_none_or(|byte| !byte.is_ascii_alphanumeric() && *byte != b'_')
}

fn scan_token_end(text: &str, start: usize) -> usize {
    let bytes = text.as_bytes();
    let mut end = start;
    while let Some(&byte) = bytes.get(end) {
        if !is_token_byte(byte) {
            break;
        }
        end = end.saturating_add(1);
    }
    end
}

fn collect_prefixed_tokens(
    text: &str,
    max_pattern_bytes: usize,
    discovered: &mut DiscoveredRules,
) -> Result<(), DevToolsError> {
    for prefix in SECRET_TOKEN_PREFIXES {
        let mut cursor = 0usize;
        while let Some(slice) = text.get(cursor..) {
            let Some(rel) = slice.find(prefix) else {
                break;
            };
            let start = cursor.saturating_add(rel);
            let after_prefix = start.saturating_add(prefix.len());
            if is_token_boundary_before(text, start) {
                let end = scan_token_end(text, after_prefix);
                let token_len = end.saturating_sub(start);
                if token_len >= prefix.len().saturating_add(8) {
                    if let Some(token) = text.get(start..end) {
                        push_unique_rule(
                            discovered,
                            token,
                            REDACTED_SECRET_PLACEHOLDER.as_bytes(),
                            max_pattern_bytes,
                        )?;
                    }
                }
                cursor = end.max(after_prefix);
            } else {
                cursor = after_prefix;
            }
        }
    }
    Ok(())
}

fn collect_jwt_tokens(
    text: &str,
    max_pattern_bytes: usize,
    discovered: &mut DiscoveredRules,
) -> Result<(), DevToolsError> {
    let mut cursor = 0usize;
    while let Some(slice) = text.get(cursor..) {
        let Some(rel) = slice.find("eyJ") else {
            break;
        };
        let start = cursor.saturating_add(rel);
        let after_prefix = start.saturating_add(3);
        if is_token_boundary_before(text, start) {
            let end = scan_token_end(text, after_prefix);
            if end.saturating_sub(start) >= 20 {
                if let Some(token) = text.get(start..end) {
                    if token.bytes().filter(|&byte| byte == b'.').count() >= 2 {
                        push_unique_rule(
                            discovered,
                            token,
                            REDACTED_SECRET_PLACEHOLDER.as_bytes(),
                            max_pattern_bytes,
                        )?;
                    }
                }
            }
            cursor = end.max(after_prefix);
        } else {
            cursor = after_prefix;
        }
    }
    Ok(())
}

fn collect_bearer_tokens(
    text: &str,
    max_pattern_bytes: usize,
    discovered: &mut DiscoveredRules,
) -> Result<(), DevToolsError> {
    let lower = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    for scheme in ["bearer", "basic"] {
        let mut cursor = 0usize;
        while let Some(slice) = lower.get(cursor..) {
            let Some(rel) = slice.find(scheme) else {
                break;
            };
            let scheme_start = cursor.saturating_add(rel);
            let after_scheme = scheme_start.saturating_add(scheme.len());
            if !is_token_boundary_before(text, scheme_start)
                || !matches!(bytes.get(after_scheme), Some(b' ' | b'\t'))
            {
                cursor = after_scheme;
                continue;
            }
            let mut val_start = after_scheme;
            while matches!(bytes.get(val_start), Some(b' ' | b'\t')) {
                val_start = val_start.saturating_add(1);
            }
            let val_end = scan_token_end(text, val_start);
            if val_end.saturating_sub(val_start) >= 8 {
                if let Some(secret) = text.get(val_start..val_end) {
                    push_unique_rule(
                        discovered,
                        secret,
                        REDACTED_SECRET_PLACEHOLDER.as_bytes(),
                        max_pattern_bytes,
                    )?;
                }
            }
            cursor = val_end.max(after_scheme);
        }
    }
    Ok(())
}

fn is_key_boundary_before(text: &str, offset: usize) -> bool {
    if offset == 0 || ends_with_ansi_csi(text.as_bytes(), offset) {
        return true;
    }
    text.as_bytes()
        .get(offset.saturating_sub(1))
        .is_none_or(|byte| !byte.is_ascii_alphanumeric())
}

fn scan_assignment_value_end(
    bytes: &[u8],
    start: usize,
    quote: Option<u8>,
    escaped_quote: bool,
) -> usize {
    let mut end = start;
    if let Some(closing) = quote {
        while let Some(&byte) = bytes.get(end) {
            if byte < 0x20 || byte == 0x7F {
                break;
            }
            if escaped_quote && byte == b'\\' && bytes.get(end.saturating_add(1)) == Some(&closing)
            {
                break;
            }
            if !escaped_quote && byte == closing {
                break;
            }
            end = end.saturating_add(1);
        }
    } else {
        while let Some(&byte) = bytes.get(end) {
            if byte <= 0x20
                || byte >= 0x7F
                || matches!(
                    byte,
                    b'"' | b'\'' | b',' | b';' | b'&' | b')' | b']' | b'}' | b'<' | b'>' | b'\\'
                )
            {
                break;
            }
            end = end.saturating_add(1);
        }
    }
    end
}

fn is_benign_kv_literal(secret: &str) -> bool {
    secret == REDACTED_SECRET_PLACEHOLDER
        || secret == REDACTED_PATH_PLACEHOLDER
        || matches!(
            secret.to_ascii_lowercase().as_str(),
            "null" | "true" | "false" | "none" | "undefined"
        )
}

fn collect_assignment_secrets(
    text: &str,
    max_pattern_bytes: usize,
    discovered: &mut DiscoveredRules,
) -> Result<(), DevToolsError> {
    let lower = text.to_ascii_lowercase();
    let bytes = text.as_bytes();
    for key in ASSIGNMENT_KEYS {
        let is_auth_header = *key == "authorization";
        let mut cursor = 0usize;
        while let Some(slice) = lower.get(cursor..) {
            let Some(rel) = slice.find(key) else {
                break;
            };
            let key_start = cursor.saturating_add(rel);
            let after_key = key_start.saturating_add(key.len());
            if !is_key_boundary_before(text, key_start) {
                cursor = after_key;
                continue;
            }
            let mut delim_pos = after_key;
            while matches!(
                bytes.get(delim_pos),
                Some(b' ' | b'\t' | b'"' | b'\'' | b'\\')
            ) {
                delim_pos = delim_pos.saturating_add(1);
            }
            if !matches!(bytes.get(delim_pos), Some(b':' | b'=')) {
                cursor = after_key;
                continue;
            }
            let mut val_start = delim_pos.saturating_add(1);
            while matches!(bytes.get(val_start), Some(b' ' | b'\t')) {
                val_start = val_start.saturating_add(1);
            }
            let (quote, escaped_quote) = if bytes.get(val_start) == Some(&b'\\')
                && matches!(bytes.get(val_start.saturating_add(1)), Some(b'"' | b'\''))
            {
                let quote_byte = bytes.get(val_start.saturating_add(1)).copied();
                val_start = val_start.saturating_add(2);
                (quote_byte, true)
            } else if matches!(bytes.get(val_start), Some(b'"' | b'\'')) {
                let quote_byte = bytes.get(val_start).copied();
                val_start = val_start.saturating_add(1);
                (quote_byte, false)
            } else {
                (None, false)
            };
            // Skip explicit scheme words handled by `collect_bearer_tokens`.
            if lower.get(val_start..).is_some_and(|rest| {
                rest.starts_with("bearer ")
                    || rest.starts_with("bearer\t")
                    || rest.starts_with("basic ")
                    || rest.starts_with("basic\t")
            }) {
                cursor = val_start.saturating_add(5);
                continue;
            }
            // Support `Authorization: Token <secret>`.
            if is_auth_header
                && lower
                    .get(val_start..)
                    .is_some_and(|rest| rest.starts_with("token ") || rest.starts_with("token\t"))
            {
                val_start = val_start.saturating_add(5);
                while matches!(bytes.get(val_start), Some(b' ' | b'\t')) {
                    val_start = val_start.saturating_add(1);
                }
            }
            let val_end = scan_assignment_value_end(bytes, val_start, quote, escaped_quote);
            if val_end.saturating_sub(val_start) >= 6 {
                if let Some(secret) = text.get(val_start..val_end) {
                    if !is_benign_kv_literal(secret) {
                        push_unique_rule(
                            discovered,
                            secret,
                            REDACTED_SECRET_PLACEHOLDER.as_bytes(),
                            max_pattern_bytes,
                        )?;
                    }
                }
            }
            cursor = val_end.max(after_key);
        }
    }
    Ok(())
}

fn is_path_user_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.')
}

fn collect_private_home_paths(
    text: &str,
    max_pattern_bytes: usize,
    discovered: &mut DiscoveredRules,
) -> Result<(), DevToolsError> {
    for prefix in ["/home/", "/Users/", "C:\\Users\\", "c:\\users\\"] {
        let mut cursor = 0usize;
        while let Some(slice) = text.get(cursor..) {
            let Some(rel) = slice.find(prefix) else {
                break;
            };
            let start = cursor.saturating_add(rel);
            let user_start = start.saturating_add(prefix.len());
            let bytes = text.as_bytes();
            let mut user_end = user_start;
            while let Some(&byte) = bytes.get(user_end) {
                if !is_path_user_byte(byte) {
                    break;
                }
                user_end = user_end.saturating_add(1);
            }
            if user_end > user_start {
                if let Some(home_prefix) = text.get(start..user_end) {
                    push_unique_rule(
                        discovered,
                        home_prefix,
                        REDACTED_PATH_PLACEHOLDER.as_bytes(),
                        max_pattern_bytes,
                    )?;
                }
            }
            cursor = user_end.max(user_start);
        }
    }
    Ok(())
}
