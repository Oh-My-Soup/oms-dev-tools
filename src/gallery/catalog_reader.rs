//! Streaming O(1)-state bounded JSON reader (`CS-37`) for [`crate::gallery::GalleryCatalog`].
//!
//! Guards `serde_json::Deserializer::from_reader` against unbounded `Deserializer::scratch`
//! allocations (such as multi-MiB escaped strings, unknown object keys, giant number literals,
//! deeply nested containers, or huge whitespace padding) BEFORE `DeserializeSeed` visitors run.

use std::{cell::RefCell, io};

use crate::{
    error::DevToolsError,
    gallery::{catalog::GalleryCatalogLimits, catalog_json::budget_exceeded},
};

/// Maximum byte length permitted for any single JSON number literal.
pub(crate) const MAX_JSON_NUMBER_BYTES: usize = 256;

/// Maximum consecutive JSON whitespace bytes permitted before failing closed.
const MAX_JSON_WHITESPACE_RUN: usize = 4_096;

/// Maximum bytes pulled from the underlying reader per `io::Read::read` call.
const MAX_READ_STEP: usize = 1_024;

#[derive(Clone, Copy)]
enum LexerState {
    Normal,
    String,
    StringEscape,
    UnicodeHex { remaining: u8, code_unit: u16 },
}

/// Bounded streaming `io::Read` wrapper enforcing O(1)-memory lexical caps derived from
/// [`GalleryCatalogLimits`] before `serde_json` buffers tokens into its internal scratch space.
pub(crate) struct BoundedJsonRead<'err, R> {
    inner: R,
    captured_error: &'err RefCell<Option<DevToolsError>>,
    state: LexerState,
    depth: usize,
    max_depth: usize,
    string_decoded: usize,
    max_string_decoded: usize,
    string_raw: usize,
    max_string_raw: usize,
    number_bytes: usize,
    whitespace_run: usize,
    total_bytes: usize,
    max_total_bytes: usize,
    aborted: bool,
}

impl<'err, R> BoundedJsonRead<'err, R> {
    pub(crate) fn new(
        inner: R,
        limits: GalleryCatalogLimits,
        captured_error: &'err RefCell<Option<DevToolsError>>,
    ) -> Self {
        let max_string_decoded = limits.max_fixture_bytes.saturating_add(1_024);
        let max_string_raw = max_string_decoded.saturating_mul(6).saturating_add(2);
        let max_depth = limits.max_args_depth.saturating_add(8);
        let max_total_bytes = compute_max_total_json_bytes(limits);
        Self {
            inner,
            captured_error,
            state: LexerState::Normal,
            depth: 0,
            max_depth,
            string_decoded: 0,
            max_string_decoded,
            string_raw: 0,
            max_string_raw,
            number_bytes: 0,
            whitespace_run: 0,
            total_bytes: 0,
            max_total_bytes,
            aborted: false,
        }
    }

    fn inspect_byte(&mut self, byte: u8) -> Result<(), DevToolsError> {
        self.total_bytes = self.total_bytes.saturating_add(1);
        if self.total_bytes > self.max_total_bytes {
            return Err(budget_exceeded(
                "gallery_json_bytes",
                self.total_bytes,
                self.max_total_bytes,
            ));
        }

        match self.state {
            LexerState::String => self.step_string(byte),
            LexerState::StringEscape => self.step_string_escape(byte),
            LexerState::UnicodeHex {
                remaining,
                code_unit,
            } => self.step_unicode_hex(byte, remaining, code_unit),
            LexerState::Normal => self.step_normal(byte),
        }
    }

    fn check_string_bounds(&self) -> Result<(), DevToolsError> {
        if self.string_decoded > self.max_string_decoded {
            return Err(budget_exceeded(
                "gallery_json_string_bytes",
                self.string_decoded,
                self.max_string_decoded,
            ));
        }
        if self.string_raw > self.max_string_raw {
            return Err(budget_exceeded(
                "gallery_json_string_bytes",
                self.string_raw,
                self.max_string_raw,
            ));
        }
        Ok(())
    }

    fn step_string(&mut self, byte: u8) -> Result<(), DevToolsError> {
        self.string_raw = self.string_raw.saturating_add(1);
        match byte {
            b'"' => {
                self.state = LexerState::Normal;
                self.string_raw = 0;
                self.string_decoded = 0;
                Ok(())
            }
            b'\\' => {
                self.state = LexerState::StringEscape;
                self.check_string_bounds()
            }
            _ => {
                self.string_decoded = self.string_decoded.saturating_add(1);
                self.check_string_bounds()
            }
        }
    }

    fn step_string_escape(&mut self, byte: u8) -> Result<(), DevToolsError> {
        self.string_raw = self.string_raw.saturating_add(1);
        if byte == b'u' {
            self.state = LexerState::UnicodeHex {
                remaining: 4,
                code_unit: 0,
            };
        } else {
            self.string_decoded = self.string_decoded.saturating_add(1);
            self.state = LexerState::String;
        }
        self.check_string_bounds()
    }

    fn step_unicode_hex(
        &mut self,
        byte: u8,
        remaining: u8,
        code_unit: u16,
    ) -> Result<(), DevToolsError> {
        self.string_raw = self.string_raw.saturating_add(1);
        let nibble = hex_nibble(byte);
        let next_unit = code_unit.wrapping_shl(4) | u16::from(nibble.unwrap_or(0));
        if remaining <= 1 || nibble.is_none() {
            // Exact UTF-8 byte length of a UTF-16 code unit:
            // ASCII (<= 0x007F) = 1, 0x0080..=0x07FF = 2, surrogate halves (0xD800..=0xDFFF)
            // contribute 2 each (2 + 2 = 4 for a surrogate pair), remaining BMP = 3.
            let decoded_add = if next_unit <= 0x007F {
                1
            } else if next_unit <= 0x07FF || (0xD800..=0xDFFF).contains(&next_unit) {
                2
            } else {
                3
            };
            self.string_decoded = self.string_decoded.saturating_add(decoded_add);
            self.state = LexerState::String;
        } else {
            self.state = LexerState::UnicodeHex {
                remaining: remaining.saturating_sub(1),
                code_unit: next_unit,
            };
        }
        self.check_string_bounds()
    }

    fn step_normal(&mut self, byte: u8) -> Result<(), DevToolsError> {
        if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
            self.number_bytes = 0;
            self.whitespace_run = self.whitespace_run.saturating_add(1);
            if self.whitespace_run > MAX_JSON_WHITESPACE_RUN {
                return Err(budget_exceeded(
                    "gallery_json_bytes",
                    self.whitespace_run,
                    MAX_JSON_WHITESPACE_RUN,
                ));
            }
            return Ok(());
        }

        self.whitespace_run = 0;
        match byte {
            b'"' => {
                self.number_bytes = 0;
                self.string_raw = 1;
                self.string_decoded = 0;
                self.state = LexerState::String;
                Ok(())
            }
            b'{' | b'[' => {
                self.number_bytes = 0;
                self.depth = self.depth.saturating_add(1);
                if self.depth > self.max_depth {
                    return Err(budget_exceeded(
                        "gallery_fixture_args_depth",
                        self.depth,
                        self.max_depth,
                    ));
                }
                Ok(())
            }
            b'}' | b']' => {
                self.number_bytes = 0;
                self.depth = self.depth.saturating_sub(1);
                Ok(())
            }
            b'-' | b'0'..=b'9' => {
                self.number_bytes = self.number_bytes.saturating_add(1);
                if self.number_bytes > MAX_JSON_NUMBER_BYTES {
                    return Err(budget_exceeded(
                        "gallery_json_number_bytes",
                        self.number_bytes,
                        MAX_JSON_NUMBER_BYTES,
                    ));
                }
                Ok(())
            }
            b'.' | b'e' | b'E' | b'+' if self.number_bytes > 0 => {
                self.number_bytes = self.number_bytes.saturating_add(1);
                if self.number_bytes > MAX_JSON_NUMBER_BYTES {
                    return Err(budget_exceeded(
                        "gallery_json_number_bytes",
                        self.number_bytes,
                        MAX_JSON_NUMBER_BYTES,
                    ));
                }
                Ok(())
            }
            _ => {
                self.number_bytes = 0;
                Ok(())
            }
        }
    }
}

impl<R: io::Read> io::Read for BoundedJsonRead<'_, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.aborted {
            return Err(io::Error::other("gallery JSON stream budget exceeded"));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let step = buf.len().min(MAX_READ_STEP);
        let Some(slice) = buf.get_mut(..step) else {
            return Ok(0);
        };
        let count = self.inner.read(slice)?;
        let Some(read_bytes) = slice.get(..count) else {
            return Ok(0);
        };
        for &byte in read_bytes {
            if let Err(err) = self.inspect_byte(byte) {
                self.aborted = true;
                let message = err.to_string();
                let mut slot = self.captured_error.borrow_mut();
                if slot.is_none() {
                    *slot = Some(err);
                }
                return Err(io::Error::other(message));
            }
        }
        Ok(count)
    }
}

const fn compute_max_total_json_bytes(limits: GalleryCatalogLimits) -> usize {
    let payload_escaped = limits.max_catalog_bytes.saturating_mul(6);
    let fixture_overhead = limits.max_fixtures.saturating_mul(256);
    let variant_overhead = limits.max_catalog_variants.saturating_mul(128);
    let line_overhead = limits.max_catalog_lines.saturating_mul(16);
    payload_escaped
        .saturating_add(fixture_overhead)
        .saturating_add(variant_overhead)
        .saturating_add(line_overhead)
        .saturating_add(4_096)
}

const fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
