//! Checked and lossless numeric conversion helpers avoiding unchecked `as` casts.

use crate::error::DevToolsError;

/// Convert a `u64` into an `f64` using lossless 32-bit half decomposition.
pub(crate) fn u64_to_f64(value: u64) -> f64 {
    let high = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    let low = u32::try_from(value & 0xffff_ffff).unwrap_or(u32::MAX);
    f64::from(high).mul_add(4_294_967_296.0, f64::from(low))
}

/// Convert a `usize` into an `f64` via [`u64_to_f64`].
pub(crate) fn usize_to_f64(value: usize) -> f64 {
    u64_to_f64(u64::try_from(value).unwrap_or(u64::MAX))
}

/// Convert a `usize` to `u32`, returning [`DevToolsError::NumericOverflow`] on overflow.
pub(crate) fn usize_to_u32(value: usize, context: &'static str) -> Result<u32, DevToolsError> {
    u32::try_from(value).map_err(|_| DevToolsError::NumericOverflow { context })
}

/// Convert a `u32` to `usize`, returning [`DevToolsError::NumericOverflow`] on narrow platforms.
pub(crate) fn u32_to_usize(value: u32, context: &'static str) -> Result<usize, DevToolsError> {
    usize::try_from(value).map_err(|_| DevToolsError::NumericOverflow { context })
}

/// Convert a `usize` to `u64` saturating at `u64::MAX` for error reporting.
pub(crate) fn usize_to_u64_sat(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
