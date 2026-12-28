//! Deterministic offline snapshot rendering for [`GalleryCatalog`].
//!
//! Renders incrementally using a streaming terminal-control sanitizer that strips ANSI escape
//! sequences, control bytes, and bidirectional overrides **before** applying column truncation
//! without copying full fixture payloads.

use std::{io, sync::Arc};

use oms_contracts::ContentDigest;
use oms_sdk::{Clock, SystemClock, is_bidi_control};
use serde::{Deserialize, Serialize};

use crate::{
    error::DevToolsError,
    gallery::catalog::{
        GALLERY_STATES, GALLERY_SURFACES, GalleryCatalog, GalleryFixture, GalleryState,
        GallerySurface,
    },
};

/// Minimum rendered gallery width in columns.
pub const MIN_GALLERY_WIDTH: usize = 40;

/// Default rendered gallery width in columns.
pub const DEFAULT_GALLERY_WIDTH: usize = 100;

/// Maximum rendered gallery width in columns.
pub const MAX_GALLERY_WIDTH: usize = 200;

/// Rendering parameters for [`render_gallery_snapshots`].
#[derive(Clone)]
pub struct GalleryRenderOptions {
    pub width: usize,
    pub surfaces: Vec<GallerySurface>,
    pub states: Vec<GalleryState>,
    pub tool_filter: Option<String>,
    pub composer_filter: Option<String>,
    pub segment_filter: Option<String>,
    pub expanded: bool,
    pub plain: bool,
    pub clock: Arc<dyn Clock>,
}

impl std::fmt::Debug for GalleryRenderOptions {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GalleryRenderOptions")
            .field("width", &self.width)
            .field("surfaces", &self.surfaces)
            .field("states", &self.states)
            .field("tool_filter", &self.tool_filter)
            .field("composer_filter", &self.composer_filter)
            .field("segment_filter", &self.segment_filter)
            .field("expanded", &self.expanded)
            .field("plain", &self.plain)
            .finish_non_exhaustive()
    }
}

impl GalleryRenderOptions {
    /// Construct default gallery options bound to an injected [`Clock`] (`CS-51`, `CS-52`).
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self {
            width: DEFAULT_GALLERY_WIDTH,
            surfaces: GALLERY_SURFACES.to_vec(),
            states: GALLERY_STATES.to_vec(),
            tool_filter: None,
            composer_filter: None,
            segment_filter: None,
            expanded: false,
            plain: true,
            clock,
        }
    }

    /// Construct default gallery options backed by [`SystemClock`].
    pub fn with_system_clock() -> Self {
        Self::new(Arc::new(SystemClock))
    }

    fn filter_for(&self, surface: GallerySurface) -> Option<&str> {
        match surface {
            GallerySurface::Tool => self.tool_filter.as_deref(),
            GallerySurface::Composer => self.composer_filter.as_deref(),
            GallerySurface::Segment => self.segment_filter.as_deref(),
        }
    }
}

/// One rendered lifecycle state or static variant inside a gallery section.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GalleryVariantSnapshot {
    pub label: String,
    pub lines: Vec<String>,
}

/// One rendered gallery section with its deterministic SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GallerySectionSnapshot {
    pub id: String,
    pub surface: GallerySurface,
    pub heading: String,
    pub variants: Vec<GalleryVariantSnapshot>,
    pub lines: Vec<String>,
    pub section_digest: ContentDigest,
}

/// Complete offline snapshot output returned by [`render_gallery_snapshots`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GallerySnapshotSet {
    pub width: usize,
    pub expanded: bool,
    pub plain: bool,
    pub rendered_at_unix_ms: u64,
    pub sections: Vec<GallerySectionSnapshot>,
    pub snapshot_digest: ContentDigest,
}

impl GallerySnapshotSet {
    /// Render the full snapshot set to a single newline-terminated string.
    pub fn to_text(&self) -> String {
        let mut lines = Vec::new();
        for section in &self.sections {
            lines.extend(section.lines.iter().cloned());
        }
        let mut out = lines.join("\n");
        if !out.is_empty() {
            out.push('\n');
        }
        out
    }
}

/// Render every requested surface and variant deterministically offline (`CS-51`, `CS-52`).
///
/// Fails closed with [`DevToolsError::UnknownIdentifier`] if a surface filter names an
/// unknown fixture ID.
pub fn render_gallery_snapshots(
    catalog: &GalleryCatalog,
    options: &GalleryRenderOptions,
) -> Result<GallerySnapshotSet, DevToolsError> {
    let width = options.width.clamp(MIN_GALLERY_WIDTH, MAX_GALLERY_WIDTH);
    let rendered_at_unix_ms = options.clock.now_unix_ms();
    let surfaces = resolve_selected_surfaces(options);
    let states = resolve_selected_states(options);

    for &surface in surfaces.as_slice() {
        if let Some(target_id) = options.filter_for(surface) {
            if catalog.get(surface, target_id).is_none() {
                return Err(DevToolsError::UnknownIdentifier {
                    kind: surface.as_str(),
                    name: target_id.to_owned(),
                });
            }
        }
    }

    let mut sections = Vec::new();
    let mut digest_input = format!("width={width};ts={rendered_at_unix_ms};\n");

    for &surface in surfaces.as_slice() {
        let filter_id = options.filter_for(surface);
        for fixture in catalog.fixtures_for_surface(surface) {
            if let Some(required) = filter_id {
                if fixture.id != required {
                    continue;
                }
            }
            let section = render_section(
                fixture,
                states.as_slice(),
                width,
                options.expanded,
                options.plain,
            );
            digest_input.push_str(&section.id);
            digest_input.push(':');
            digest_input.push_str(section.section_digest.as_hex());
            digest_input.push('\n');
            sections.push(section);
        }
    }

    let snapshot_digest = ContentDigest::sha256_of(digest_input.as_bytes());
    Ok(GallerySnapshotSet {
        width,
        expanded: options.expanded,
        plain: options.plain,
        rendered_at_unix_ms,
        sections,
        snapshot_digest,
    })
}

struct SelectedSurfaces {
    items: [GallerySurface; 3],
    len: usize,
}

impl SelectedSurfaces {
    fn as_slice(&self) -> &[GallerySurface] {
        self.items.get(..self.len).unwrap_or(&[])
    }
}

struct SelectedStates {
    items: [GalleryState; 4],
    len: usize,
}

impl SelectedStates {
    fn as_slice(&self) -> &[GalleryState] {
        self.items.get(..self.len).unwrap_or(&[])
    }
}

fn resolve_selected_surfaces(options: &GalleryRenderOptions) -> SelectedSurfaces {
    let mut seen = [false; 3];
    let mut count = 0usize;

    for (idx, &surface) in GALLERY_SURFACES.iter().enumerate() {
        if options.filter_for(surface).is_some() {
            if let Some(flag) = seen.get_mut(idx) {
                if !*flag {
                    *flag = true;
                    count = count.saturating_add(1);
                }
            }
        }
    }
    for &surface in &options.surfaces {
        let idx = match surface {
            GallerySurface::Tool => 0,
            GallerySurface::Composer => 1,
            GallerySurface::Segment => 2,
        };
        if let Some(flag) = seen.get_mut(idx) {
            if !*flag {
                *flag = true;
                count = count.saturating_add(1);
                if count == GALLERY_SURFACES.len() {
                    break;
                }
            }
        }
    }
    if count == 0 {
        return SelectedSurfaces {
            items: GALLERY_SURFACES,
            len: GALLERY_SURFACES.len(),
        };
    }
    let mut items = GALLERY_SURFACES;
    let mut len = 0usize;
    for (idx, &surface) in GALLERY_SURFACES.iter().enumerate() {
        if seen.get(idx).copied().unwrap_or(false) {
            if let Some(slot) = items.get_mut(len) {
                *slot = surface;
                len = len.saturating_add(1);
            }
        }
    }
    SelectedSurfaces { items, len }
}

fn resolve_selected_states(options: &GalleryRenderOptions) -> SelectedStates {
    if options.states.is_empty() {
        return SelectedStates {
            items: GALLERY_STATES,
            len: GALLERY_STATES.len(),
        };
    }
    let mut seen = [false; 4];
    let mut count = 0usize;
    for &state in &options.states {
        let idx = match state {
            GalleryState::Streaming => 0,
            GalleryState::Progress => 1,
            GalleryState::Success => 2,
            GalleryState::Error => 3,
        };
        if let Some(flag) = seen.get_mut(idx) {
            if !*flag {
                *flag = true;
                count = count.saturating_add(1);
                if count == GALLERY_STATES.len() {
                    break;
                }
            }
        }
    }
    let mut items = GALLERY_STATES;
    let mut len = 0usize;
    for (idx, &state) in GALLERY_STATES.iter().enumerate() {
        if seen.get(idx).copied().unwrap_or(false) {
            if let Some(slot) = items.get_mut(len) {
                *slot = state;
                len = len.saturating_add(1);
            }
        }
    }
    SelectedStates { items, len }
}

fn render_section(
    fixture: &GalleryFixture,
    states: &[GalleryState],
    width: usize,
    expanded: bool,
    plain: bool,
) -> GallerySectionSnapshot {
    let heading_budget = width.saturating_sub(4).max(1);
    let heading = sanitize_heading_bounded(fixture, heading_budget);
    let prefix = format!("-- {heading} ");
    let pad_len = width.saturating_sub(prefix.chars().count());
    let rule = format!("{prefix}{}", "-".repeat(pad_len));
    let styled_rule = if plain {
        rule
    } else {
        format!("\x1b[1;36m{rule}\x1b[0m")
    };

    let mut lines = vec![String::new(), styled_rule];
    let variants = match fixture.surface {
        GallerySurface::Tool => render_tool_variants(fixture, states, width, expanded),
        GallerySurface::Composer | GallerySurface::Segment => {
            render_static_variants(fixture, width, expanded)
        }
    };

    for variant in &variants {
        lines.push(String::new());
        let label_line = sanitize_line_with_prefix("  * ", &variant.label, width);
        lines.push(if plain {
            label_line
        } else {
            format!("\x1b[2m{label_line}\x1b[0m")
        });
        lines.extend(variant.lines.iter().cloned());
    }

    let joined = lines.join("\n");
    let section_digest = ContentDigest::sha256_of(joined.as_bytes());
    GallerySectionSnapshot {
        id: fixture.id.clone(),
        surface: fixture.surface,
        heading,
        variants,
        lines,
        section_digest,
    }
}

fn sanitize_heading_bounded(fixture: &GalleryFixture, max_cols: usize) -> String {
    let mut sanitizer = BoundedLineSanitizer::new(max_cols, true);
    sanitizer.push_str(&fixture.id);
    if !fixture.label.is_empty() && fixture.label != fixture.id && !sanitizer.is_truncated() {
        sanitizer.push_str(" — ");
        sanitizer.push_str(&fixture.label);
    }
    sanitizer.finish()
}

fn render_tool_variants(
    fixture: &GalleryFixture,
    states: &[GalleryState],
    width: usize,
    expanded: bool,
) -> Vec<GalleryVariantSnapshot> {
    let mut out = Vec::with_capacity(states.len());
    for &state in states {
        let args_value = if state == GalleryState::Streaming {
            fixture.streaming_args.as_ref().unwrap_or(&fixture.args)
        } else {
            &fixture.args
        };

        let mut header = BoundedLineSanitizer::new(width, true);
        header.push_str("  [");
        header.push_str(state.as_str());
        header.push_str("] ");
        header.push_str(&fixture.label);
        header.push_str(" ");
        if !header.is_truncated() {
            // Stream JSON directly through the sanitizer, stopping once `width + 1` visible
            // sanitized columns have been emitted without allocating a full JSON string.
            if serde_json::to_writer(&mut header, args_value).is_err() && !header.is_truncated() {
                header.push_str("{}");
            }
        }

        let mut variant_lines = vec![header.finish()];

        match state {
            GalleryState::Streaming => {
                variant_lines.push("  | receiving arguments...".to_owned());
            }
            GalleryState::Progress => {
                variant_lines.push("  | executing tool...".to_owned());
            }
            GalleryState::Success => {
                append_output_lines(&mut variant_lines, &fixture.success_output, width, expanded);
            }
            GalleryState::Error => {
                let err_text = if fixture.error_output.is_empty() {
                    "Error: operation failed"
                } else {
                    fixture.error_output.as_str()
                };
                append_output_lines(&mut variant_lines, err_text, width, expanded);
            }
        }

        out.push(GalleryVariantSnapshot {
            label: state.display_label().to_owned(),
            lines: variant_lines,
        });
    }
    out
}

fn render_static_variants(
    fixture: &GalleryFixture,
    width: usize,
    expanded: bool,
) -> Vec<GalleryVariantSnapshot> {
    let label_budget = width.saturating_sub(4).max(1);
    fixture
        .variants
        .iter()
        .map(|spec| {
            let source = if expanded && !spec.expanded_lines.is_empty() {
                &spec.expanded_lines
            } else {
                &spec.body_lines
            };
            let lines = source
                .iter()
                .map(|line| sanitize_line_with_prefix("  ", line, width))
                .collect();
            let mut label_buf = BoundedLineSanitizer::new(label_budget, true);
            label_buf.push_str(&spec.label);
            GalleryVariantSnapshot {
                label: label_buf.finish(),
                lines,
            }
        })
        .collect()
}

fn sanitize_line_with_prefix(prefix: &str, text: &str, max_cols: usize) -> String {
    let mut sanitizer = BoundedLineSanitizer::new(max_cols, true);
    sanitizer.push_str(prefix);
    sanitizer.push_str(text);
    sanitizer.finish()
}

/// Stream `output` through the terminal sanitizer line-by-line, allocating only `O(width)`
/// per kept line and counting omitted lines without copying the remaining payload.
fn append_output_lines(target: &mut Vec<String>, output: &str, width: usize, expanded: bool) {
    let max_lines = if expanded { 16 } else { 3 };
    let mut state = TerminalSanitizerState::Normal;
    let mut emitted_lines = 0usize;
    let mut omitted_lines = 0usize;
    let mut active_line: Option<BoundedLineSanitizer> = None;
    let mut in_omitted_line = false;

    for raw_ch in output.chars() {
        let Some(safe_ch) = state.step(raw_ch) else {
            continue;
        };
        if safe_ch == '\n' {
            if emitted_lines < max_lines {
                let line = active_line.take().map_or_else(
                    || {
                        let mut empty = BoundedLineSanitizer::new(width, true);
                        empty.push_str("  | ");
                        empty.finish()
                    },
                    BoundedLineSanitizer::finish,
                );
                target.push(line);
                emitted_lines = emitted_lines.saturating_add(1);
            } else {
                omitted_lines = omitted_lines.saturating_add(1);
                in_omitted_line = false;
            }
        } else if emitted_lines < max_lines {
            let line = active_line.get_or_insert_with(|| {
                let mut builder = BoundedLineSanitizer::new(width, true);
                builder.push_str("  | ");
                builder
            });
            line.push_sanitized_char(safe_ch);
        } else {
            in_omitted_line = true;
        }
    }

    if let Some(line) = active_line.take() {
        target.push(line.finish());
    } else if in_omitted_line {
        omitted_lines = omitted_lines.saturating_add(1);
    }

    if omitted_lines > 0 {
        target.push(format!("  | ... (+{omitted_lines} more lines)"));
    }
}

/// Streaming character-by-character terminal control sanitizer mirroring
/// [`oms_sdk::sanitize_terminal_text`] without allocating intermediate full-payload copies.
#[derive(Clone, Copy)]
enum TerminalSanitizerState {
    Normal,
    EscSeen,
    Csi,
    StringSeq { allow_bel: bool, esc_pending: bool },
}

impl TerminalSanitizerState {
    fn step(&mut self, ch: char) -> Option<char> {
        match *self {
            Self::Normal => self.step_normal(ch),
            Self::EscSeen => match ch {
                '[' => {
                    *self = Self::Csi;
                    None
                }
                ']' => {
                    *self = Self::StringSeq {
                        allow_bel: true,
                        esc_pending: false,
                    };
                    None
                }
                '_' | 'P' | '^' | 'X' => {
                    *self = Self::StringSeq {
                        allow_bel: false,
                        esc_pending: false,
                    };
                    None
                }
                ' '..='~' => {
                    *self = Self::Normal;
                    None
                }
                other => {
                    *self = Self::Normal;
                    self.step_normal(other)
                }
            },
            Self::Csi => {
                if ('@'..='~').contains(&ch) {
                    *self = Self::Normal;
                }
                None
            }
            Self::StringSeq {
                allow_bel,
                esc_pending,
            } => {
                if esc_pending {
                    if ch == '\\' {
                        *self = Self::Normal;
                    } else if ch == '\x1b' {
                        *self = Self::StringSeq {
                            allow_bel,
                            esc_pending: true,
                        };
                    } else if (allow_bel && ch == '\x07') || ch == '\u{009C}' {
                        *self = Self::Normal;
                    } else {
                        *self = Self::StringSeq {
                            allow_bel,
                            esc_pending: false,
                        };
                    }
                } else if (allow_bel && ch == '\x07') || ch == '\u{009C}' {
                    *self = Self::Normal;
                } else if ch == '\x1b' {
                    *self = Self::StringSeq {
                        allow_bel,
                        esc_pending: true,
                    };
                }
                None
            }
        }
    }

    fn step_normal(&mut self, ch: char) -> Option<char> {
        match ch {
            '\x1b' => {
                *self = Self::EscSeen;
                None
            }
            '\u{009B}' => {
                *self = Self::Csi;
                None
            }
            '\u{009D}' => {
                *self = Self::StringSeq {
                    allow_bel: true,
                    esc_pending: false,
                };
                None
            }
            '\u{009F}' | '\u{0090}' | '\u{009E}' | '\u{0098}' => {
                *self = Self::StringSeq {
                    allow_bel: false,
                    esc_pending: false,
                };
                None
            }
            '\n' | '\t' => Some(ch),
            control if is_bidi_control(control) || control.is_control() => None,
            other => Some(other),
        }
    }
}

/// Single-line incremental sanitizer + column truncator (`O(max_cols)` memory).
///
/// Strips escape/control/bidi sequences **before** counting columns toward `max_cols`,
/// then halts further ingestion once truncation is proven (`visible_chars > max_cols`).
struct BoundedLineSanitizer {
    buf: String,
    max_cols: usize,
    visible_chars: usize,
    truncated: bool,
    collapse_newlines: bool,
    state: TerminalSanitizerState,
    utf8_pending: [u8; 4],
    utf8_len: usize,
}

impl BoundedLineSanitizer {
    fn new(max_cols: usize, collapse_newlines: bool) -> Self {
        Self {
            buf: String::with_capacity(max_cols.min(256)),
            max_cols,
            visible_chars: 0,
            truncated: false,
            collapse_newlines,
            state: TerminalSanitizerState::Normal,
            utf8_pending: [0u8; 4],
            utf8_len: 0,
        }
    }

    const fn is_truncated(&self) -> bool {
        self.truncated
    }

    fn push_str(&mut self, text: &str) {
        for ch in text.chars() {
            if self.truncated {
                break;
            }
            self.push_raw_char(ch);
        }
    }

    fn push_raw_char(&mut self, raw_ch: char) {
        if self.truncated {
            return;
        }
        if let Some(safe_ch) = self.state.step(raw_ch) {
            self.push_sanitized_char(safe_ch);
        }
    }

    fn push_sanitized_char(&mut self, safe_ch: char) {
        if self.truncated {
            return;
        }
        let emitted = if self.collapse_newlines && safe_ch == '\n' {
            ' '
        } else {
            safe_ch
        };
        if self.visible_chars < self.max_cols {
            self.buf.push(emitted);
            self.visible_chars = self.visible_chars.saturating_add(1);
        } else {
            self.truncated = true;
        }
    }

    fn finish(mut self) -> String {
        if !self.truncated || self.max_cols <= 3 {
            return self.buf;
        }
        let keep_chars = self.max_cols.saturating_sub(3);
        let cut_byte = self
            .buf
            .char_indices()
            .nth(keep_chars)
            .map_or(self.buf.len(), |(pos, _)| pos);
        self.buf.truncate(cut_byte);
        self.buf.push_str("...");
        self.buf
    }
}

impl io::Write for BoundedLineSanitizer {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.truncated {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "gallery column width reached",
            ));
        }
        let mut cursor = 0usize;
        if self.utf8_len > 0 {
            while cursor < buf.len() && self.utf8_len < 4 {
                if let (Some(&byte), Some(slot)) =
                    (buf.get(cursor), self.utf8_pending.get_mut(self.utf8_len))
                {
                    *slot = byte;
                    self.utf8_len = self.utf8_len.saturating_add(1);
                    cursor = cursor.saturating_add(1);
                } else {
                    break;
                }
                let pending_copy = self.utf8_pending;
                if let Some(slice) = pending_copy.get(..self.utf8_len) {
                    if let Ok(valid) = std::str::from_utf8(slice) {
                        for ch in valid.chars() {
                            self.push_raw_char(ch);
                        }
                        self.utf8_len = 0;
                        break;
                    }
                }
            }
            if self.truncated {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "gallery column width reached",
                ));
            }
        }

        let mut remaining = buf.get(cursor..).unwrap_or(&[]);
        while !remaining.is_empty() && !self.truncated {
            match std::str::from_utf8(remaining) {
                Ok(valid) => {
                    self.push_str(valid);
                    remaining = &[];
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if let Some(valid_bytes) = remaining.get(..valid_len) {
                        if let Ok(valid) = std::str::from_utf8(valid_bytes) {
                            self.push_str(valid);
                        }
                    }
                    if self.truncated {
                        break;
                    }
                    let rest = remaining.get(valid_len..).unwrap_or(&[]);
                    if let Some(invalid_len) = err.error_len() {
                        remaining = rest.get(invalid_len..).unwrap_or(&[]);
                    } else {
                        let take = rest.len().min(4);
                        if let (Some(src), Some(dst)) =
                            (rest.get(..take), self.utf8_pending.get_mut(..take))
                        {
                            dst.copy_from_slice(src);
                            self.utf8_len = take;
                        }
                        remaining = &[];
                    }
                }
            }
        }

        if self.truncated {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "gallery column width reached",
            ));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
