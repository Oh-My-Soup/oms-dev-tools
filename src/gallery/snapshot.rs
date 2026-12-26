//! Deterministic offline snapshot rendering for [`GalleryCatalog`].

use std::sync::Arc;

use oms_contracts::ContentDigest;
use oms_sdk::{Clock, SystemClock, sanitize_terminal_text};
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
    let states = if options.states.is_empty() {
        GALLERY_STATES.to_vec()
    } else {
        options.states.clone()
    };

    for &surface in &surfaces {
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

    for surface in surfaces {
        let filter_id = options.filter_for(surface);
        for fixture in catalog.fixtures_for_surface(surface) {
            if let Some(required) = filter_id {
                if fixture.id != required {
                    continue;
                }
            }
            let section = render_section(fixture, &states, width, options.expanded, options.plain);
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

fn resolve_selected_surfaces(options: &GalleryRenderOptions) -> Vec<GallerySurface> {
    let mut implied = Vec::new();
    for surface in GALLERY_SURFACES {
        if options.filter_for(surface).is_some() {
            implied.push(surface);
        }
    }
    if options.surfaces.is_empty() && implied.is_empty() {
        return GALLERY_SURFACES.to_vec();
    }
    GALLERY_SURFACES
        .iter()
        .copied()
        .filter(|surface| options.surfaces.contains(surface) || implied.contains(surface))
        .collect()
}

fn render_section(
    fixture: &GalleryFixture,
    states: &[GalleryState],
    width: usize,
    expanded: bool,
    plain: bool,
) -> GallerySectionSnapshot {
    let heading = sanitize_terminal_text(&fixture.heading());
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
        let label_line = format!("  * {}", sanitize_terminal_text(&variant.label));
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
        let args_json = serde_json::to_string(args_value).unwrap_or_else(|_| "{}".to_owned());
        let safe_args = sanitize_terminal_text(&args_json);
        let safe_label = sanitize_terminal_text(&fixture.label);

        let mut variant_lines = vec![truncate_columns(
            &format!("  [{}] {} {}", state.as_str(), safe_label, safe_args),
            width,
        )];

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
                .map(|line| truncate_columns(&format!("  {}", sanitize_terminal_text(line)), width))
                .collect();
            GalleryVariantSnapshot {
                label: sanitize_terminal_text(&spec.label),
                lines,
            }
        })
        .collect()
}

fn append_output_lines(target: &mut Vec<String>, output: &str, width: usize, expanded: bool) {
    let max_lines = if expanded { 16 } else { 3 };
    let clean = sanitize_terminal_text(output);
    let raw_lines: Vec<&str> = clean.lines().collect();
    for line in raw_lines.iter().take(max_lines) {
        target.push(truncate_columns(&format!("  | {line}"), width));
    }
    if raw_lines.len() > max_lines {
        let omitted = raw_lines.len().saturating_sub(max_lines);
        target.push(format!("  | ... (+{omitted} more lines)"));
    }
}

fn truncate_columns(text: &str, max_cols: usize) -> String {
    let count = text.chars().count();
    if count <= max_cols {
        return text.to_owned();
    }
    if max_cols <= 3 {
        return text.chars().take(max_cols).collect();
    }
    let kept: String = text.chars().take(max_cols.saturating_sub(3)).collect();
    format!("{kept}...")
}
