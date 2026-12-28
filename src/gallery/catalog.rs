//! Curated fixture catalog for the offline visual renderer gallery with strict `CS-37` bounds.

use std::{
    collections::{BTreeMap, BTreeSet},
    io,
};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{error::DevToolsError, num::usize_to_u64_sat};

/// Maximum fixtures permitted in a single [`GalleryCatalog`] (`CS-37`).
pub const MAX_GALLERY_FIXTURES: usize = 512;

/// Maximum UTF-8 byte length of a fixture identifier (`CS-37`).
pub const MAX_GALLERY_FIXTURE_ID_BYTES: usize = 128;

/// Maximum UTF-8 byte length of a fixture or variant label (`CS-37`).
pub const MAX_GALLERY_LABEL_BYTES: usize = 256;

/// Maximum static variants permitted in a single fixture (`CS-37`).
pub const MAX_GALLERY_VARIANTS_PER_FIXTURE: usize = 32;

/// Maximum lines permitted in a variant's `body_lines` or `expanded_lines` (`CS-37`).
pub const MAX_GALLERY_LINES_PER_VARIANT: usize = 64;

/// Maximum UTF-8 byte length of a single static variant line (`CS-37`).
pub const MAX_GALLERY_LINE_BYTES: usize = 1_024;

/// Maximum serialized JSON byte length of `args` or `streaming_args` (`CS-37`).
pub const MAX_GALLERY_ARGS_BYTES: usize = 8 * 1024;

/// Maximum JSON container nesting depth in `args` or `streaming_args` (`CS-37`).
pub const MAX_GALLERY_ARGS_DEPTH: usize = 16;

/// Maximum UTF-8 byte length of `success_output` or `error_output` (`CS-37`).
pub const MAX_GALLERY_OUTPUT_BYTES: usize = 16 * 1024;

/// Maximum aggregate payload byte footprint of a single fixture (`CS-37`).
pub const MAX_GALLERY_FIXTURE_BYTES: usize = 32 * 1024;

/// Maximum aggregate payload byte footprint across an entire [`GalleryCatalog`] (`CS-37`).
pub const MAX_GALLERY_CATALOG_BYTES: usize = 2 * 1024 * 1024;

/// Maximum aggregate static variants across an entire [`GalleryCatalog`] (`CS-37`).
pub const MAX_GALLERY_CATALOG_VARIANTS: usize = 4_096;

/// Maximum aggregate static lines across an entire [`GalleryCatalog`] (`CS-37`).
pub const MAX_GALLERY_CATALOG_LINES: usize = 16_384;

/// Gallery surfaces in stable product presentation order.
pub const GALLERY_SURFACES: [GallerySurface; 3] = [
    GallerySurface::Tool,
    GallerySurface::Composer,
    GallerySurface::Segment,
];

/// Tool presenter lifecycle states in stable presentation order.
pub const GALLERY_STATES: [GalleryState; 4] = [
    GalleryState::Streaming,
    GalleryState::Progress,
    GalleryState::Success,
    GalleryState::Error,
];

/// Validated per-field, per-fixture, and catalog-total bounds for [`GalleryCatalog`] (`CS-37`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GalleryCatalogLimits {
    pub max_fixtures: usize,
    pub max_id_bytes: usize,
    pub max_label_bytes: usize,
    pub max_variants_per_fixture: usize,
    pub max_lines_per_variant: usize,
    pub max_line_bytes: usize,
    pub max_args_bytes: usize,
    pub max_args_depth: usize,
    pub max_output_bytes: usize,
    pub max_fixture_bytes: usize,
    pub max_catalog_bytes: usize,
    pub max_catalog_variants: usize,
    pub max_catalog_lines: usize,
}

impl Default for GalleryCatalogLimits {
    fn default() -> Self {
        Self {
            max_fixtures: MAX_GALLERY_FIXTURES,
            max_id_bytes: MAX_GALLERY_FIXTURE_ID_BYTES,
            max_label_bytes: MAX_GALLERY_LABEL_BYTES,
            max_variants_per_fixture: MAX_GALLERY_VARIANTS_PER_FIXTURE,
            max_lines_per_variant: MAX_GALLERY_LINES_PER_VARIANT,
            max_line_bytes: MAX_GALLERY_LINE_BYTES,
            max_args_bytes: MAX_GALLERY_ARGS_BYTES,
            max_args_depth: MAX_GALLERY_ARGS_DEPTH,
            max_output_bytes: MAX_GALLERY_OUTPUT_BYTES,
            max_fixture_bytes: MAX_GALLERY_FIXTURE_BYTES,
            max_catalog_bytes: MAX_GALLERY_CATALOG_BYTES,
            max_catalog_variants: MAX_GALLERY_CATALOG_VARIANTS,
            max_catalog_lines: MAX_GALLERY_CATALOG_LINES,
        }
    }
}

impl GalleryCatalogLimits {
    /// Validate limits fail-closed against hard `CS-37` maxima.
    pub fn validate(&self) -> Result<(), DevToolsError> {
        check_limit("max_fixtures", self.max_fixtures, 1, MAX_GALLERY_FIXTURES)?;
        check_limit(
            "max_id_bytes",
            self.max_id_bytes,
            1,
            MAX_GALLERY_FIXTURE_ID_BYTES,
        )?;
        check_limit(
            "max_label_bytes",
            self.max_label_bytes,
            1,
            MAX_GALLERY_LABEL_BYTES,
        )?;
        check_limit(
            "max_variants_per_fixture",
            self.max_variants_per_fixture,
            1,
            MAX_GALLERY_VARIANTS_PER_FIXTURE,
        )?;
        check_limit(
            "max_lines_per_variant",
            self.max_lines_per_variant,
            1,
            MAX_GALLERY_LINES_PER_VARIANT,
        )?;
        check_limit(
            "max_line_bytes",
            self.max_line_bytes,
            1,
            MAX_GALLERY_LINE_BYTES,
        )?;
        check_limit(
            "max_args_bytes",
            self.max_args_bytes,
            2,
            MAX_GALLERY_ARGS_BYTES,
        )?;
        check_limit(
            "max_args_depth",
            self.max_args_depth,
            1,
            MAX_GALLERY_ARGS_DEPTH,
        )?;
        check_limit(
            "max_output_bytes",
            self.max_output_bytes,
            1,
            MAX_GALLERY_OUTPUT_BYTES,
        )?;
        check_limit(
            "max_fixture_bytes",
            self.max_fixture_bytes,
            16,
            MAX_GALLERY_FIXTURE_BYTES,
        )?;
        check_limit(
            "max_catalog_bytes",
            self.max_catalog_bytes,
            16,
            MAX_GALLERY_CATALOG_BYTES,
        )?;
        check_limit(
            "max_catalog_variants",
            self.max_catalog_variants,
            1,
            MAX_GALLERY_CATALOG_VARIANTS,
        )?;
        check_limit(
            "max_catalog_lines",
            self.max_catalog_lines,
            1,
            MAX_GALLERY_CATALOG_LINES,
        )?;
        if self.max_fixture_bytes > self.max_catalog_bytes {
            return Err(DevToolsError::InvalidConfig {
                field: "max_fixture_bytes",
                reason: "must not exceed max_catalog_bytes".to_owned(),
            });
        }
        Ok(())
    }
}

fn check_limit(
    field: &'static str,
    value: usize,
    min: usize,
    max: usize,
) -> Result<(), DevToolsError> {
    if value < min || value > max {
        return Err(DevToolsError::InvalidConfig {
            field,
            reason: format!("must be in {min}..={max}, got {value}"),
        });
    }
    Ok(())
}

/// Top-level surface rendered by the gallery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GallerySurface {
    Tool,
    Composer,
    Segment,
}

impl GallerySurface {
    /// Canonical lowercase token name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tool => "tool",
            Self::Composer => "composer",
            Self::Segment => "segment",
        }
    }
}

/// Tool call lifecycle state rendered in the gallery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GalleryState {
    Streaming,
    Progress,
    Success,
    Error,
}

impl GalleryState {
    /// Internal state name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Streaming => "streaming",
            Self::Progress => "progress",
            Self::Success => "success",
            Self::Error => "error",
        }
    }

    /// User-facing label rendered above each lifecycle variant.
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Streaming => "streaming args",
            Self::Progress => "in progress",
            Self::Success => "done",
            Self::Error => "failed",
        }
    }
}

/// Parse `--surface` tokens while preserving stable `tool -> composer -> segment` order.
pub fn parse_gallery_surfaces(tokens: &[&str]) -> Result<Vec<GallerySurface>, DevToolsError> {
    if tokens.is_empty() {
        return Ok(GALLERY_SURFACES.to_vec());
    }
    let mut selected = BTreeSet::new();
    for raw in tokens {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" => {
                for surface in GALLERY_SURFACES {
                    selected.insert(surface);
                }
            }
            "tool" => {
                selected.insert(GallerySurface::Tool);
            }
            "composer" => {
                selected.insert(GallerySurface::Composer);
            }
            "segment" => {
                selected.insert(GallerySurface::Segment);
            }
            other => {
                return Err(DevToolsError::UnknownIdentifier {
                    kind: "gallery surface",
                    name: other.to_owned(),
                });
            }
        }
    }
    Ok(GALLERY_SURFACES
        .iter()
        .copied()
        .filter(|surface| selected.contains(surface))
        .collect())
}

/// Parse `--state` tokens (accepting both internal names and display labels).
pub fn parse_gallery_states(tokens: &[&str]) -> Result<Vec<GalleryState>, DevToolsError> {
    if tokens.is_empty() {
        return Ok(GALLERY_STATES.to_vec());
    }
    let mut selected = BTreeSet::new();
    for raw in tokens {
        let state = match raw.trim().to_ascii_lowercase().as_str() {
            "streaming" | "streaming args" => GalleryState::Streaming,
            "progress" | "in progress" => GalleryState::Progress,
            "success" | "done" => GalleryState::Success,
            "error" | "failed" => GalleryState::Error,
            other => {
                return Err(DevToolsError::UnknownIdentifier {
                    kind: "gallery state",
                    name: other.to_owned(),
                });
            }
        };
        selected.insert(state);
    }
    Ok(GALLERY_STATES
        .iter()
        .copied()
        .filter(|state| selected.contains(state))
        .collect())
}

/// Named static variant used by composer and status-line segment fixtures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GalleryVariantSpec {
    pub label: String,
    pub body_lines: Vec<String>,
    #[serde(default)]
    pub expanded_lines: Vec<String>,
}

/// Measured footprint of a validated [`GalleryFixture`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FixtureUsage {
    bytes: usize,
    variants: usize,
    lines: usize,
}

/// Deterministic fixture definition for one gallery entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GalleryFixture {
    pub id: String,
    pub surface: GallerySurface,
    pub label: String,
    #[serde(default)]
    pub streaming_args: Option<serde_json::Value>,
    #[serde(default)]
    pub args: serde_json::Value,
    #[serde(default)]
    pub success_output: String,
    #[serde(default)]
    pub error_output: String,
    #[serde(default)]
    pub variants: Vec<GalleryVariantSpec>,
}

impl GalleryFixture {
    /// Construct a curated tool fixture across all 4 lifecycle states.
    pub fn tool(
        id: impl Into<String>,
        label: impl Into<String>,
        streaming_args: serde_json::Value,
        args: serde_json::Value,
        success_output: impl Into<String>,
        error_output: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            surface: GallerySurface::Tool,
            label: label.into(),
            streaming_args: Some(streaming_args),
            args,
            success_output: success_output.into(),
            error_output: error_output.into(),
            variants: Vec::new(),
        }
    }

    /// Construct a composer or status-line segment fixture with explicit named variants.
    pub fn static_variants(
        surface: GallerySurface,
        id: impl Into<String>,
        label: impl Into<String>,
        variants: Vec<GalleryVariantSpec>,
    ) -> Self {
        Self {
            id: id.into(),
            surface,
            label: label.into(),
            streaming_args: None,
            args: serde_json::Value::Null,
            success_output: String::new(),
            error_output: String::new(),
            variants,
        }
    }

    /// Heading rendered in the section rule.
    pub fn heading(&self) -> String {
        if self.label.is_empty() || self.label == self.id {
            self.id.clone()
        } else {
            format!("{} — {}", self.id, self.label)
        }
    }

    /// Validate this fixture against default [`GalleryCatalogLimits`] fail-closed (`CS-37`).
    pub fn validate(&self) -> Result<(), DevToolsError> {
        let _usage = self.validate_with_limits(&GalleryCatalogLimits::default())?;
        Ok(())
    }

    fn validate_with_limits(
        &self,
        limits: &GalleryCatalogLimits,
    ) -> Result<FixtureUsage, DevToolsError> {
        if self.id.trim().is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "fixture.id",
                reason: "fixture id must not be empty".to_owned(),
            });
        }
        if self.id.bytes().any(|byte| byte == 0) {
            return Err(DevToolsError::InvalidConfig {
                field: "fixture.id",
                reason: "fixture id must not contain NUL bytes".to_owned(),
            });
        }
        check_budget(
            "gallery_fixture_id_bytes",
            self.id.len(),
            limits.max_id_bytes,
        )?;
        check_budget(
            "gallery_fixture_label_bytes",
            self.label.len(),
            limits.max_label_bytes,
        )?;

        let streaming_args_bytes = match &self.streaming_args {
            Some(value) => validate_json_args(
                value,
                limits.max_args_bytes,
                limits.max_args_depth,
                "gallery_fixture_args_bytes",
            )?,
            None => 0,
        };
        let args_bytes = validate_json_args(
            &self.args,
            limits.max_args_bytes,
            limits.max_args_depth,
            "gallery_fixture_args_bytes",
        )?;
        check_budget(
            "gallery_fixture_output_bytes",
            self.success_output.len(),
            limits.max_output_bytes,
        )?;
        check_budget(
            "gallery_fixture_output_bytes",
            self.error_output.len(),
            limits.max_output_bytes,
        )?;
        check_budget(
            "gallery_fixture_variants",
            self.variants.len(),
            limits.max_variants_per_fixture,
        )?;

        let mut total_bytes = self
            .id
            .len()
            .saturating_add(self.label.len())
            .saturating_add(streaming_args_bytes)
            .saturating_add(args_bytes)
            .saturating_add(self.success_output.len())
            .saturating_add(self.error_output.len());
        let mut total_lines = 0usize;

        for variant in &self.variants {
            check_budget(
                "gallery_variant_label_bytes",
                variant.label.len(),
                limits.max_label_bytes,
            )?;
            check_budget(
                "gallery_variant_lines",
                variant.body_lines.len(),
                limits.max_lines_per_variant,
            )?;
            check_budget(
                "gallery_variant_lines",
                variant.expanded_lines.len(),
                limits.max_lines_per_variant,
            )?;
            total_bytes = total_bytes.saturating_add(variant.label.len());
            for line in variant
                .body_lines
                .iter()
                .chain(variant.expanded_lines.iter())
            {
                check_budget("gallery_line_bytes", line.len(), limits.max_line_bytes)?;
                total_bytes = total_bytes.saturating_add(line.len());
                total_lines = total_lines.saturating_add(1);
            }
        }

        check_budget(
            "gallery_fixture_bytes",
            total_bytes,
            limits.max_fixture_bytes,
        )?;
        Ok(FixtureUsage {
            bytes: total_bytes,
            variants: self.variants.len(),
            lines: total_lines,
        })
    }
}

struct BoundedJsonCounter {
    written: usize,
    observed: usize,
    max_bytes: usize,
    exceeded: bool,
}

impl io::Write for BoundedJsonCounter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let next = self.written.saturating_add(buf.len());
        if next > self.max_bytes {
            self.observed = next;
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "gallery json args byte budget exceeded",
            ));
        }
        self.written = next;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn validate_json_args(
    value: &serde_json::Value,
    max_bytes: usize,
    max_depth: usize,
    resource: &'static str,
) -> Result<usize, DevToolsError> {
    let mut stack = vec![(value, 0usize)];
    while let Some((node, depth)) = stack.pop() {
        if depth > max_depth {
            return Err(DevToolsError::BudgetExceeded {
                resource: "gallery_fixture_args_depth",
                observed: usize_to_u64_sat(depth),
                max: usize_to_u64_sat(max_depth),
            });
        }
        match node {
            serde_json::Value::Array(items) => {
                for item in items {
                    stack.push((item, depth.saturating_add(1)));
                }
            }
            serde_json::Value::Object(map) => {
                for child in map.values() {
                    stack.push((child, depth.saturating_add(1)));
                }
            }
            serde_json::Value::Null
            | serde_json::Value::Bool(_)
            | serde_json::Value::Number(_)
            | serde_json::Value::String(_) => {}
        }
    }

    let mut counter = BoundedJsonCounter {
        written: 0,
        observed: 0,
        max_bytes,
        exceeded: false,
    };
    match serde_json::to_writer(&mut counter, value) {
        Ok(()) => Ok(counter.written),
        Err(_) if counter.exceeded => Err(DevToolsError::BudgetExceeded {
            resource,
            observed: usize_to_u64_sat(counter.observed),
            max: usize_to_u64_sat(max_bytes),
        }),
        Err(source) => Err(DevToolsError::Json {
            context: "gallery.fixture_args",
            source,
        }),
    }
}

fn check_budget(resource: &'static str, observed: usize, max: usize) -> Result<(), DevToolsError> {
    if observed > max {
        return Err(DevToolsError::BudgetExceeded {
            resource,
            observed: usize_to_u64_sat(observed),
            max: usize_to_u64_sat(max),
        });
    }
    Ok(())
}

#[derive(Deserialize)]
struct RawGalleryCatalog {
    fixtures: BTreeMap<(GallerySurface, String), GalleryFixture>,
}

/// Registry of offline visual fixtures ordered deterministically by `(surface, id)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "RawGalleryCatalog")]
pub struct GalleryCatalog {
    fixtures: BTreeMap<(GallerySurface, String), GalleryFixture>,
    #[serde(skip)]
    usage_by_key: BTreeMap<(GallerySurface, String), FixtureUsage>,
    #[serde(skip)]
    limits: GalleryCatalogLimits,
    #[serde(skip)]
    total_bytes: usize,
    #[serde(skip)]
    total_variants: usize,
    #[serde(skip)]
    total_lines: usize,
}

impl TryFrom<RawGalleryCatalog> for GalleryCatalog {
    type Error = DevToolsError;

    fn try_from(raw: RawGalleryCatalog) -> Result<Self, Self::Error> {
        let mut catalog = Self::new();
        for ((key_surface, key_id), fixture) in raw.fixtures {
            if fixture.surface != key_surface || fixture.id != key_id {
                return Err(DevToolsError::InvalidConfig {
                    field: "fixtures",
                    reason: "catalog map key does not match fixture surface and id".to_owned(),
                });
            }
            catalog.register(fixture)?;
        }
        Ok(catalog)
    }
}

impl GalleryCatalog {
    /// Create an empty gallery catalog using default [`GalleryCatalogLimits`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty gallery catalog enforcing custom validated [`GalleryCatalogLimits`].
    pub fn with_limits(limits: GalleryCatalogLimits) -> Result<Self, DevToolsError> {
        limits.validate()?;
        Ok(Self {
            fixtures: BTreeMap::new(),
            usage_by_key: BTreeMap::new(),
            limits,
            total_bytes: 0,
            total_variants: 0,
            total_lines: 0,
        })
    }

    /// Borrow the active catalog resource limits.
    pub const fn limits(&self) -> &GalleryCatalogLimits {
        &self.limits
    }

    /// Total validated payload bytes stored across all registered fixtures.
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Total static variants stored across all registered fixtures.
    pub const fn total_variants(&self) -> usize {
        self.total_variants
    }

    /// Total static lines stored across all registered fixtures.
    pub const fn total_lines(&self) -> usize {
        self.total_lines
    }

    /// Create a catalog populated with built-in OMS tool, composer, and segment fixtures.
    pub fn with_builtin_fixtures() -> Self {
        let mut catalog = Self::new();
        let builtins = [
            GalleryFixture::tool(
                "read",
                "Read File",
                json!({ "path": "src/lib.r" }),
                json!({ "path": "src/lib.rs", "offset": 1, "limit": 40 }),
                "1: //! Crate root\n2: #![forbid(unsafe_code)]",
                "Error: file not found under workspace root",
            ),
            GalleryFixture::tool(
                "edit",
                "Hashline Edit",
                json!({ "path": "src/main.rs", "edits": [{ "op": "replace" }] }),
                json!({ "path": "src/main.rs", "edits": [{ "anchor": "12:a1b2", "content": "ok()" }] }),
                "Applied 1 edit to src/main.rs (+1/-1 lines)",
                "Error: anchor hash mismatch on line 12",
            ),
            GalleryFixture::tool(
                "bash",
                "Shell Command",
                json!({ "command": "cargo test --" }),
                json!({ "command": "cargo test --workspace" }),
                "test result: ok. 42 passed; 0 failed",
                "Error: command exited with status 101",
            ),
            GalleryFixture::tool(
                "grep",
                "Content Search",
                json!({ "pattern": "forbid" }),
                json!({ "pattern": "forbid\\(unsafe_code\\)", "path": "src" }),
                "src/lib.rs:3:#![forbid(unsafe_code)]",
                "Error: invalid regular expression syntax",
            ),
            GalleryFixture::tool(
                "glob",
                "Path Search",
                json!({ "pattern": "src/**/*" }),
                json!({ "pattern": "src/**/*.rs" }),
                "src/lib.rs\nsrc/error.rs",
                "Error: search root escapes workspace boundary",
            ),
            GalleryFixture::static_variants(
                GallerySurface::Composer,
                "composer_idle",
                "Idle Prompt Composer",
                vec![GalleryVariantSpec {
                    label: "empty".to_owned(),
                    body_lines: vec!["> Ask OMS anything...".to_owned()],
                    expanded_lines: vec![
                        "> Ask OMS anything...".to_owned(),
                        "  hint: Tab accepts ghost text, Enter submits".to_owned(),
                    ],
                }],
            ),
            GalleryFixture::static_variants(
                GallerySurface::Composer,
                "composer_ghost",
                "Predictive Ghost Text",
                vec![GalleryVariantSpec {
                    label: "ghost suggestion".to_owned(),
                    body_lines: vec!["> refactor the diag[nostic]".to_owned()],
                    expanded_lines: vec![
                        "> refactor the diag[nostic]".to_owned(),
                        "  engine=ngram confidence=0.84".to_owned(),
                    ],
                }],
            ),
            GalleryFixture::static_variants(
                GallerySurface::Segment,
                "status_model",
                "Model & Context Segment",
                vec![GalleryVariantSpec {
                    label: "default".to_owned(),
                    body_lines: vec!["model: claude-sonnet | ctx: 18% | git: main".to_owned()],
                    expanded_lines: vec![
                        "model: claude-sonnet | ctx: 18% (36k / 200k) | git: main".to_owned(),
                    ],
                }],
            ),
            GalleryFixture::static_variants(
                GallerySurface::Segment,
                "status_cost",
                "Session Cost Segment",
                vec![GalleryVariantSpec {
                    label: "active session".to_owned(),
                    body_lines: vec!["cost: $0.14 | turns: 6 | cache: 78%".to_owned()],
                    expanded_lines: vec![
                        "cost: $0.14 | turns: 6 | cache_read: 28k | output: 3.2k".to_owned(),
                    ],
                }],
            ),
        ];
        for fixture in builtins {
            drop(catalog.register(fixture));
        }
        catalog
    }

    /// Register or replace a fixture, enforcing all per-field, per-fixture, and catalog-total
    /// byte and count limits fail-closed (`CS-37`).
    pub fn register(&mut self, fixture: GalleryFixture) -> Result<(), DevToolsError> {
        let new_usage = fixture.validate_with_limits(&self.limits)?;
        let key = (fixture.surface, fixture.id.clone());
        let old_usage = self.usage_by_key.get(&key).copied().unwrap_or_default();
        let replacing = self.fixtures.contains_key(&key);

        let next_len = if replacing {
            self.fixtures.len()
        } else {
            self.fixtures.len().saturating_add(1)
        };
        check_budget("gallery_fixtures", next_len, self.limits.max_fixtures)?;

        let next_bytes = self
            .total_bytes
            .saturating_sub(old_usage.bytes)
            .saturating_add(new_usage.bytes);
        check_budget(
            "gallery_catalog_bytes",
            next_bytes,
            self.limits.max_catalog_bytes,
        )?;

        let next_variants = self
            .total_variants
            .saturating_sub(old_usage.variants)
            .saturating_add(new_usage.variants);
        check_budget(
            "gallery_catalog_variants",
            next_variants,
            self.limits.max_catalog_variants,
        )?;

        let next_lines = self
            .total_lines
            .saturating_sub(old_usage.lines)
            .saturating_add(new_usage.lines);
        check_budget(
            "gallery_catalog_lines",
            next_lines,
            self.limits.max_catalog_lines,
        )?;

        self.fixtures.insert(key.clone(), fixture);
        self.usage_by_key.insert(key, new_usage);
        self.total_bytes = next_bytes;
        self.total_variants = next_variants;
        self.total_lines = next_lines;
        Ok(())
    }

    /// Total number of registered fixtures across all surfaces.
    pub fn len(&self) -> usize {
        self.fixtures.len()
    }

    /// Returns `true` when the catalog contains no fixtures.
    pub fn is_empty(&self) -> bool {
        self.fixtures.is_empty()
    }

    /// Sorted fixture IDs registered under `surface`.
    pub fn inventory(&self, surface: GallerySurface) -> Vec<&str> {
        self.fixtures
            .iter()
            .filter(|((surf, _), _)| *surf == surface)
            .map(|((_, id), _)| id.as_str())
            .collect()
    }

    /// Borrow all fixtures belonging to `surface` in deterministic ID order.
    pub fn fixtures_for_surface(&self, surface: GallerySurface) -> Vec<&GalleryFixture> {
        self.fixtures
            .iter()
            .filter(|((surf, _), _)| *surf == surface)
            .map(|(_, fixture)| fixture)
            .collect()
    }

    /// Look up one fixture by `(surface, id)`.
    pub fn get(&self, surface: GallerySurface, id: &str) -> Option<&GalleryFixture> {
        self.fixtures.get(&(surface, id.to_owned()))
    }
}
