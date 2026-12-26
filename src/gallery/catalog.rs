//! Curated fixture catalog for the offline visual renderer gallery.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{error::DevToolsError, num::usize_to_u64_sat};

/// Maximum fixtures permitted in a single [`GalleryCatalog`] (`CS-37`).
pub const MAX_GALLERY_FIXTURES: usize = 512;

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
}

/// Registry of offline visual fixtures ordered deterministically by `(surface, id)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GalleryCatalog {
    fixtures: BTreeMap<(GallerySurface, String), GalleryFixture>,
}

impl GalleryCatalog {
    /// Create an empty gallery catalog.
    pub fn new() -> Self {
        Self::default()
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
            let key = (fixture.surface, fixture.id.clone());
            catalog.fixtures.insert(key, fixture);
        }
        catalog
    }

    /// Register or replace a fixture, enforcing [`MAX_GALLERY_FIXTURES`] (`CS-37`).
    pub fn register(&mut self, fixture: GalleryFixture) -> Result<(), DevToolsError> {
        if fixture.id.trim().is_empty() {
            return Err(DevToolsError::InvalidConfig {
                field: "fixture.id",
                reason: "fixture id must not be empty".to_owned(),
            });
        }
        let key = (fixture.surface, fixture.id.clone());
        let next_len = if self.fixtures.contains_key(&key) {
            self.fixtures.len()
        } else {
            self.fixtures.len().saturating_add(1)
        };
        if next_len > MAX_GALLERY_FIXTURES {
            return Err(DevToolsError::BudgetExceeded {
                resource: "gallery_fixtures",
                observed: usize_to_u64_sat(next_len),
                max: usize_to_u64_sat(MAX_GALLERY_FIXTURES),
            });
        }
        self.fixtures.insert(key, fixture);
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
