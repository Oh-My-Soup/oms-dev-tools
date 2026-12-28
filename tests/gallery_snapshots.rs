//! Integration tests for offline deterministic gallery fixture snapshots.

use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use oms_dev_tools::{
    DevToolsError, GalleryCatalog, GalleryCatalogLimits, GalleryFixture, GalleryRenderOptions,
    gallery::{
        GalleryState, GallerySurface, GalleryVariantSpec, MAX_GALLERY_ARGS_BYTES,
        MAX_GALLERY_ARGS_DEPTH, MAX_GALLERY_FIXTURE_ID_BYTES, MAX_GALLERY_LABEL_BYTES,
        MAX_GALLERY_LINE_BYTES, MAX_GALLERY_LINES_PER_VARIANT, MAX_GALLERY_OUTPUT_BYTES,
        MAX_GALLERY_VARIANTS_PER_FIXTURE, parse_gallery_states, parse_gallery_surfaces,
        render_gallery_snapshots,
    },
};
use oms_sdk::{Clock, FixedClock};
use serde::de::{
    self, DeserializeSeed, Deserializer, IntoDeserializer, MapAccess, SeqAccess, Visitor,
    value::Error as DeValueError,
};
use serde_json::json;

#[test]
fn gallery_catalog_renders_deterministic_offline_snapshots_under_fixed_clock() {
    let mut catalog = GalleryCatalog::with_builtin_fixtures();
    catalog
        .register(GalleryFixture::tool(
            "custom_tool",
            "Injected \x1b[31mLabel\u{202E}",
            json!({ "partial": true }),
            json!({ "path": "demo.txt" }),
            "line 1\nline 2\nline 3\nline 4",
            "Error: \x1b]0;spoof\x07failed",
        ))
        .expect("register custom fixture");

    let clock = Arc::new(FixedClock::new(1_700_000_000_000));
    let clock_dyn: Arc<dyn Clock> = Arc::<FixedClock>::clone(&clock);
    let options = GalleryRenderOptions::new(Arc::clone(&clock_dyn));
    let snap_a = render_gallery_snapshots(&catalog, &options).expect("render a");
    let snap_b = render_gallery_snapshots(&catalog, &options).expect("render b");

    assert_eq!(snap_a.snapshot_digest, snap_b.snapshot_digest);
    assert_eq!(snap_a.to_text(), snap_b.to_text());
    assert_eq!(snap_a.rendered_at_unix_ms, 1_700_000_000_000);
    assert!(snap_a.sections.len() >= 10);

    // Control sequences and bidi overrides must be stripped from rendered output.
    let rendered_text = snap_a.to_text();
    assert!(!rendered_text.contains('\x1b'));
    assert!(!rendered_text.contains('\u{202E}'));
    assert!(rendered_text.contains("custom_tool"));

    // Advancing injected clock changes timestamp and digest deterministically.
    clock.advance_ms(1_000);
    let snap_later = render_gallery_snapshots(&catalog, &options).expect("render later");
    assert_ne!(snap_a.snapshot_digest, snap_later.snapshot_digest);

    // Unknown tool filter fails closed.
    let mut bad_filter = GalleryRenderOptions::new(clock);
    bad_filter.tool_filter = Some("nonexistent_presenter".to_owned());
    assert!(matches!(
        render_gallery_snapshots(&catalog, &bad_filter),
        Err(DevToolsError::UnknownIdentifier { kind: "tool", .. })
    ));
}

#[test]
fn gallery_parsers_preserve_product_order_and_accept_display_aliases() {
    let surfaces = parse_gallery_surfaces(&["segment", "tool"]).expect("surfaces");
    assert_eq!(
        surfaces,
        vec![GallerySurface::Tool, GallerySurface::Segment]
    );

    let all_surfaces = parse_gallery_surfaces(&["all"]).expect("all surfaces");
    assert_eq!(
        all_surfaces,
        vec![
            GallerySurface::Tool,
            GallerySurface::Composer,
            GallerySurface::Segment
        ]
    );
    assert!(parse_gallery_surfaces(&["unknown"]).is_err());

    let states = parse_gallery_states(&["failed", "streaming args", "done"]).expect("states");
    assert_eq!(
        states,
        vec![
            GalleryState::Streaming,
            GalleryState::Success,
            GalleryState::Error
        ]
    );
    assert!(parse_gallery_states(&["bogus"]).is_err());
}

#[test]
fn gallery_catalog_enforces_fixture_cap_and_renders_expanded_and_ansi_modes() {
    let mut catalog = GalleryCatalog::with_builtin_fixtures();
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
    let mut options = GalleryRenderOptions::new(clock);
    options.expanded = true;
    options.plain = false;
    options.tool_filter = Some("read".to_owned());
    options.surfaces = vec![GallerySurface::Tool];

    let rendered = render_gallery_snapshots(&catalog, &options).expect("render ansi expanded");
    assert_eq!(rendered.sections.len(), 1);
    assert!(rendered.to_text().contains("\x1b[1;36m"));

    // Empty fixture ID fails closed.
    assert!(matches!(
        catalog.register(GalleryFixture::tool(
            "   ",
            "Blank",
            json!({}),
            json!({}),
            "",
            "",
        )),
        Err(DevToolsError::InvalidConfig {
            field: "fixture.id",
            ..
        })
    ));
}

#[test]
fn gallery_catalog_enforces_per_field_per_fixture_and_catalog_total_bounds_at_registration() {
    let mut catalog = GalleryCatalog::new();

    // Oversized ID and NUL in ID.
    assert!(matches!(
        catalog.register(GalleryFixture::tool(
            "i".repeat(MAX_GALLERY_FIXTURE_ID_BYTES + 1),
            "ok",
            json!({}),
            json!({}),
            "",
            "",
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_id_bytes",
            ..
        })
    ));
    assert!(matches!(
        catalog.register(GalleryFixture::tool(
            "bad\0id",
            "ok",
            json!({}),
            json!({}),
            "",
            "",
        )),
        Err(DevToolsError::InvalidConfig {
            field: "fixture.id",
            ..
        })
    ));

    // Oversized label.
    assert!(matches!(
        catalog.register(GalleryFixture::tool(
            "ok_id",
            "l".repeat(MAX_GALLERY_LABEL_BYTES + 1),
            json!({}),
            json!({}),
            "",
            "",
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_label_bytes",
            ..
        })
    ));

    // Oversized args & deeply nested args JSON.
    assert!(matches!(
        catalog.register(GalleryFixture::tool(
            "big_args",
            "Big Args",
            json!({}),
            json!({ "blob": "a".repeat(MAX_GALLERY_ARGS_BYTES) }),
            "",
            "",
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_args_bytes",
            ..
        })
    ));
    let mut nested = json!("leaf");
    for _ in 0..=MAX_GALLERY_ARGS_DEPTH {
        nested = json!([nested]);
    }
    assert!(matches!(
        catalog.register(GalleryFixture::tool(
            "deep_args",
            "Deep Args",
            json!({}),
            nested,
            "",
            "",
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_args_depth",
            ..
        })
    ));

    // Oversized output bytes.
    assert!(matches!(
        catalog.register(GalleryFixture::tool(
            "big_output",
            "Big Output",
            json!({}),
            json!({}),
            "o".repeat(MAX_GALLERY_OUTPUT_BYTES + 1),
            "",
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_output_bytes",
            ..
        })
    ));

    // Too many variants, too many lines per variant, oversized line bytes.
    let too_many_variants: Vec<GalleryVariantSpec> = (0..=MAX_GALLERY_VARIANTS_PER_FIXTURE)
        .map(|idx| GalleryVariantSpec {
            label: format!("v{idx}"),
            body_lines: vec!["line".to_owned()],
            expanded_lines: Vec::new(),
        })
        .collect();
    assert!(matches!(
        catalog.register(GalleryFixture::static_variants(
            GallerySurface::Composer,
            "many_variants",
            "Many Variants",
            too_many_variants,
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_variants",
            ..
        })
    ));

    let too_many_lines = vec!["x".to_owned(); MAX_GALLERY_LINES_PER_VARIANT + 1];
    assert!(matches!(
        catalog.register(GalleryFixture::static_variants(
            GallerySurface::Composer,
            "many_lines",
            "Many Lines",
            vec![GalleryVariantSpec {
                label: "v0".to_owned(),
                body_lines: too_many_lines,
                expanded_lines: Vec::new(),
            }],
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_variant_lines",
            ..
        })
    ));

    assert!(matches!(
        catalog.register(GalleryFixture::static_variants(
            GallerySurface::Segment,
            "long_line",
            "Long Line",
            vec![GalleryVariantSpec {
                label: "v0".to_owned(),
                body_lines: vec!["x".repeat(MAX_GALLERY_LINE_BYTES + 1)],
                expanded_lines: Vec::new(),
            }],
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_line_bytes",
            ..
        })
    ));

    // Per-fixture total bytes, catalog total bytes, catalog variants, catalog lines, and replacement accounting.
    let tight = GalleryCatalogLimits {
        max_fixtures: 4,
        max_fixture_bytes: 120,
        max_catalog_bytes: 180,
        max_catalog_variants: 2,
        max_catalog_lines: 3,
        ..Default::default()
    };
    let mut bounded = GalleryCatalog::with_limits(tight).expect("valid tight limits");

    // Per-fixture total byte cap (> 120 bytes even though each individual field is small).
    assert!(matches!(
        bounded.register(GalleryFixture::tool(
            "too_heavy",
            "Heavy",
            json!({ "k": "a".repeat(50) }),
            json!({ "k": "b".repeat(50) }),
            "c".repeat(40),
            "",
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_bytes",
            ..
        })
    ));

    bounded
        .register(GalleryFixture::tool(
            "first",
            "First",
            json!({}),
            json!({}),
            "a".repeat(80),
            "",
        ))
        .expect("first fits");
    let first_bytes = bounded.total_bytes();
    assert!(first_bytes > 80 && first_bytes <= 120);

    // Replacing `first` subtracts old bytes rather than double-counting.
    bounded
        .register(GalleryFixture::tool(
            "first",
            "First",
            json!({}),
            json!({}),
            "b".repeat(80),
            "",
        ))
        .expect("replace fits without double counting");
    assert_eq!(bounded.total_bytes(), first_bytes);

    // Second fixture pushing total catalog bytes over 180 fails closed.
    assert!(matches!(
        bounded.register(GalleryFixture::tool(
            "second",
            "Second",
            json!({}),
            json!({}),
            "c".repeat(80),
            "",
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_catalog_bytes",
            ..
        })
    ));

    // Catalog variant and line totals enforced across fixtures.
    bounded
        .register(GalleryFixture::static_variants(
            GallerySurface::Composer,
            "comp1",
            "C1",
            vec![GalleryVariantSpec {
                label: "v1".to_owned(),
                body_lines: vec!["l1".to_owned(), "l2".to_owned()],
                expanded_lines: Vec::new(),
            }],
        ))
        .expect("comp1 fits");
    assert!(matches!(
        bounded.register(GalleryFixture::static_variants(
            GallerySurface::Composer,
            "comp2",
            "C2",
            vec![GalleryVariantSpec {
                label: "v2".to_owned(),
                body_lines: vec!["l3".to_owned(), "l4".to_owned()],
                expanded_lines: Vec::new(),
            }],
        )),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_catalog_lines",
            ..
        })
    ));
}

#[test]
fn gallery_renderer_sanitizes_before_truncation_and_renders_incrementally_within_width() {
    let mut catalog = GalleryCatalog::new();

    // Leading ANSI escapes (150 bytes > width=40) MUST be stripped BEFORE column truncation so
    // the visible text survives cleanly, and escape sequences crossing the truncation boundary
    // must never leak partial control bytes.
    let leading_ansi = "\x1b[31m".repeat(30);
    let boundary_payload = format!(
        "{leading_ansi}VISIBLE_AFTER_ESCAPES\x1b]0;spoof-title\x07\u{202E}{}",
        "z".repeat(200)
    );
    let mut multi_lines = Vec::new();
    for idx in 1..=20 {
        multi_lines.push(format!(
            "\x1b[32mLINE_{idx:02}_START\x1b[0m\u{202E}_{}",
            "y".repeat(80)
        ));
    }

    catalog
        .register(GalleryFixture::tool(
            "ansi_tool",
            "Ansi\x1b[31mLabel\u{202E}",
            json!({ "stream": format!("\u{202E}{}", "s".repeat(2_000)) }),
            json!({ "arg": format!("\u{202E}{}", "a".repeat(2_000)) }),
            multi_lines.join("\n"),
            format!("{leading_ansi}ERR_VISIBLE_{}", "e".repeat(120)),
        ))
        .expect("register ansi tool");

    catalog
        .register(GalleryFixture::static_variants(
            GallerySurface::Composer,
            "ansi_composer",
            "Ansi Composer",
            vec![GalleryVariantSpec {
                label: format!("{leading_ansi}VAR_LABEL"),
                body_lines: vec![boundary_payload],
                expanded_lines: Vec::new(),
            }],
        ))
        .expect("register ansi composer");

    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));
    let mut options = GalleryRenderOptions::new(clock);
    options.width = 40;
    options.plain = true;
    options.expanded = false;

    let rendered = render_gallery_snapshots(&catalog, &options).expect("render collapsed");
    let text = rendered.to_text();

    assert!(!text.contains('\x1b'));
    assert!(!text.contains('\u{202E}'));
    assert!(!text.contains('\x07'));
    assert!(!text.contains("[31m"));
    assert!(!text.contains("spoof-title"));
    assert!(text.contains("VISIBLE_AFTER_ESCAPES"));
    assert!(text.contains("VAR_LABEL"));
    assert!(text.contains("ERR_VISIBLE_"));
    assert!(text.contains("LINE_01_START"));
    assert!(text.contains("... (+17 more lines)"));
    assert!(!text.contains("LINE_04_START"));

    for section in &rendered.sections {
        for line in &section.lines {
            assert!(
                line.chars().count() <= 40,
                "rendered line exceeded 40 columns ({}): `{line}`",
                line.chars().count()
            );
        }
    }

    // Expanded mode keeps 16 lines and counts the remaining 4 omitted lines incrementally.
    options.expanded = true;
    let expanded = render_gallery_snapshots(&catalog, &options).expect("render expanded");
    let expanded_text = expanded.to_text();
    assert!(expanded_text.contains("LINE_16_START"));
    assert!(expanded_text.contains("... (+4 more lines)"));
    assert!(!expanded_text.contains("LINE_17_START"));
}

#[test]
fn gallery_renderer_canonicalizes_duplicate_states_and_surfaces_before_allocation() {
    let catalog = GalleryCatalog::with_builtin_fixtures();
    let clock: Arc<dyn Clock> = Arc::new(FixedClock::new(1_700_000_000_000));

    let mut canonical = GalleryRenderOptions::new(Arc::clone(&clock));
    canonical.surfaces = vec![GallerySurface::Tool];
    canonical.tool_filter = Some("read".to_owned());
    canonical.states = vec![GalleryState::Streaming, GalleryState::Error];
    let expected = render_gallery_snapshots(&catalog, &canonical).expect("canonical render");

    let mut duplicated = GalleryRenderOptions::new(Arc::clone(&clock));
    duplicated.surfaces = vec![GallerySurface::Tool; 50_000];
    duplicated.tool_filter = Some("read".to_owned());
    duplicated.states = (0..50_000)
        .map(|idx| {
            if idx % 2 == 0 {
                GalleryState::Error
            } else {
                GalleryState::Streaming
            }
        })
        .collect();
    let actual = render_gallery_snapshots(&catalog, &duplicated).expect("deduplicated render");

    assert_eq!(actual.sections.len(), 1);
    assert_eq!(actual.sections[0].variants.len(), 2);
    assert_eq!(actual.sections[0].variants[0].label, "streaming args");
    assert_eq!(actual.sections[0].variants[1].label, "failed");
    assert_eq!(actual.snapshot_digest, expected.snapshot_digest);
    assert_eq!(actual.to_text(), expected.to_text());

    // Massive repetition across all 4 states collapses to exactly 4 canonical variants.
    let mut all_duplicated = GalleryRenderOptions::new(Arc::clone(&clock));
    all_duplicated.tool_filter = Some("read".to_owned());
    all_duplicated.surfaces = vec![GallerySurface::Tool];
    all_duplicated.states = [
        GalleryState::Error,
        GalleryState::Success,
        GalleryState::Progress,
        GalleryState::Streaming,
    ]
    .into_iter()
    .cycle()
    .take(40_000)
    .collect();
    let all_rendered =
        render_gallery_snapshots(&catalog, &all_duplicated).expect("all states dedup");
    assert_eq!(all_rendered.sections[0].variants.len(), 4);
    let mut default_read = GalleryRenderOptions::new(clock);
    default_read.surfaces = vec![GallerySurface::Tool];
    default_read.tool_filter = Some("read".to_owned());
    let default_rendered =
        render_gallery_snapshots(&catalog, &default_read).expect("default read render");
    assert_eq!(
        all_rendered.snapshot_digest,
        default_rendered.snapshot_digest
    );
}

struct CountingCatalogDeserializer {
    total_entries: usize,
    pulled: Arc<AtomicUsize>,
    deserialized: Arc<AtomicUsize>,
    as_map: bool,
    mismatch_key: bool,
}

struct CountingCatalogMapAccess {
    total_entries: usize,
    pulled: Arc<AtomicUsize>,
    deserialized: Arc<AtomicUsize>,
    as_map: bool,
    mismatch_key: bool,
    yielded: bool,
}

struct CountingFixturesDeserializer {
    total_entries: usize,
    pulled: Arc<AtomicUsize>,
    deserialized: Arc<AtomicUsize>,
    as_map: bool,
    mismatch_key: bool,
}

struct CountingFixtureSeqAccess {
    next_idx: usize,
    total_entries: usize,
    pulled: Arc<AtomicUsize>,
    deserialized: Arc<AtomicUsize>,
}

struct CountingFixtureMapAccess {
    next_idx: usize,
    total_entries: usize,
    pulled: Arc<AtomicUsize>,
    deserialized: Arc<AtomicUsize>,
    mismatch_key: bool,
    current_idx: usize,
}

struct TrackingJsonDeserializer {
    value: serde_json::Value,
    deserialized: Arc<AtomicUsize>,
}

impl<'de> Deserializer<'de> for TrackingJsonDeserializer {
    type Error = DeValueError;

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }

    fn deserialize_any<V>(self, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        self.deserialized.fetch_add(1, Ordering::SeqCst);
        self.value
            .deserialize_any(visitor)
            .map_err(|err| de::Error::custom(err.to_string()))
    }
}

impl<'de> Deserializer<'de> for CountingCatalogDeserializer {
    type Error = DeValueError;

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }

    fn deserialize_any<V>(self, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        visitor.visit_map(CountingCatalogMapAccess {
            total_entries: self.total_entries,
            pulled: self.pulled,
            deserialized: self.deserialized,
            as_map: self.as_map,
            mismatch_key: self.mismatch_key,
            yielded: false,
        })
    }
}

impl<'de> MapAccess<'de> for CountingCatalogMapAccess {
    type Error = DeValueError;

    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
    where
        K: DeserializeSeed<'de>,
    {
        if self.yielded {
            return Ok(None);
        }
        self.yielded = true;
        seed.deserialize("fixtures".into_deserializer()).map(Some)
    }

    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
    where
        V: DeserializeSeed<'de>,
    {
        seed.deserialize(CountingFixturesDeserializer {
            total_entries: self.total_entries,
            pulled: Arc::clone(&self.pulled),
            deserialized: Arc::clone(&self.deserialized),
            as_map: self.as_map,
            mismatch_key: self.mismatch_key,
        })
    }
}

impl<'de> Deserializer<'de> for CountingFixturesDeserializer {
    type Error = DeValueError;

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }

    fn deserialize_any<V>(self, visitor: V) -> Result<V::Value, Self::Error>
    where
        V: Visitor<'de>,
    {
        if self.as_map {
            visitor.visit_map(CountingFixtureMapAccess {
                next_idx: 0,
                total_entries: self.total_entries,
                pulled: self.pulled,
                deserialized: self.deserialized,
                mismatch_key: self.mismatch_key,
                current_idx: 0,
            })
        } else {
            visitor.visit_seq(CountingFixtureSeqAccess {
                next_idx: 0,
                total_entries: self.total_entries,
                pulled: self.pulled,
                deserialized: self.deserialized,
            })
        }
    }
}

fn fixture_json_value(idx: usize) -> serde_json::Value {
    json!({
        "id": format!("fx_{idx:05}"),
        "surface": "tool",
        "label": "Tool",
        "args": {},
        "success_output": "ok",
        "error_output": "",
        "variants": []
    })
}

impl<'de> SeqAccess<'de> for CountingFixtureSeqAccess {
    type Error = DeValueError;

    fn next_element_seed<T>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error>
    where
        T: DeserializeSeed<'de>,
    {
        if self.next_idx >= self.total_entries {
            return Ok(None);
        }
        let idx = self.next_idx;
        self.next_idx += 1;
        self.pulled.fetch_add(1, Ordering::SeqCst);
        seed.deserialize(TrackingJsonDeserializer {
            value: fixture_json_value(idx),
            deserialized: Arc::clone(&self.deserialized),
        })
        .map(Some)
    }
}

impl<'de> MapAccess<'de> for CountingFixtureMapAccess {
    type Error = DeValueError;

    fn next_key_seed<K>(&mut self, seed: K) -> Result<Option<K::Value>, Self::Error>
    where
        K: DeserializeSeed<'de>,
    {
        if self.next_idx >= self.total_entries {
            return Ok(None);
        }
        self.current_idx = self.next_idx;
        self.next_idx += 1;
        self.pulled.fetch_add(1, Ordering::SeqCst);
        let key_id = if self.mismatch_key {
            format!("wrong_{:05}", self.current_idx)
        } else {
            format!("fx_{:05}", self.current_idx)
        };
        seed.deserialize(TrackingJsonDeserializer {
            value: json!(["tool", key_id]),
            deserialized: Arc::clone(&self.deserialized),
        })
        .map(Some)
    }

    fn next_value_seed<V>(&mut self, seed: V) -> Result<V::Value, Self::Error>
    where
        V: DeserializeSeed<'de>,
    {
        let value = fixture_json_value(self.current_idx);
        seed.deserialize(value)
            .map_err(|err| de::Error::custom(err.to_string()))
    }
}

#[test]
fn gallery_raw_catalog_deserialization_enforces_limits_streaming_before_allocation() {
    // 1. Built-in catalog round-trips losslessly through JSON with exact usage accounting.
    let builtins = GalleryCatalog::with_builtin_fixtures();
    let encoded = serde_json::to_string(&builtins).expect("serialize gallery catalog to json");
    let decoded: GalleryCatalog =
        serde_json::from_str(&encoded).expect("deserialize gallery catalog from json");
    assert_eq!(decoded, builtins);
    assert_eq!(decoded.total_bytes(), builtins.total_bytes());
    assert_eq!(decoded.total_variants(), builtins.total_variants());
    assert_eq!(decoded.total_lines(), builtins.total_lines());

    // 2. Streaming custom deserializer proof (sequence AND legacy map formats): with a stream
    //    advertising 100,000 fixtures and `max_fixtures = 2`, deserialization fails closed after
    //    deserializing ONLY the 2 permitted entries — entry #3 is rejected BEFORE deserialization.
    let tight_limits = GalleryCatalogLimits {
        max_fixtures: 2,
        max_id_bytes: 16,
        max_label_bytes: 24,
        max_variants_per_fixture: 1,
        max_lines_per_variant: 2,
        max_line_bytes: 16,
        max_args_bytes: 32,
        max_args_depth: 2,
        max_output_bytes: 32,
        max_fixture_bytes: 64,
        max_catalog_bytes: 96,
        max_catalog_variants: 2,
        max_catalog_lines: 3,
    };

    let seq_pulled = Arc::new(AtomicUsize::new(0));
    let seq_deserialized = Arc::new(AtomicUsize::new(0));
    let seq_de = CountingCatalogDeserializer {
        total_entries: 100_000,
        pulled: Arc::clone(&seq_pulled),
        deserialized: Arc::clone(&seq_deserialized),
        as_map: false,
        mismatch_key: false,
    };
    let seq_err = GalleryCatalog::deserialize_with_limits(seq_de, tight_limits)
        .expect_err("seq stream exceeding max_fixtures must fail closed");
    assert!(seq_err.to_string().contains("gallery_fixtures"));
    assert_eq!(seq_pulled.load(Ordering::SeqCst), 3);
    assert_eq!(
        seq_deserialized.load(Ordering::SeqCst),
        2,
        "entry #3 must be rejected before invoking its deserializer"
    );

    let map_pulled = Arc::new(AtomicUsize::new(0));
    let map_deserialized = Arc::new(AtomicUsize::new(0));
    let map_de = CountingCatalogDeserializer {
        total_entries: 100_000,
        pulled: Arc::clone(&map_pulled),
        deserialized: Arc::clone(&map_deserialized),
        as_map: true,
        mismatch_key: false,
    };
    let map_err = GalleryCatalog::deserialize_with_limits(map_de, tight_limits)
        .expect_err("map stream exceeding max_fixtures must fail closed");
    assert!(map_err.to_string().contains("gallery_fixtures"));
    assert_eq!(map_pulled.load(Ordering::SeqCst), 3);
    assert_eq!(
        map_deserialized.load(Ordering::SeqCst),
        2,
        "map key #3 must be rejected before invoking its deserializer"
    );

    // Valid legacy map format round-trips cleanly and rejects mismatched map keys.
    let valid_map_de = CountingCatalogDeserializer {
        total_entries: 2,
        pulled: Arc::new(AtomicUsize::new(0)),
        deserialized: Arc::new(AtomicUsize::new(0)),
        as_map: true,
        mismatch_key: false,
    };
    let from_map = GalleryCatalog::deserialize_with_limits(valid_map_de, tight_limits)
        .expect("bounded legacy map deserializes");
    assert_eq!(from_map.len(), 2);

    let mismatched_map_de = CountingCatalogDeserializer {
        total_entries: 1,
        pulled: Arc::new(AtomicUsize::new(0)),
        deserialized: Arc::new(AtomicUsize::new(0)),
        as_map: true,
        mismatch_key: true,
    };
    assert!(
        GalleryCatalog::deserialize_with_limits(mismatched_map_de, tight_limits)
            .expect_err("mismatched map key fails")
            .to_string()
            .contains("catalog map key does not match")
    );

    // 3. Raw JSON deserialization enforces every field, fixture, and catalog cap with typed errors.
    let too_many_json = json!({
        "fixtures": [
            fixture_json_value(0),
            fixture_json_value(1),
            fixture_json_value(2)
        ]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(&too_many_json, tight_limits),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixtures",
            ..
        })
    ));

    let oversized_id_json = json!({
        "fixtures": [{
            "id": "i".repeat(17),
            "surface": "tool",
            "label": "ok",
            "args": {}
        }]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(&oversized_id_json, tight_limits),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_id_bytes",
            ..
        })
    ));

    let deep_args_json = json!({
        "fixtures": [{
            "id": "deep",
            "surface": "tool",
            "label": "ok",
            "args": [[["too_deep"]]]
        }]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(&deep_args_json, tight_limits),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_args_depth",
            ..
        })
    ));

    let big_args_json = json!({
        "fixtures": [{
            "id": "big",
            "surface": "tool",
            "label": "ok",
            "args": { "blob": "a".repeat(40) }
        }]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(&big_args_json, tight_limits),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_args_bytes",
            ..
        })
    ));

    let too_many_variants_json = json!({
        "fixtures": [{
            "id": "comp",
            "surface": "composer",
            "label": "C",
            "variants": [
                { "label": "v0", "body_lines": ["a"] },
                { "label": "v1", "body_lines": ["b"] }
            ]
        }]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(&too_many_variants_json, tight_limits),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_variants",
            ..
        })
    ));

    let too_many_catalog_lines_json = json!({
        "fixtures": [
            {
                "id": "c1",
                "surface": "composer",
                "label": "C1",
                "variants": [{ "label": "v1", "body_lines": ["a", "b"] }]
            },
            {
                "id": "c2",
                "surface": "composer",
                "label": "C2",
                "variants": [{ "label": "v2", "body_lines": ["c", "d"] }]
            }
        ]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(&too_many_catalog_lines_json, tight_limits),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_catalog_lines",
            ..
        })
    ));

    let over_catalog_bytes_json = json!({
        "fixtures": [
            {
                "id": "f1",
                "surface": "tool",
                "label": "F1",
                "args": {},
                "success_output": "a".repeat(30),
                "error_output": "b".repeat(20)
            },
            {
                "id": "f2",
                "surface": "tool",
                "label": "F2",
                "args": {},
                "success_output": "c".repeat(30),
                "error_output": "d".repeat(20)
            }
        ]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_slice_with_limits(
            over_catalog_bytes_json.as_bytes(),
            tight_limits,
        ),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_catalog_bytes",
            ..
        })
    ));

    let duplicate_json = json!({
        "fixtures": [fixture_json_value(0), fixture_json_value(0)]
    })
    .to_string();
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(&duplicate_json, tight_limits),
        Err(DevToolsError::InvalidConfig {
            field: "fixtures",
            ..
        })
    ));

    // 4. Direct serde_json::from_str::<GalleryFixture> and GalleryVariantSpec enforce default bounds.
    let huge_fixture_json = json!({
        "id": "x".repeat(MAX_GALLERY_FIXTURE_ID_BYTES + 1),
        "surface": "tool",
        "label": "ok",
        "args": {}
    })
    .to_string();
    assert!(serde_json::from_str::<GalleryFixture>(&huge_fixture_json).is_err());

    let huge_variant_json = json!({
        "label": "v0",
        "body_lines": vec!["x"; MAX_GALLERY_LINES_PER_VARIANT + 1]
    })
    .to_string();
    assert!(serde_json::from_str::<GalleryVariantSpec>(&huge_variant_json).is_err());

    // 5. Duplicate keys inside `args` / `streaming_args` are rejected fail-closed so catalog byte
    //    accounting and JSON round-trip `PartialEq` remain strictly consistent.
    let dup_args_json =
        r#"{"fixtures":[{"id":"dup_k","surface":"tool","label":"Dup","args":{"k":1,"k":2}}]}"#;
    assert!(matches!(
        GalleryCatalog::from_json_str_with_limits(dup_args_json, tight_limits),
        Err(DevToolsError::InvalidConfig {
            field: "fixture.args",
            ..
        })
    ));
}

struct CountingStreamingReader {
    prefix: Vec<u8>,
    repeat_byte: u8,
    repeat_remaining: usize,
    suffix: Vec<u8>,
    prefix_pos: usize,
    suffix_pos: usize,
    bytes_read: Arc<AtomicUsize>,
}

impl CountingStreamingReader {
    fn new(
        prefix: &[u8],
        repeat_byte: u8,
        repeat_len: usize,
        suffix: &[u8],
        bytes_read: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            prefix: prefix.to_vec(),
            repeat_byte,
            repeat_remaining: repeat_len,
            suffix: suffix.to_vec(),
            prefix_pos: 0,
            suffix_pos: 0,
            bytes_read,
        }
    }
}

impl io::Read for CountingStreamingReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let mut written = 0usize;
        while written < buf.len() {
            if self.prefix_pos < self.prefix.len() {
                let take = (buf.len() - written).min(self.prefix.len() - self.prefix_pos);
                buf[written..written + take]
                    .copy_from_slice(&self.prefix[self.prefix_pos..self.prefix_pos + take]);
                self.prefix_pos += take;
                written += take;
            } else if self.repeat_remaining > 0 {
                let take = (buf.len() - written).min(self.repeat_remaining);
                buf[written..written + take].fill(self.repeat_byte);
                self.repeat_remaining -= take;
                written += take;
            } else if self.suffix_pos < self.suffix.len() {
                let take = (buf.len() - written).min(self.suffix.len() - self.suffix_pos);
                buf[written..written + take]
                    .copy_from_slice(&self.suffix[self.suffix_pos..self.suffix_pos + take]);
                self.suffix_pos += take;
                written += take;
            } else {
                break;
            }
        }
        self.bytes_read.fetch_add(written, Ordering::SeqCst);
        Ok(written)
    }
}

#[test]
fn gallery_json_reader_aborts_escaped_strings_unknown_keys_and_giant_numbers_before_scratch_growth()
{
    let tight = GalleryCatalogLimits {
        max_fixtures: 4,
        max_id_bytes: 32,
        max_label_bytes: 32,
        max_variants_per_fixture: 2,
        max_lines_per_variant: 4,
        max_line_bytes: 32,
        max_args_bytes: 64,
        max_args_depth: 3,
        max_output_bytes: 64,
        max_fixture_bytes: 128,
        max_catalog_bytes: 256,
        max_catalog_variants: 4,
        max_catalog_lines: 8,
    };

    // 1. Multi-MiB escaped string (`\n` forces `serde_json` scratch buffering) halts within
    //    O(max_fixture_bytes) bytes read instead of buffering 10 MiB.
    let escaped_read = Arc::new(AtomicUsize::new(0));
    let escaped_stream = CountingStreamingReader::new(
        br#"{"fixtures":[{"id":"x\n"#,
        b'a',
        10 * 1024 * 1024,
        br#"","surface":"tool","label":"ok","args":{}}]}"#,
        Arc::clone(&escaped_read),
    );
    assert!(matches!(
        GalleryCatalog::from_json_reader_with_limits(escaped_stream, tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_json_string_bytes",
            ..
        })
    ));
    assert!(
        escaped_read.load(Ordering::SeqCst) < 4 * 1024,
        "escaped string stream read {} bytes instead of halting early",
        escaped_read.load(Ordering::SeqCst)
    );

    // 2. Multi-MiB unknown object key with escape halts before scratch growth.
    let unknown_key_read = Arc::new(AtomicUsize::new(0));
    let unknown_key_stream = CountingStreamingReader::new(
        br#"{"\n"#,
        b'k',
        10 * 1024 * 1024,
        br#"":1}"#,
        Arc::clone(&unknown_key_read),
    );
    assert!(matches!(
        GalleryCatalog::from_json_reader_with_limits(unknown_key_stream, tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_json_string_bytes",
            ..
        })
    ));
    assert!(
        unknown_key_read.load(Ordering::SeqCst) < 4 * 1024,
        "unknown key stream read {} bytes instead of halting early",
        unknown_key_read.load(Ordering::SeqCst)
    );

    // 3. Multi-MiB JSON number literal (`1.0000...0001`) halts within 512 bytes read.
    let number_read = Arc::new(AtomicUsize::new(0));
    let number_stream = CountingStreamingReader::new(
        br#"{"fixtures":[{"id":"num","surface":"tool","label":"ok","args":1."#,
        b'0',
        10 * 1024 * 1024,
        b"1}]}",
        Arc::clone(&number_read),
    );
    assert!(matches!(
        GalleryCatalog::from_json_reader_with_limits(number_stream, tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_json_number_bytes",
            ..
        })
    ));
    assert!(
        number_read.load(Ordering::SeqCst) < 512,
        "giant number stream read {} bytes instead of halting at 256 digits",
        number_read.load(Ordering::SeqCst)
    );

    // 4. Deeply nested container bomb (`[[[[...`) halts within 64 bytes read.
    let depth_read = Arc::new(AtomicUsize::new(0));
    let depth_stream = CountingStreamingReader::new(
        br#"{"fixtures":[{"id":"d","surface":"tool","label":"ok","args":"#,
        b'[',
        100_000,
        br#""leaf"]}]}"#,
        Arc::clone(&depth_read),
    );
    assert!(matches!(
        GalleryCatalog::from_json_reader_with_limits(depth_stream, tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_fixture_args_depth",
            ..
        })
    ));
    assert!(
        depth_read.load(Ordering::SeqCst) < 128,
        "deep nesting stream read {} bytes instead of halting immediately",
        depth_read.load(Ordering::SeqCst)
    );

    // 5. Multi-MiB whitespace padding halts within 8 KiB read, and valid escaped strings
    //    (including `\uXXXX` escapes) still round-trip cleanly.
    let ws_read = Arc::new(AtomicUsize::new(0));
    let ws_stream = CountingStreamingReader::new(
        b"",
        b' ',
        10 * 1024 * 1024,
        br#"{"fixtures":[]}"#,
        Arc::clone(&ws_read),
    );
    assert!(matches!(
        GalleryCatalog::from_json_reader_with_limits(ws_stream, tight),
        Err(DevToolsError::BudgetExceeded {
            resource: "gallery_json_bytes",
            ..
        })
    ));
    assert!(ws_read.load(Ordering::SeqCst) < 8 * 1024);

    let unicode_escaped_json = r#"{"fixtures":[{"id":"ok","surface":"tool","label":"A\u0042\u00e9","args":{"msg":"hi\n\"there\""}}]}"#;
    let parsed = GalleryCatalog::from_json_str_with_limits(unicode_escaped_json, tight)
        .expect("valid escaped JSON parses cleanly");
    let fixture = parsed.get(GallerySurface::Tool, "ok").expect("fixture");
    assert_eq!(fixture.label, "ABé");
    assert_eq!(fixture.args, json!({ "msg": "hi\n\"there\"" }));
}
