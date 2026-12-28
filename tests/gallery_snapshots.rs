//! Integration tests for offline deterministic gallery fixture snapshots.

use std::sync::Arc;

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
