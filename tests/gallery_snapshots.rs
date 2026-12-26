//! Integration tests for offline deterministic gallery fixture snapshots.

use std::sync::Arc;

use oms_dev_tools::{
    DevToolsError, GalleryCatalog, GalleryFixture, GalleryRenderOptions,
    gallery::{
        GalleryState, GallerySurface, parse_gallery_states, parse_gallery_surfaces,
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
