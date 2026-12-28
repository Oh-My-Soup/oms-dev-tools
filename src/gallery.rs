//! Offline deterministic visual renderer gallery (`oms gallery`).
//!
//! Renders built-in and custom tool, composer, and status-line segment fixtures across
//! every lifecycle state using an injected [`oms_sdk::Clock`] (`CS-51`, `CS-52`) with
//! zero network access.

pub mod catalog;
mod catalog_codec;
mod catalog_json;
mod catalog_reader;
pub mod snapshot;

pub use self::{
    catalog::{
        GALLERY_STATES, GALLERY_SURFACES, GalleryCatalog, GalleryCatalogLimits, GalleryFixture,
        GalleryState, GallerySurface, GalleryVariantSpec, MAX_GALLERY_ARGS_BYTES,
        MAX_GALLERY_ARGS_DEPTH, MAX_GALLERY_CATALOG_BYTES, MAX_GALLERY_CATALOG_LINES,
        MAX_GALLERY_CATALOG_VARIANTS, MAX_GALLERY_FIXTURE_BYTES, MAX_GALLERY_FIXTURE_ID_BYTES,
        MAX_GALLERY_FIXTURES, MAX_GALLERY_LABEL_BYTES, MAX_GALLERY_LINE_BYTES,
        MAX_GALLERY_LINES_PER_VARIANT, MAX_GALLERY_OUTPUT_BYTES, MAX_GALLERY_VARIANTS_PER_FIXTURE,
        parse_gallery_states, parse_gallery_surfaces,
    },
    snapshot::{
        DEFAULT_GALLERY_WIDTH, GalleryRenderOptions, GallerySectionSnapshot, GallerySnapshotSet,
        GalleryVariantSnapshot, MAX_GALLERY_WIDTH, MIN_GALLERY_WIDTH, render_gallery_snapshots,
    },
};
