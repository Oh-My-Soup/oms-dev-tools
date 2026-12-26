//! Offline deterministic visual renderer gallery (`oms gallery`).
//!
//! Renders built-in and custom tool, composer, and status-line segment fixtures across
//! every lifecycle state using an injected [`oms_sdk::Clock`] (`CS-51`, `CS-52`) with
//! zero network access.

pub mod catalog;
pub mod snapshot;

pub use self::{
    catalog::{
        GALLERY_STATES, GALLERY_SURFACES, GalleryCatalog, GalleryFixture, GalleryState,
        GallerySurface, GalleryVariantSpec, MAX_GALLERY_FIXTURES, parse_gallery_states,
        parse_gallery_surfaces,
    },
    snapshot::{
        DEFAULT_GALLERY_WIDTH, GalleryRenderOptions, GallerySectionSnapshot, GallerySnapshotSet,
        GalleryVariantSnapshot, MAX_GALLERY_WIDTH, MIN_GALLERY_WIDTH, render_gallery_snapshots,
    },
};
