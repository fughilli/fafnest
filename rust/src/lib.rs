//! fafnest: Fast As F#$& Nester. Raster nesting of SVG parts on the GPU and all CPU cores, exporting the
//! original full-resolution curves.

pub mod geom;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod job;
pub mod json;
pub mod nest;
pub mod singulate;
pub mod stock;
pub mod svg;
pub mod tree;
