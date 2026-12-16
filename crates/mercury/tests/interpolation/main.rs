//! Integration tests: Gridded, B-spline, Hermite, parametric, CSV-backed and
//! scattered interpolation.
//!
//! One test binary per source category, so CasADi is linked once per
//! category instead of once per file.

mod atlas_table;
mod interp;
mod interp_bspline;
mod interp_csv;
mod interp_hermite;
mod interp_parametric;
mod scattered;
