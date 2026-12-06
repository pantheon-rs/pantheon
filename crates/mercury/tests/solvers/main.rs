//! Integration tests: Linear algebra, linear solves, eigen-decomposition, root
//! finding and implicit functions.
//!
//! One test binary per source category, so CasADi is linked once per
//! category instead of once per file.

mod eigen;
mod implicit;
mod linalg;
mod linalg_dense;
mod linsolve;
mod root;
