//! Integration tests: Tracing, `Function` evaluation and derivatives, compiled
//! code, sparsity and structural analysis.
//!
//! One test binary per source category, so CasADi is linked once per
//! category instead of once per file.

mod diagnostics;
mod directional;
mod function;
mod graph;
mod map;
mod matrix_io;
mod save_load;
mod scalar;
mod sparsity;
mod testing;
mod transforms;
