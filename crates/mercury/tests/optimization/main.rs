//! Integration tests: `Opti`, its solvers, scaling and sweeps, and the optimal-
//! control transcriptions.
//!
//! One test binary per source category, so CasADi is linked once per
//! category instead of once per file.

mod birkhoff;
// The brachistochrone example, shared by the transcription tests.
#[path = "../../examples/brachistochrone.rs"]
#[allow(dead_code)] // The example's `main` is unused here.
mod brachistochrone;

mod opti;
mod opti_scaling;
mod opti_solvers;
mod opti_sweep;
mod pseudospectral;
mod shooting;
mod transcription;
