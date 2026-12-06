//! Integration tests: Calculus, finite differences, spacing, logic, surrogates,
//! rotations, spectral methods, quadrature and polynomial chaos.
//!
//! One test binary per source category, so CasADi is linked once per
//! category instead of once per file.

mod calculus;
mod finite_difference;
mod integrate_discrete;
mod logic;
mod pce;
mod quadrature;
mod rotation;
mod spacing;
mod spectral;
mod surrogate;
