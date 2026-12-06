//! Math on samples and small values: calculus, finite differences, spacing, branching, smooth surrogates, rotations and quaternions, spectral methods, quadrature rules and polynomial chaos.

pub(crate) mod calculus;
pub(crate) mod finite_difference;
pub(crate) mod integrate_discrete;
pub(crate) mod logic;
pub mod pce;
pub mod quadrature;
pub mod quaternion;
pub mod rotation;
pub(crate) mod spacing;
pub mod spectral;
pub mod surrogate;
