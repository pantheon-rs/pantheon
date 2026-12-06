//! Mercury: write a model once, run it as native `f64` arithmetic for
//! simulation, and trace it into a CasADi graph for derivatives, code
//! generation and optimization.
//!
//! This is the Rust counterpart of Metis. Model code is generic over
//! [`Scalar`]; `f64` never touches CasADi, while [`Sym`] records CasADi SX
//! nodes inside [`Function::trace`]. A [`Function`] evaluates through
//! CasADi's virtual machine or, after [`Function::compile`], as native code.
//!
//! ```
//! use mercury::{Function, Scalar};
//!
//! fn drop_height<T: Scalar>(h0: T, t: T) -> T {
//!     h0 - t * t * (9.806_65 / 2.0)
//! }
//!
//! let f = Function::trace("drop", &[("h0", 1), ("t", 1)], &["h"], |x| {
//!     vec![vec![drop_height(x[0][0], x[1][0])]]
//! })?;
//! let dh_dt = f.jacobian(0, 1)?.eval(&[&[100.0], &[2.0]])?;
//! assert!((dh_dt[0][0] + 9.806_65 * 2.0).abs() < 1e-12);
//! assert_eq!(drop_height(100.0, 2.0), f.eval(&[&[100.0], &[2.0]])?[0][0]);
//! # Ok::<(), mercury::Error>(())
//! ```

mod dynamics;
mod error;
mod interpolation;
mod math;
mod optimization;
mod solvers;
mod symbolic;
#[cfg(feature = "testing")]
pub mod testing;

// The source is grouped by category; every module keeps its flat path
// (`mercury::interp`, `crate::scalar`, ...), as in Metis' single namespace.
pub use dynamics::{integrator, ivp, quad};
use dynamics::{ode, sensitivity};
pub use interpolation::{interp, scattered};
use math::{calculus, finite_difference, integrate_discrete, logic, spacing};
pub use math::{pce, quadrature, spectral, surrogate};
pub use optimization::{opti, transcription};
use solvers::{dense, eigen, implicit};
pub use solvers::{linalg, linsolve, root};
use symbolic::{compiled, diagnostics, function, lock, matrix, scalar, sparsity, sym, transforms};

/// The arithmetic half of the write-once contract, from [`atlas`].
pub use atlas::Real;
/// Quaternions for attitude, from [`atlas`].
pub use atlas::quaternion;
/// Rotation matrices and Euler angles, from [`atlas`].
pub use atlas::rotation;
pub use calculus::{Grid, Order, cumtrapz, diff, gradient, gradient_periodic, trapz};
pub use compiled::CompiledFunction;
pub use diagnostics::{DeficiencyGroup, DiagnosticsReport, Issue, Property, StructuralReport};
pub use error::{Error, Result};
pub use finite_difference::{
    IntegrationMethod, backward_difference, central_difference, finite_difference_coefficients,
    forward_difference, integration_defects,
};
pub use function::{AdMode, Function, Parallelization};
pub use implicit::ImplicitOptions;
pub use integrate_discrete::{
    CurvatureMethod, DiscreteMethod, Endpoints, integrate_discrete_intervals,
    integrate_discrete_squared_curvature,
};
pub use logic::{
    all, and, any, clamp, eq, ge, gt, if_else, if_else_each, le, lt, maximum, minimum, ne, not, or,
    select, sigmoid_blend,
};
pub use matrix::Matrix;
pub use ode::{OdeOptions, OdeSolver};
pub use opti::{Opti, Solution};
pub use scalar::Scalar;
pub use sensitivity::{
    CheckpointInterpolation, Checkpointing, SensitivityRecommendation, SensitivityRegime,
    SensitivitySwitchOptions, select_sensitivity_regime,
};
pub use spacing::{cosine_spacing, geomspace, linspace, logspace, sinspace};
pub use sparsity::{Coloring, SparseHessian, SparseJacobian, Sparsity, nan_sparsity};
pub use sym::Sym;
pub use transforms::{Alias, AliasElimination, Block, Blt, StructuralAnalysis};

/// Atlas, the flight-safe crate that [`Real`], [`quaternion`] and
/// [`rotation`] come from.
pub use atlas;

/// nalgebra, the version Mercury's [`linalg`] types come from.
pub use nalgebra;

/// CasADi's Rust bindings, for capabilities Mercury does not wrap yet.
///
/// CasADi is not thread-safe. Mercury serializes its own calls into it;
/// direct calls through this crate are not serialized, so make them while no
/// other thread uses Mercury.
pub use casadi;

/// The site's guide pages, run as doctests so their examples stay correct.
#[cfg(doctest)]
#[allow(dead_code)]
mod guides {
    macro_rules! guide {
        ($name:ident, $path:literal) => {
            #[doc = include_str!($path)]
            struct $name;
        };
    }
    guide!(Readme, "../README.md");
    guide!(Landing, "../docs/index.md");
    guide!(Architecture, "../docs/architecture.md");
    guide!(Tracing, "../docs/guide/tracing.md");
    guide!(Branching, "../docs/guide/branching.md");
    guide!(LinearAlgebra, "../docs/guide/linear-algebra.md");
    guide!(Calculus, "../docs/guide/calculus.md");
    guide!(Interpolation, "../docs/guide/interpolation.md");
    guide!(Odes, "../docs/guide/odes.md");
    guide!(Optimization, "../docs/guide/optimization.md");
    guide!(Transcription, "../docs/guide/transcription.md");
    guide!(RootFinding, "../docs/guide/root-finding.md");
    guide!(Structure, "../docs/guide/structure.md");
    guide!(Uncertainty, "../docs/guide/uncertainty.md");
    guide!(Testing, "../docs/guide/testing.md");
}
