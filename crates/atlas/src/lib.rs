//! Atlas: the flight-safe math foundation of pantheon-rs.
//!
//! Physics, navigation and guidance code is generic over [`Float`] and
//! written once. Numbers are plain `f64`: with it the code runs natively, on the host or on the flight
//! target, through [`libm`] so both give the same bits. With Mercury's
//! symbolic `Sym` the same code traces into a CasADi graph for derivatives,
//! optimization and generated C. Atlas itself never sees CasADi.
//!
//! Atlas is `no_std`, never allocates and has no panic path. CI builds it
//! for the bare-metal `thumbv7em-none-eabihf` and links a probe of every
//! entry point, matrices of order 1 to 9 and 12, whose panic handler does
//! not exist, so an implicit panic (an index, a slice, an assertion inside
//! nalgebra) at those sizes fails the build.
//!
//! ```
//! use atlas::Float;
//! use atlas::linalg::Vector3;
//! use atlas::quaternion::Quaternion;
//!
//! /// Body-frame thrust rotated into the reference frame.
//! fn thrust_in_reference<T: Float>(attitude: &Quaternion<T>, thrust: T) -> Vector3<T> {
//!     attitude.rotate(&Vector3::new(thrust, T::zero(), T::zero()))
//! }
//!
//! let pitched_up = Quaternion::from_euler(0.0, core::f64::consts::FRAC_PI_2, 0.0);
//! let f = thrust_in_reference(&pitched_up, 10.0);
//! assert!((f - Vector3::new(0.0, 0.0, -10.0)).amax() < 1e-14);
//! ```
//!
//! | Module | What it holds |
//! | --- | --- |
//! | [`Float`] | The float trait model code is generic over, and its `f64` implementation |
//! | [`logic`] | Branch-free comparisons and selection: [`if_else`], [`lt`], [`select`], ... |
//! | [`linalg`] | nalgebra's fixed-size types; norms, `solve`, `det`, `pinv`, `eig_symmetric` and `expm` over `Float` |
//! | [`quaternion`] | Unit quaternions for attitude, with every conversion branch-free |
//! | [`rotation`] | Rotation matrices, Z-Y-X Euler angles, skew matrices, axis-angle and rotation vectors, kinematics |
//! | [`euler`] | Euler angles in all twelve sequences |
//! | [`table`] | Gridded 1-, 2- and 3-D lookup tables in fixed-size arrays, interpolated multilinearly at any `Float` |
//! | [`spacing`] | Point distributions written into caller-provided slices |
//! | [`time`] | [`Time`](time::Time): signed integer nanoseconds, exact over ±292 years, with checked arithmetic and conversion to `f64` seconds |
//! | [`random`] | Counter-based random numbers (Philox4x64-10): uniform, normal and correlated draws, keys from ids, identical on every target |

#![no_std]
#![forbid(unsafe_code)]
// Flight code must not panic. These lints catch explicit panics early;
// the `no-panic` check (`just no-panic`) catches every other kind.
#![cfg_attr(
    not(test),
    deny(
        clippy::panic,
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::unreachable,
        clippy::todo,
        clippy::unimplemented
    )
)]

mod geometry;
mod interpolation;
mod sampling;
mod scalar;

// The source is grouped by category; every module keeps a flat public path
// (`atlas::quaternion`, `atlas::Float`, ...).
pub use geometry::{euler, linalg, quaternion, rotation};
pub use interpolation::table;
pub use sampling::{random, spacing};
pub use scalar::float::Float;
pub use scalar::{logic, time};

pub use logic::{
    all, and, any, clamp, eq, ge, gt, if_else, le, lt, ne, not, or, select, sigmoid_blend,
};

/// nalgebra, the version Atlas's [`linalg`] types come from.
pub use nalgebra;

/// The README and the site's guide pages, run as doctests so their examples
/// stay correct. `tests/guides.rs` fails if a page with runnable Rust is
/// missing here.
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
    guide!(Float, "../docs/guide/scalar.md");
    guide!(Rotations, "../docs/guide/rotations.md");
    guide!(Spacing, "../docs/guide/spacing.md");
    guide!(Tables, "../docs/guide/tables.md");
    guide!(Random, "../docs/guide/random.md");
}
