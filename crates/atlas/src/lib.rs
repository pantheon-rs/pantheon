//! Atlas: the flight-safe math foundation of pantheon-rs.
//!
//! Physics, navigation and guidance code is generic over [`Real`] and
//! written once. With `f64` it runs natively, on the host or on the flight
//! target, through [`libm`] so both give the same bits. With Mercury's
//! symbolic `Sym` the same code traces into a CasADi graph for derivatives,
//! optimization and generated C. Atlas itself never sees CasADi.
//!
//! Atlas is `no_std`, never allocates and denies explicit panics, so it is
//! meant for bare-metal targets such as `thumbv7em-none-eabihf`. CI does
//! not build for one yet, nor check that no implicit panic path (indexing,
//! nalgebra internals) survives; both are pantheon-rs/pantheon#110.
//!
//! ```
//! use atlas::Real;
//! use atlas::linalg::Vector3;
//! use atlas::quaternion::Quaternion;
//!
//! /// Body-frame thrust rotated into the reference frame.
//! fn thrust_in_reference<T: Real>(attitude: &Quaternion<T>, thrust: T) -> Vector3<T> {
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
//! | [`Real`] | The scalar contract and its `f64` implementation |
//! | [`logic`] | Branch-free comparisons and selection: [`if_else`], [`lt`], [`select`], ... |
//! | [`linalg`] | nalgebra's fixed-size types; norms, `solve`, `det`, `pinv` and `eig_symmetric` over `Real` |
//! | [`quaternion`] | Unit quaternions for attitude, with every conversion branch-free |
//! | [`rotation`] | Rotation matrices and Z-Y-X Euler angles |
//! | [`spacing`] | Point distributions written into caller-provided slices |

#![no_std]
#![forbid(unsafe_code)]
// Flight code must not panic. These lints catch explicit panics; indexing
// is left to fixed sizes and loop bounds, and a link-time check for panic
// paths is still to come (pantheon-rs/pantheon#106).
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
mod sampling;
mod scalar;

// The source is grouped by category; every module keeps a flat public path
// (`atlas::quaternion`, `atlas::Real`, ...).
pub use geometry::{linalg, quaternion, rotation};
pub use sampling::spacing;
pub use scalar::logic;
pub use scalar::real::Real;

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
    guide!(Scalar, "../docs/guide/scalar.md");
    guide!(Rotations, "../docs/guide/rotations.md");
    guide!(Spacing, "../docs/guide/spacing.md");
}
