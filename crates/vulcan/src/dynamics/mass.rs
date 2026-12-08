//! Mass properties of rigid bodies: mass, center of gravity and inertia
//! tensor, the solid shapes in closed form, and composition of parts by
//! the parallel axis theorem.
//!
//! The inertia tensor is about the center of gravity, in the body axes the
//! CG is given in, with the products of inertia entering negated:
//!
//! ```text
//!     |  Ixx  -Ixy  -Ixz |
//! I = | -Ixy   Iyy  -Iyz |,   Ixy = ∫ x y dm, ...
//!     | -Ixz  -Iyz   Izz |
//! ```
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::mass::MassProperties;
//!
//! // Two 1 kg points 2 m apart: the CG is midway and Iyy = Izz = 2 kg m².
//! let a = MassProperties::point_mass(1.0, Vector3::new(-1.0, 0.0, 0.0));
//! let b = MassProperties::point_mass(1.0, Vector3::new(1.0, 0.0, 0.0));
//! let both = a + b;
//! assert_eq!(both.mass_kg, 2.0);
//! assert_eq!(both.cg_m, Vector3::zeros());
//! assert_eq!(both.inertia_kgm2[(1, 1)], 2.0);
//! // Taking a part away undoes adding it.
//! let back = both - b;
//! assert!((back.cg_m - a.cg_m).norm() < 1e-15);
//! ```

use core::ops::{Add, Mul, Sub};

use atlas::linalg::{EigenDecomposition, LinalgError, Matrix3, Vector3, eig_symmetric};
use atlas::{Float, if_else, le};

/// A rigid body's mass, center of gravity and inertia tensor about the
/// center of gravity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MassProperties<T> {
    /// Mass, in kg.
    pub mass_kg: T,
    /// Center of gravity in the body frame, in m.
    pub cg_m: Vector3<T>,
    /// Inertia tensor about the CG in body axes, in kg m².
    pub inertia_kgm2: Matrix3<T>,
}

impl<T: Float> MassProperties<T> {
    /// A point mass at `cg_m`: no inertia about its own CG.
    pub fn point_mass(mass_kg: T, cg_m: Vector3<T>) -> Self {
        Self {
            mass_kg,
            cg_m,
            inertia_kgm2: Matrix3::zeros(),
        }
    }

    /// A body whose body axes are principal: inertia
    /// `diag(Ixx, Iyy, Izz)` about `cg_m`.
    pub fn diagonal(mass_kg: T, cg_m: Vector3<T>, ixx: T, iyy: T, izz: T) -> Self {
        Self {
            mass_kg,
            cg_m,
            inertia_kgm2: Matrix3::from_diagonal(&Vector3::new(ixx, iyy, izz)),
        }
    }

    /// A body with moments `Ixx`, `Iyy`, `Izz` and products of inertia
    /// `Ixy = ∫ x y dm`, `Ixz`, `Iyz` about `cg_m`; the products enter the
    /// tensor negated.
    #[allow(clippy::too_many_arguments)]
    pub fn from_products(
        mass_kg: T,
        cg_m: Vector3<T>,
        [ixx, iyy, izz]: [T; 3],
        [ixy, ixz, iyz]: [T; 3],
    ) -> Self {
        Self {
            mass_kg,
            cg_m,
            inertia_kgm2: Matrix3::new(ixx, -ixy, -ixz, -ixy, iyy, -iyz, -ixz, -iyz, izz),
        }
    }

    /// A uniform solid sphere of `radius_m`: `I = 2/5 m r²` about every
    /// axis.
    pub fn solid_sphere(mass_kg: T, radius_m: T, cg_m: Vector3<T>) -> Self {
        let i = mass_kg * radius_m * radius_m * 0.4;
        Self::diagonal(mass_kg, cg_m, i, i, i)
    }

    /// A uniform solid cylinder of `radius_m` and `length_m` with its axis
    /// along body z: `Izz = m r² / 2`, `Ixx = Iyy = m (3 r² + L²) / 12`.
    pub fn solid_cylinder(mass_kg: T, radius_m: T, length_m: T, cg_m: Vector3<T>) -> Self {
        let r2 = radius_m * radius_m;
        let transverse = mass_kg * (r2 * 3.0 + length_m * length_m) / 12.0;
        Self::diagonal(mass_kg, cg_m, transverse, transverse, mass_kg * r2 * 0.5)
    }

    /// A uniform solid box with edges `edges_m = (dx, dy, dz)` along the
    /// body axes: `Ixx = m (dy² + dz²) / 12`, and so on.
    pub fn solid_box(mass_kg: T, edges_m: [T; 3], cg_m: Vector3<T>) -> Self {
        let [x2, y2, z2] = edges_m.map(|e| e * e);
        let k = mass_kg / 12.0;
        Self::diagonal(mass_kg, cg_m, k * (y2 + z2), k * (x2 + z2), k * (x2 + y2))
    }

    /// The inertia tensor about `point_m` (body frame), by the parallel
    /// axis theorem: `I + m (|d|² 𝟙 - d dᵀ)`, `d = cg - point`, in kg m².
    pub fn inertia_about_point_kgm2(&self, point_m: &Vector3<T>) -> Matrix3<T> {
        let d = self.cg_m - point_m;
        let shift = Matrix3::from_diagonal_element(d.dot(&d)) - d * d.transpose();
        self.inertia_kgm2 + shift.map(|e| e * self.mass_kg)
    }

    /// The same body described in another frame, whose origin is at
    /// `origin_m` and whose axes are `dcm_new_from_old` from this one:
    /// `cg' = C (cg - origin)`, `I' = C I Cᵀ`.
    #[must_use]
    pub fn in_frame(&self, dcm_new_from_old: &Matrix3<T>, origin_m: &Vector3<T>) -> Self {
        Self {
            mass_kg: self.mass_kg,
            cg_m: dcm_new_from_old * (self.cg_m - origin_m),
            inertia_kgm2: dcm_new_from_old * self.inertia_kgm2 * dcm_new_from_old.transpose(),
        }
    }

    /// The body with mass and inertia scaled by `factor` and the CG kept,
    /// as for a change of density.
    #[must_use]
    pub fn scaled(&self, factor: T) -> Self {
        Self {
            mass_kg: self.mass_kg * factor,
            cg_m: self.cg_m,
            inertia_kgm2: self.inertia_kgm2.map(|e| e * factor),
        }
    }

    /// The principal moments, ascending, and principal axes (unit
    /// columns) of the inertia tensor, from
    /// [`eig_symmetric`](atlas::linalg::eig_symmetric). Traced, it uses
    /// the 3×3 closed forms.
    ///
    /// # Errors
    /// As [`eig_symmetric`](atlas::linalg::eig_symmetric): the tensor is
    /// not finite or not symmetric.
    pub fn principal_axes(&self) -> Result<EigenDecomposition<T, 3>, LinalgError> {
        eig_symmetric(&self.inertia_kgm2)
    }
}

/// Two bodies joined: masses add, the CG is the mass-weighted mean, and
/// each inertia moves to the new CG by the parallel axis theorem.
///
/// Where the total mass is zero (two massless markers, or a part taken
/// from itself) the mean is undefined; the CG is then the origin, as for
/// [`aggregate`] of no parts, and the inertias are summed about it. A
/// total within four rounding errors of the parts' masses counts as zero.
impl<T: Float> Add for MassProperties<T> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        // A sum within rounding of zero, such as a part taken from (almost)
        // itself, is zero: its CG would be rounding noise divided by
        // rounding noise. Masses of one sign never cancel, so only a
        // removal can land here.
        let sum = self.mass_kg + other.mass_kg;
        let rounding = (self.mass_kg.abs() + other.mass_kg.abs()) * (4.0 * f64::EPSILON);
        let massless = le(sum.abs(), rounding);
        let mass_kg = if_else(massless, T::zero(), sum);
        let divisor = if_else(massless, T::one(), mass_kg);
        let cg_m = (self.cg_m.map(|e| e * self.mass_kg) + other.cg_m.map(|e| e * other.mass_kg))
            .map(|e| if_else(massless, T::zero(), e / divisor));
        Self {
            mass_kg,
            cg_m,
            inertia_kgm2: self.inertia_about_point_kgm2(&cg_m)
                + other.inertia_about_point_kgm2(&cg_m),
        }
    }
}

/// A part removed: adding it with negative mass and inertia, which
/// undoes [`Add`]. The remaining mass must not be zero.
impl<T: Float> Sub for MassProperties<T> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self + other.scaled(-T::one())
    }
}

/// [`MassProperties::scaled`].
impl<T: Float> Mul<T> for MassProperties<T> {
    type Output = Self;

    fn mul(self, factor: T) -> Self {
        self.scaled(factor)
    }
}

/// The parts joined into one body, as repeated [`Add`]; no parts give a
/// massless body at the origin. The loop runs over the parts, a count, so
/// it traces.
pub fn aggregate<'a, T: Float + 'a>(
    parts: impl IntoIterator<Item = &'a MassProperties<T>>,
) -> MassProperties<T> {
    let mut parts = parts.into_iter();
    parts.next().map_or_else(
        || MassProperties::point_mass(T::zero(), Vector3::zeros()),
        |first| parts.fold(*first, |sum, part| sum + *part),
    )
}

/// Why a body's mass properties are not physical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MassError {
    /// The mass is negative or not finite.
    InvalidMass,
    /// The CG is not finite.
    InvalidCg,
    /// The mass is zero but the inertia is not: no mass distribution
    /// gives that.
    InertiaWithoutMass,
    /// The inertia tensor is not finite or not symmetric.
    InvalidTensor(LinalgError),
    /// A principal moment is negative.
    NegativeMoment,
    /// Two principal moments sum to less than the third, which no real
    /// mass distribution gives (`I₁ + I₂ = ∫ (x² + y² + 2 z²) dm ≥ I₃`).
    TriangleInequality,
}

impl MassProperties<f64> {
    /// Checks the body is physical: a finite, non-negative mass, a finite
    /// CG, and a symmetric inertia tensor whose principal moments are
    /// non-negative and satisfy the triangle inequality, each to `1e-12` of
    /// the tensor's trace, and which is zero if the mass is. A point mass
    /// passes.
    ///
    /// # Errors
    /// The first [`MassError`] that applies.
    pub fn check_physical(&self) -> Result<(), MassError> {
        if !(self.mass_kg.is_finite() && self.mass_kg >= 0.0) {
            return Err(MassError::InvalidMass);
        }
        if !self.cg_m.iter().all(|e| e.is_finite()) {
            return Err(MassError::InvalidCg);
        }
        let moments = self
            .principal_axes()
            .map_err(MassError::InvalidTensor)?
            .values;
        let tolerance = 1e-12 * self.inertia_kgm2.trace().abs();
        let [i1, i2, i3] = [moments.x, moments.y, moments.z];
        if i1 < -tolerance {
            return Err(MassError::NegativeMoment);
        }
        // Ascending, so only the two smallest against the largest.
        if i1 + i2 < i3 - tolerance {
            return Err(MassError::TriangleInequality);
        }
        if self.mass_kg == 0.0 && self.inertia_kgm2.iter().any(|&e| e != 0.0) {
            return Err(MassError::InertiaWithoutMass);
        }
        Ok(())
    }
}
