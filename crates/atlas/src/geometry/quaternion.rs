//! Quaternions for attitude, written once over [`Float`]: every operation
//! is branch-free, so it traces into one graph valid at every input.
//!
//! A unit quaternion `q = (w, x, y, z)` represents the rotation by `2
//! acos(w)` about `(x, y, z)`; `q` and `-q` are the same rotation. Rotations
//! follow the [`rotation`](crate::rotation) conventions: [`rotate`] is
//! `q v q*`, equal to `q.to_rotation_matrix() * v`, and [`from_euler`]
//! matches
//! [`rotation_matrix_from_euler_angles`](crate::rotation::rotation_matrix_from_euler_angles).
//!
//! The conversions assume unit quaternions, except where noted; call
//! [`normalized`] on accumulated products.
//!
//! ```
//! use core::f64::consts::FRAC_PI_2;
//! use atlas::linalg::Vector3;
//! use atlas::quaternion::Quaternion;
//!
//! let q = Quaternion::from_euler(0.0, 0.0, FRAC_PI_2);
//! let v = q.rotate(&Vector3::x());
//! assert!((v - Vector3::y()).amax() < 1e-15);
//! ```
//!
//! [`rotate`]: Quaternion::rotate
//! [`from_euler`]: Quaternion::from_euler
//! [`normalized`]: Quaternion::normalized

use core::ops::{Add, Mul, Neg};

use crate::linalg::{Matrix3, Vector3, Vector4, inner, normalize};
use crate::{Float, and, gt, if_else, lt};

/// Below this `cos(pitch)`, [`Quaternion::to_euler`] treats the attitude as
/// gimbal-locked. Near `sqrt(ε)` it balances the two errors there: roll and
/// yaw from the general formula lose `ε / cos(pitch)`, and the locked
/// formula ignores `cos(pitch)`.
const GIMBAL_LOCK: f64 = 1.5e-8;

/// Below this squared angle, rotation-vector conversions switch to their
/// Taylor series, whose next term is below `f64` precision. The general
/// formulas divide by the angle, and their derivatives are undefined at 0.
const SMALL_ANGLE_SQUARED: f64 = 1e-12;

/// Below this squared angle between quaternions, [`slerp`] uses the series
/// of its weights.
const SLERP_SMALL_ANGLE_SQUARED: f64 = 1e-8;

/// A quaternion `w + x i + y j + z k`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quaternion<T> {
    /// Real part.
    pub w: T,
    /// First vector component.
    pub x: T,
    /// Second vector component.
    pub y: T,
    /// Third vector component.
    pub z: T,
}

impl<T: Float> Quaternion<T> {
    /// `w + x i + y j + z k`.
    pub const fn new(w: T, x: T, y: T, z: T) -> Self {
        Self { w, x, y, z }
    }

    /// The identity rotation `1`.
    pub fn identity() -> Self {
        Self::new(T::one(), T::zero(), T::zero(), T::zero())
    }

    /// From coefficients ordered `(w, x, y, z)`.
    pub fn from_coeffs(c: &Vector4<T>) -> Self {
        Self::new(c[0], c[1], c[2], c[3])
    }

    /// Coefficients ordered `(w, x, y, z)`.
    pub const fn coeffs(&self) -> Vector4<T> {
        Vector4::new(self.w, self.x, self.y, self.z)
    }

    /// The vector part `(x, y, z)`.
    pub const fn vector(&self) -> Vector3<T> {
        Vector3::new(self.x, self.y, self.z)
    }

    /// Every component times `s`.
    pub fn scale(&self, s: T) -> Self {
        Self::new(self.w * s, self.x * s, self.y * s, self.z * s)
    }

    /// `w - x i - y j - z k`: the inverse rotation of a unit quaternion.
    pub fn conjugate(&self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// `w² + x² + y² + z²`.
    pub fn squared_norm(&self) -> T {
        self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
    }

    /// The Euclidean norm of the coefficients. The coefficients are scaled
    /// by the largest before squaring, so the result is finite whenever the
    /// true norm is representable, and nonzero for a nonzero quaternion.
    pub fn norm(&self) -> T {
        let (unit, m) = self.balanced();
        unit.squared_norm().sqrt() * m
    }

    /// This quaternion divided by its norm; NaN for zero.
    pub fn normalized(&self) -> Self {
        let (unit, _) = self.balanced();
        unit.scale(T::one() / unit.squared_norm().sqrt())
    }

    /// The multiplicative inverse, `conjugate / squared_norm`; NaN for
    /// zero. No intermediate overflows, so coefficients are finite whenever
    /// the true ones are representable: not for `1e-310`, whose inverse
    /// `1e310` is beyond `f64`.
    pub fn inverse(&self) -> Self {
        let (unit, m) = self.balanced();
        unit.conjugate()
            .scale(T::one() / unit.squared_norm())
            .divided(m)
    }

    /// Every coefficient divided by `d`. Dividing, rather than scaling by
    /// `1 / d`, keeps the result in range when `1 / d` alone is not.
    fn divided(&self, d: T) -> Self {
        Self::new(self.w / d, self.x / d, self.y / d, self.z / d)
    }

    /// This quaternion divided by its largest absolute coefficient `m`,
    /// and `m`. Every quantity computed from the result is homogeneous in
    /// the coefficients, so `m` cancels from values and derivatives alike;
    /// it only keeps squares in range, subnormal coefficients included.
    /// Zero is floored to the smallest positive `f64`, so zero stays zero.
    fn balanced(&self) -> (Self, T) {
        let m = self
            .w
            .abs()
            .max(self.x.abs())
            .max(self.y.abs())
            .max(self.z.abs())
            .max(T::from(f64::from_bits(1)));
        (self.divided(m), m)
    }

    /// `v` rotated by this unit quaternion, `q v q*`, as
    /// `v + 2w (u × v) + 2 u × (u × v)` with `u` the vector part.
    pub fn rotate(&self, v: &Vector3<T>) -> Vector3<T> {
        let u = self.vector();
        let t = u.cross(v) * T::from(2.0);
        v + t * self.w + u.cross(&t)
    }

    /// The rotation matrix of this unit quaternion.
    pub fn to_rotation_matrix(&self) -> Matrix3<T> {
        let Self { w, x, y, z } = *self;
        let (one, two) = (T::one(), T::from(2.0));
        Matrix3::new(
            one - two * (y * y + z * z),
            two * (x * y - w * z),
            two * (x * z + w * y),
            two * (x * y + w * z),
            one - two * (x * x + z * z),
            two * (y * z - w * x),
            two * (x * z - w * y),
            two * (y * z + w * x),
            one - two * (x * x + y * y),
        )
    }

    /// The unit quaternion of a rotation matrix, by Shepperd's method:
    /// from the trace when it is positive, else from the largest diagonal
    /// element, so the square root never nears zero. Either sign may come
    /// back.
    ///
    /// All four candidates are computed and one is selected with
    /// [`if_else`], so the trace is valid at every input. The candidates
    /// not selected have their square-root arguments floored, which keeps
    /// them and their derivatives finite; the selected one's argument is
    /// at least 1 for a rotation matrix, so the floor never touches it.
    pub fn from_rotation_matrix(m: &Matrix3<T>) -> Self {
        let e = |i: usize, j: usize| m[(i, j)];
        let floor = T::from(0.5);
        let root = |r: T| r.max(floor).sqrt() * 2.0;
        let quarter = 0.25;
        let trace = e(0, 0) + e(1, 1) + e(2, 2);

        let s = root(trace + 1.0);
        let from_trace = Self::new(
            s * quarter,
            (e(2, 1) - e(1, 2)) / s,
            (e(0, 2) - e(2, 0)) / s,
            (e(1, 0) - e(0, 1)) / s,
        );
        let s = root(e(0, 0) - e(1, 1) - e(2, 2) + 1.0);
        let from_x = Self::new(
            (e(2, 1) - e(1, 2)) / s,
            s * quarter,
            (e(0, 1) + e(1, 0)) / s,
            (e(0, 2) + e(2, 0)) / s,
        );
        let s = root(e(1, 1) - e(0, 0) - e(2, 2) + 1.0);
        let from_y = Self::new(
            (e(0, 2) - e(2, 0)) / s,
            (e(0, 1) + e(1, 0)) / s,
            s * quarter,
            (e(1, 2) + e(2, 1)) / s,
        );
        let s = root(e(2, 2) - e(0, 0) - e(1, 1) + 1.0);
        let from_z = Self::new(
            (e(1, 0) - e(0, 1)) / s,
            (e(0, 2) + e(2, 0)) / s,
            (e(1, 2) + e(2, 1)) / s,
            s * quarter,
        );

        let x_largest = and(gt(e(0, 0), e(1, 1)), gt(e(0, 0), e(2, 2)));
        let y_largest = gt(e(1, 1), e(2, 2));
        let diagonal = if_else_quaternion(
            x_largest,
            from_x,
            if_else_quaternion(y_largest, from_y, from_z),
        );
        if_else_quaternion(gt(trace, T::zero()), from_trace, diagonal)
    }

    /// The unit quaternion of Z-Y-X Euler angles; see the
    /// [`rotation`](crate::rotation) conventions.
    pub fn from_euler(roll: T, pitch: T, yaw: T) -> Self {
        let (sr, cr) = ((roll * 0.5).sin(), (roll * 0.5).cos());
        let (sp, cp) = ((pitch * 0.5).sin(), (pitch * 0.5).cos());
        let (sy, cy) = ((yaw * 0.5).sin(), (yaw * 0.5).cos());
        Self::new(
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
    }

    /// Z-Y-X Euler angles `(roll, pitch, yaw)` of this unit quaternion, with
    /// roll and yaw in `[-π, π]` and pitch in `[-π/2, π/2]`.
    ///
    /// Pitch is `atan2(sin, cos)` of its sine and cosine, both read from the
    /// rotation matrix, so it stays accurate next to ±π/2 where `asin`
    /// loses half the digits. At gimbal lock (`cos(pitch)` below about
    /// `1.5e-8`) only roll ∓ yaw is defined: roll is set to 0 and yaw
    /// carries the combined angle. Near lock, roll and yaw lose about
    /// `ε / cos(pitch)` each, as any Euler decomposition must.
    pub fn to_euler(&self) -> Vector3<T> {
        let Self { w, x, y, z } = *self;
        let (one, two) = (T::one(), T::from(2.0));
        let sin_pitch = two * (w * y - z * x);
        let (r21, r22) = (two * (y * z + w * x), one - two * (x * x + y * y));
        let (r10, r00) = (two * (x * y + w * z), one - two * (y * y + z * z));
        let cos_pitch = (r21 * r21 + r22 * r22).sqrt();
        let pitch = sin_pitch.atan2(cos_pitch);

        // At lock the rotation depends on yaw - roll (pitch up) or yaw +
        // roll (pitch down), which is ∓2 atan2(x, w) there.
        let combined = -(sin_pitch.sign() * two * x.atan2(w));
        let locked_yaw = combined.sin().atan2(combined.cos());
        let locked = lt(cos_pitch, T::from(GIMBAL_LOCK));
        Vector3::new(
            if_else(locked, T::zero(), r21.atan2(r22)),
            pitch,
            if_else(locked, locked_yaw, r10.atan2(r00)),
        )
    }

    /// The rotation by `angle` about `axis`, which need not be unit length.
    /// A zero axis gives NaN, as [`normalize`] does.
    pub fn from_axis_angle(axis: &Vector3<T>, angle: T) -> Self {
        let u = normalize(axis);
        let (s, c) = ((angle * 0.5).sin(), (angle * 0.5).cos());
        Self::new(c, u[0] * s, u[1] * s, u[2] * s)
    }

    /// The rotation by `|v|` about `v`. Small angles use the Taylor series,
    /// so the value and its derivatives are exact at the zero vector.
    pub fn from_rotation_vector(v: &Vector3<T>) -> Self {
        let angle_squared = v.dot(v);
        let angle = angle_squared.max(T::from(SMALL_ANGLE_SQUARED)).sqrt();
        let half = angle * 0.5;
        let small = lt(angle_squared, T::from(SMALL_ANGLE_SQUARED));
        let w = if_else(small, one_minus(angle_squared, 8.0), half.cos());
        let scale = if_else(
            small,
            T::from(0.5) - angle_squared / 48.0,
            half.sin() / angle,
        );
        Self::new(w, v[0] * scale, v[1] * scale, v[2] * scale)
    }

    /// The rotation vector: the axis scaled by the angle, in `[0, π]`.
    ///
    /// Valid for any nonzero finite quaternion, not only unit ones: the
    /// angle is `2 atan2(|u|, w)` of the vector part `u`, on the side with
    /// `w >= 0`, and depends only on the ratio `|u| / w`. Small angles use
    /// the Taylor series, so the value and its derivatives are exact at the
    /// identity.
    pub fn to_rotation_vector(&self) -> Vector3<T> {
        let (q, _) = self.balanced();
        let side = if_else(lt(q.w, T::zero()), -T::one(), T::one());
        let (w, u) = (q.w * side, q.vector() * side);
        let n_squared = u.dot(&u);
        // With the largest coefficient at 1, either w is 1 or |u| >= 1, so
        // outside the series n_squared >= SMALL_ANGLE_SQUARED and the floor
        // below never binds.
        let small = lt(n_squared, w * w * SMALL_ANGLE_SQUARED);
        let n = n_squared.max(T::from(SMALL_ANGLE_SQUARED)).sqrt();
        let factor = if_else(
            small,
            one_minus(n_squared / (w * w), 3.0) * 2.0 / w,
            n.atan2(w) * 2.0 / n,
        );
        u * factor
    }
}

impl<T: Float> Quaternion<T> {
    /// The exponential `exp((0, v)) = (cos|v|, sin|v| v / |v|)` of the pure
    /// quaternion with vector part `v`: the rotation by `2|v|` about `v`,
    /// so `exp(v) == from_rotation_vector(2 v)`. Exact at `v = 0`, with
    /// derivatives, through the series.
    pub fn exp(v: &Vector3<T>) -> Self {
        Self::from_rotation_vector(&(v * T::from(2.0)))
    }

    /// The vector part of the logarithm of this unit quaternion, half its
    /// rotation vector: `log(q) = (0, θ/2 · axis)`, the inverse of
    /// [`exp`](Self::exp). `q` and `-q` give the same result, on the
    /// shorter arc (`θ` in `[0, π]`), which is what interpolation wants.
    pub fn log(&self) -> Vector3<T> {
        self.to_rotation_vector() * T::from(0.5)
    }

    /// The time derivative `q̇ = ½ q ⊗ (0, ω)` of this body-to-reference
    /// attitude turning at body rate `omega_body`.
    pub fn rate(&self, omega_body: &Vector3<T>) -> Self {
        let omega = Self::new(T::zero(), omega_body[0], omega_body[1], omega_body[2]);
        (*self * omega).scale(T::from(0.5))
    }

    /// The body rate `ω = 2 vec(q* ⊗ q̇)` of this unit attitude changing at
    /// `q_dot`, the inverse of [`rate`](Self::rate).
    pub fn body_rate(&self, q_dot: &Self) -> Vector3<T> {
        (self.conjugate() * *q_dot).vector() * T::from(2.0)
    }
}

/// The attitude error of unit attitude `q` against `q_desired`.
///
/// Both are body to reference. The error is the rotation vector `e`, in `q`'s body frame, that turns
/// `q` onto the desired one, `q_desired = q ⊗ exp(e / 2)`. It is the
/// rotation vector of `q* ⊗ q_desired` on the shorter arc, `|e| <= π`,
/// so for small errors it is the familiar `2 vec(q* ⊗ q_desired)`, and it
/// stays exact for large ones.
pub fn attitude_error<T: Float>(q: &Quaternion<T>, q_desired: &Quaternion<T>) -> Vector3<T> {
    (q.conjugate() * *q_desired).to_rotation_vector()
}

/// The inner control point of [`squad`] at waypoint `q`.
///
/// Between `q_prev` and `q_next` it is `s = q ⊗ exp(-(log(q* q_next) + log(q* q_prev)) / 4)`, which makes the
/// interpolated curve's angular velocity continuous at `q`
/// (Shoemake, "Animating rotation with quaternion curves", 1985).
pub fn squad_control_point<T: Float>(
    q_prev: &Quaternion<T>,
    q: &Quaternion<T>,
    q_next: &Quaternion<T>,
) -> Quaternion<T> {
    let inv = q.conjugate();
    let tangent = ((inv * *q_next).log() + (inv * *q_prev).log()) * T::from(-0.25);
    *q * Quaternion::exp(&tangent)
}

/// Spherical quadrangle interpolation from `q0` to `q1`.
///
/// With control points `s0` and `s1` from [`squad_control_point`] it is
/// `slerp(slerp(q0, q1, t), slerp(s0, s1, t), 2t(1 - t))`. Through a chain
/// of waypoints it gives a curve with continuous angular velocity.
///
/// Signs are chosen once for the segment, not at each `t`: `q1` goes to
/// `q0`'s hemisphere and each control point to its waypoint's, and the
/// three interpolations then follow those arcs as given. A shortest-arc
/// choice inside the outer interpolation could switch arcs partway
/// through a segment and jump the attitude.
pub fn squad<T: Float>(
    q0: &Quaternion<T>,
    q1: &Quaternion<T>,
    s0: &Quaternion<T>,
    s1: &Quaternion<T>,
    t: T,
) -> Quaternion<T> {
    let q1 = same_hemisphere(q0, q1);
    let (s0, s1) = (same_hemisphere(q0, s0), same_hemisphere(&q1, s1));
    let h = t * (T::one() - t) * 2.0;
    slerp_on_arc(&slerp_on_arc(q0, &q1, t), &slerp_on_arc(&s0, &s1, t), h)
}

impl<T: Float> Default for Quaternion<T> {
    /// The identity.
    fn default() -> Self {
        Self::identity()
    }
}

impl<T: Float> Mul for Quaternion<T> {
    type Output = Self;

    /// The Hamilton product: `(a * b).rotate(v) == a.rotate(&b.rotate(v))`.
    fn mul(self, b: Self) -> Self {
        let a = self;
        Self::new(
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        )
    }
}

impl<T: Float> Add for Quaternion<T> {
    type Output = Self;

    fn add(self, b: Self) -> Self {
        Self::new(self.w + b.w, self.x + b.x, self.y + b.y, self.z + b.z)
    }
}

impl<T: Float> Neg for Quaternion<T> {
    type Output = Self;

    /// Every component negated: the same rotation.
    fn neg(self) -> Self {
        self.scale(-T::one())
    }
}

/// Spherical linear interpolation between unit quaternions along the
/// shorter arc: `q0` at `t = 0`, `q1` (or `-q1`) at `t = 1`, at constant
/// angular rate in between.
///
/// The arc's angle is `2 atan2(|q1 - q0|, |q1 + q0|)`, accurate at every
/// angle where `acos` of the dot product is not near 0. Below about `1e-4`
/// the weights use their Taylor series instead of dividing by `sin(angle)`,
/// so the value and its derivatives stay exact as the endpoints meet. The
/// result is normalized.
pub fn slerp<T: Float>(q0: &Quaternion<T>, q1: &Quaternion<T>, t: T) -> Quaternion<T> {
    slerp_on_arc(q0, &same_hemisphere(q0, q1), t)
}

/// `q`, or `-q` (the same rotation) where that is nearer `reference`.
fn same_hemisphere<T: Float>(reference: &Quaternion<T>, q: &Quaternion<T>) -> Quaternion<T> {
    let sign = if_else(
        lt(inner(&reference.coeffs(), &q.coeffs()), T::zero()),
        -T::one(),
        T::one(),
    );
    q.scale(sign)
}

/// Interpolation along the great arc from `q0` to `q1` as given, without
/// choosing the shorter of the two rotations.
fn slerp_on_arc<T: Float>(q0: &Quaternion<T>, q1: &Quaternion<T>, t: T) -> Quaternion<T> {
    let (a, b) = (q0.coeffs(), q1.coeffs());
    // For unit a and b at angle φ, |b - a|² = 4 sin²(φ/2) = φ² (1 - φ²/12 +
    // ...), so below the series threshold it stands in for φ².
    let gap = inner(&(b - a), &(b - a));
    let sum = inner(&(b + a), &(b + a));
    let floor = T::from(SLERP_SMALL_ANGLE_SQUARED);
    let angle = gap.max(floor).sqrt().atan2(sum.sqrt()) * 2.0;
    let small = lt(gap, floor);
    let weight = |s: T| {
        let series = s * (T::one() + (T::one() - s * s) * gap / 6.0);
        if_else(small, series, (s * angle).sin() / angle.sin())
    };
    (q0.scale(weight(T::one() - t)) + q1.scale(weight(t))).normalized()
}

/// `1 - x / d`, a series term.
fn one_minus<T: Float>(x: T, d: f64) -> T {
    T::one() - x / d
}

/// `a` where `c` is nonzero, else `b`, component by component.
fn if_else_quaternion<T: Float>(c: T, a: Quaternion<T>, b: Quaternion<T>) -> Quaternion<T> {
    Quaternion::new(
        if_else(c, a.w, b.w),
        if_else(c, a.x, b.x),
        if_else(c, a.y, b.y),
        if_else(c, a.z, b.z),
    )
}
