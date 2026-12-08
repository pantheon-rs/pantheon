//! Shortest paths on the sphere and on the ellipsoid.
//!
//! - Great circles on a sphere: [`great_circle_distance_m`] (the
//!   haversine formula), [`great_circle_initial_bearing_rad`],
//!   [`great_circle_final_bearing_rad`] and
//!   [`great_circle_destination`].
//! - Geodesics on an oblate ellipsoid, after C. F. F. Karney,
//!   "Algorithms for geodesics", J. Geodesy 87, 43–55 (2013): the inverse
//!   problem [`geodesic_inverse`] (distance and azimuths between two
//!   points) and the direct problem [`geodesic_direct`] (the end point
//!   from a start point, an azimuth and a distance). Both are ports of
//!   GeographicLib 2.1's `Geodesic` and `GeodesicLine`, with the series to
//!   sixth order in the third flattening `n`, accurate to about 15 nm on
//!   WGS 84.
//!
//! Angles are in radians: latitude in `[-π/2, π/2]`, longitude positive
//! east, azimuths clockwise from north. Inputs are not checked, since a
//! check on a traced value cannot branch: a latitude outside `[-π/2, π/2]`
//! or a non-finite input or radius gives a finite or NaN result that means
//! nothing. Validate at the boundary that takes the values in.
//!
//! The inverse problem solves for the azimuth at the first point with
//! Newton's method. GeographicLib stops when the step reaches round-off;
//! here every step is written with [`if_else`], so a converged solution is
//! held fixed while the loop runs out its structural count, and the
//! function traces. A native `f64` call leaves the loop as soon as it
//! converges, so it costs what GeographicLib does. On the WGS 84 test set
//! the mean is under two Newton steps and the most is 16.
//!
//! ```
//! use vulcan::earth::WGS84;
//! use vulcan::geodesic::{geodesic_direct, geodesic_inverse};
//!
//! // JFK to LHR (Karney 2013, §9; GeographicLib's GeodSolve).
//! let (lat1, lon1) = (40.64_f64.to_radians(), -73.78_f64.to_radians());
//! let (lat2, lon2) = (51.47_f64.to_radians(), -0.45_f64.to_radians());
//! let inv = geodesic_inverse(lat1, lon1, lat2, lon2, &WGS84);
//! assert!((inv.distance_m - 5_555_408.658_207_163).abs() < 1e-6);
//! assert!((inv.azimuth1_rad.to_degrees() - 51.379_232_820_846_73).abs() < 1e-12);
//!
//! // Flying that azimuth for that distance lands at LHR.
//! let end = geodesic_direct(lat1, lon1, inv.azimuth1_rad, inv.distance_m, &WGS84);
//! assert!((end.lat2_rad - lat2).abs() < 1e-14);
//! assert!((end.lon2_rad - lon2).abs() < 1e-14);
//! ```
//!
//! Karney's algorithm replaces the C++ Vulcan's Vincenty iteration, which
//! takes 20 fixed steps and fails to converge for nearly antipodal points;
//! Karney's converges for every pair of points.

// The names are GeographicLib's (`sbet1`, `calp1`, `somg12`, ...), kept so
// the port reads line by line against it.
#![allow(clippy::similar_names, clippy::many_single_char_names)]

use core::f64::consts::{FRAC_PI_2, PI};

use atlas::{Float, and, eq, ge, gt, if_else, le, lt, ne, not, or};

use crate::angle::{wrap_to_2pi, wrap_to_pi};
use crate::earth::EarthModel;

// ---------------------------------------------------------------------------
// Great circles
// ---------------------------------------------------------------------------

/// Great-circle distance between two points on a sphere of radius
/// `radius_m`, by the haversine formula, in m.
///
/// `h = sin²(Δφ/2) + cos φ₁ cos φ₂ sin²(Δλ/2)`, `d = 2 R atan2(√h,
/// √(1 − h))` (R. W. Sinnott, "Virtues of the haversine", Sky and
/// Telescope 68, 159, 1984). Well conditioned for short distances and,
/// through the `atan2`, for nearly antipodal points.
///
/// On the Earth, [`EarthModel::mean_radius_m`] is the usual radius; the
/// error against the ellipsoid is up to about 0.5 %. Use
/// [`geodesic_inverse`] where that matters.
pub fn great_circle_distance_m<T: Float>(
    lat1_rad: T,
    lon1_rad: T,
    lat2_rad: T,
    lon2_rad: T,
    radius_m: f64,
) -> T {
    let s_dlat = ((lat2_rad - lat1_rad) * 0.5).sin();
    let s_dlon = ((lon2_rad - lon1_rad) * 0.5).sin();
    let h = s_dlat * s_dlat + lat1_rad.cos() * lat2_rad.cos() * s_dlon * s_dlon;
    // Round-off can push h a hair outside [0, 1].
    let h = h.max(T::zero()).min(T::one());
    (h.sqrt().atan2((T::one() - h).sqrt())) * (2.0 * radius_m)
}

/// Bearing at the first point of the great circle to the second, clockwise
/// from north, in rad, in `[0, 2π)`.
///
/// `θ = atan2(sin Δλ cos φ₂, cos φ₁ sin φ₂ − sin φ₁ cos φ₂ cos Δλ)`
/// (Sinnott 1984). Undefined, and 0 here, for coincident points and at
/// the poles. On the ellipsoid it differs from the geodesic azimuth by up
/// to a few tenths of a degree; [`geodesic_inverse`] gives that.
pub fn great_circle_initial_bearing_rad<T: Float>(
    lat1_rad: T,
    lon1_rad: T,
    lat2_rad: T,
    lon2_rad: T,
) -> T {
    let dlon = lon2_rad - lon1_rad;
    let (s1, c1) = (lat1_rad.sin(), lat1_rad.cos());
    let (s2, c2) = (lat2_rad.sin(), lat2_rad.cos());
    let y = dlon.sin() * c2;
    let x = c1 * s2 - s1 * c2 * dlon.cos();
    wrap_to_2pi(y.atan2(x))
}

/// Bearing at the second point of the great circle from the first, the
/// direction of travel on arrival, clockwise from north, in rad, in
/// `[0, 2π)`.
///
/// The reverse of the initial bearing from the second point to the first,
/// turned by `π` (Sinnott 1984).
pub fn great_circle_final_bearing_rad<T: Float>(
    lat1_rad: T,
    lon1_rad: T,
    lat2_rad: T,
    lon2_rad: T,
) -> T {
    wrap_to_2pi(great_circle_initial_bearing_rad(lat2_rad, lon2_rad, lat1_rad, lon1_rad) + PI)
}

/// End point of the great circle from `(lat_rad, lon_rad)` along
/// `bearing_rad` for `distance_m` on a sphere of radius `radius_m`, as
/// `(lat2_rad, lon2_rad)`, with the longitude in `[-π, π)`.
///
/// With the angular distance `δ = d / R`: `sin φ₂ = sin φ₁ cos δ + cos φ₁
/// sin δ cos θ`, `cos φ₂ = |(sin θ sin δ, cos φ₁ cos δ − sin φ₁ sin δ cos
/// θ)|` and `Δλ = atan2(sin θ sin δ, cos φ₁ cos δ − sin φ₁ sin δ cos θ)`
/// (Sinnott 1984), with `atan2` throughout so the poles keep their
/// digits. On the ellipsoid use [`geodesic_direct`].
pub fn great_circle_destination<T: Float>(
    lat_rad: T,
    lon_rad: T,
    bearing_rad: T,
    distance_m: T,
    radius_m: f64,
) -> (T, T) {
    let delta = distance_m / radius_m;
    let (sd, cd) = (delta.sin(), delta.cos());
    let (s1, c1) = (lat_rad.sin(), lat_rad.cos());
    let (sb, cb) = (bearing_rad.sin(), bearing_rad.cos());
    let east = sb * sd;
    let north = c1 * cd - s1 * sd * cb;
    let lat2 = (s1 * cd + c1 * sd * cb).atan2(east.hypot(north));
    let dlon = east.atan2(north);
    (lat2, wrap_to_pi(lon_rad + dlon))
}

// ---------------------------------------------------------------------------
// Geodesics: results
// ---------------------------------------------------------------------------

/// The solution of the inverse geodesic problem: the shortest path between
/// two points on the ellipsoid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeodesicInverse<T> {
    /// Length of the geodesic `s₁₂`, in m.
    pub distance_m: T,
    /// Azimuth of the geodesic at the first point `α₁`, clockwise from
    /// north, in rad, in `[-π, π]`.
    pub azimuth1_rad: T,
    /// Azimuth of the geodesic at the second point `α₂`, the direction of
    /// travel on arrival, in rad, in `[-π, π]`.
    pub azimuth2_rad: T,
    /// Arc length `σ₁₂` on the auxiliary sphere, in rad.
    pub arc_rad: T,
    /// Reduced length `m₁₂`, in m: how far the second point moves per
    /// radian turn of the azimuth at the first.
    pub reduced_length_m: T,
    /// Geodesic scale `M₁₂` of the second point relative to the first.
    pub scale12: T,
    /// Geodesic scale `M₂₁` of the first point relative to the second.
    pub scale21: T,
}

/// The solution of the direct geodesic problem: the end point of a
/// geodesic of given start, azimuth and length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GeodesicDirect<T> {
    /// Latitude of the end point, in rad.
    pub lat2_rad: T,
    /// Longitude of the end point, in rad, in `[-π, π)`.
    pub lon2_rad: T,
    /// Azimuth at the end point, the direction of travel there, in rad, in
    /// `[-π, π]`.
    pub azimuth2_rad: T,
    /// Arc length `σ₁₂` on the auxiliary sphere, in rad.
    pub arc_rad: T,
    /// Reduced length `m₁₂`, in m.
    pub reduced_length_m: T,
    /// Geodesic scale `M₁₂` of the end point relative to the start.
    pub scale12: T,
    /// Geodesic scale `M₂₁` of the start relative to the end point.
    pub scale21: T,
}

// ---------------------------------------------------------------------------
// Geodesics: tolerances and series
// ---------------------------------------------------------------------------

/// Machine epsilon, GeographicLib's `tol0`.
const TOL0: f64 = f64::EPSILON;
/// GeographicLib's `tol1`: where the start of Newton's method switches to
/// the strip near the cut.
const TOL1: f64 = 200.0 * TOL0;
/// GeographicLib's `tol2 = √ε`.
const TOL2: f64 = 1.490_116_119_384_765_6e-8;
/// GeographicLib's `tolb`: when bisection has shrunk the bracket to
/// nothing.
const TOLB: f64 = TOL0;
/// GeographicLib's `xthresh`.
const XTHRESH: f64 = 1000.0 * TOL2;
/// `√(smallest normal f64)`, GeographicLib's `tiny`: keeps `cos β` and
/// `sin α` off zero at the poles and on meridians.
const TINY: f64 = 1.491_668_146_240_041_3e-154;
/// Newton steps allowed before falling back to bisection only.
const MAXIT1: usize = 20;
/// Steps in all: `MAXIT1` plus enough bisections to exhaust the 53-bit
/// mantissa, plus 10, as in GeographicLib.
const MAXIT2: usize = MAXIT1 + f64::MANTISSA_DIGITS as usize + 10;

/// A polynomial, highest power first, and its divisor.
type Poly = (&'static [f64], f64);

/// `A₁ − 1` numerator in `ε²` (Karney 2013, eq. 17), over 256.
const A1M1: Poly = (&[1.0, 4.0, 64.0, 0.0], 256.0);
/// `A₂ − 1` numerator in `ε²` (Karney 2013, eq. 42), over 256.
const A2M1: Poly = (&[-11.0, -28.0, -192.0, 0.0], 256.0);
/// `C₁ₗ / εˡ` in `ε²`, `l = 1…6` (Karney 2013, eq. 18).
const C1: [Poly; 6] = [
    (&[-1.0, 6.0, -16.0], 32.0),
    (&[-9.0, 64.0, -128.0], 2048.0),
    (&[9.0, -16.0], 768.0),
    (&[3.0, -5.0], 512.0),
    (&[-7.0], 1280.0),
    (&[-7.0], 2048.0),
];
/// `C′₁ₗ / εˡ` in `ε²`, the reverted series (Karney 2013, eq. 21).
const C1P: [Poly; 6] = [
    (&[205.0, -432.0, 768.0], 1536.0),
    (&[4005.0, -4736.0, 3840.0], 12288.0),
    (&[-225.0, 116.0], 384.0),
    (&[-7173.0, 2695.0], 7680.0),
    (&[3467.0], 7680.0),
    (&[38081.0], 61440.0),
];
/// `C₂ₗ / εˡ` in `ε²` (Karney 2013, eq. 43).
const C2: [Poly; 6] = [
    (&[1.0, 2.0, 16.0], 32.0),
    (&[35.0, 64.0, 384.0], 2048.0),
    (&[15.0, 80.0], 768.0),
    (&[7.0, 35.0], 512.0),
    (&[63.0], 1280.0),
    (&[77.0], 2048.0),
];
/// Coefficients of `A₃` in `ε`, `ε⁵` first, each a polynomial in `n`
/// (Karney 2013, eq. 24).
const A3: [Poly; 6] = [
    (&[-3.0], 128.0),
    (&[-2.0, -3.0], 64.0),
    (&[-1.0, -3.0, -1.0], 16.0),
    (&[3.0, -1.0, -2.0], 8.0),
    (&[1.0, -1.0], 2.0),
    (&[1.0], 1.0),
];
/// Coefficients of `C₃ₗ`, `l = 1…5`, in `ε`, highest first, each a
/// polynomial in `n` (Karney 2013, eq. 25).
const C3: [Poly; 15] = [
    // l = 1: ε⁵ … ε¹
    (&[3.0], 128.0),
    (&[2.0, 5.0], 128.0),
    (&[-1.0, 3.0, 3.0], 64.0),
    (&[-1.0, 0.0, 1.0], 8.0),
    (&[-1.0, 1.0], 4.0),
    // l = 2: ε⁵ … ε²
    (&[5.0], 256.0),
    (&[1.0, 3.0], 128.0),
    (&[-3.0, -2.0, 3.0], 64.0),
    (&[1.0, -3.0, 2.0], 32.0),
    // l = 3: ε⁵ … ε³
    (&[7.0], 512.0),
    (&[-10.0, 9.0], 384.0),
    (&[5.0, -9.0, 5.0], 192.0),
    // l = 4: ε⁵, ε⁴
    (&[7.0], 512.0),
    (&[-14.0, 7.0], 512.0),
    // l = 5: ε⁵
    (&[21.0], 2560.0),
];
/// How many of [`C3`]'s coefficients each `C₃ₗ` takes.
const C3_SIZES: [usize; 5] = [5, 4, 3, 2, 1];

/// Horner's rule over `coeffs`, highest power first.
fn horner<T: Float>(coeffs: &[f64], x: T) -> T {
    coeffs.iter().fold(T::zero(), |acc, &c| acc * x + c)
}

/// Horner's rule over `f64` coefficients at an `f64` point.
fn horner_f64(coeffs: &[f64], x: f64) -> f64 {
    coeffs.iter().fold(0.0, |acc, &c| acc * x + c)
}

/// `Σ C[l] εˡ`-style series: `c[l-1] = εˡ · poly_l(ε²) / div_l`.
fn series<T: Float>(table: &[Poly; 6], eps: T) -> [T; 6] {
    let eps2 = eps * eps;
    let mut d = eps;
    let mut out = [T::zero(); 6];
    for (c, (p, div)) in out.iter_mut().zip(table) {
        *c = d * horner(p, eps2) / *div;
        d *= eps;
    }
    out
}

/// `A₁ − 1` (Karney 2013, eq. 17).
fn a1m1<T: Float>(eps: T) -> T {
    let t = horner(A1M1.0, eps * eps) / A1M1.1;
    (t + eps) / (T::one() - eps)
}

/// `A₂ − 1` (Karney 2013, eq. 42).
fn a2m1<T: Float>(eps: T) -> T {
    let t = horner(A2M1.0, eps * eps) / A2M1.1;
    (t - eps) / (T::one() + eps)
}

/// `Σₗ cₗ sin 2lσ`, `l = 1…6`, by Clenshaw summation, from `sin σ` and
/// `cos σ` (Karney 2013, eq. 59).
fn sin_series<T: Float>(sinx: T, cosx: T, c: &[T]) -> T {
    let ar = (cosx - sinx) * (cosx + sinx) * 2.0;
    let (mut y0, mut y1) = (T::zero(), T::zero());
    for &ck in c.iter().rev() {
        let y2 = y1;
        y1 = y0;
        y0 = ar * y1 - y2 + ck;
    }
    sinx * cosx * y0 * 2.0
}

/// `(x, y) / |(x, y)|`, or `(x, y)` itself at the origin, so a branch not
/// taken stays finite.
fn normalize<T: Float>(x: T, y: T) -> (T, T) {
    let r = x.hypot(y);
    let r = if_else(eq(r, T::zero()), T::one(), r);
    (x / r, y / r)
}

/// `den`, or 1 where `use_den` is false: a stand-in for a denominator in a
/// branch [`if_else`] does not take, so that branch stays finite.
fn den_or_one<T: Float>(use_den: T, den: T) -> T {
    if_else(use_den, den, T::one())
}

/// Rounds an angle so that tiny values snap to a grid of `2⁻⁵⁷` rad
/// rather than carrying meaningless digits, GeographicLib's `AngRound`.
fn ang_round<T: Float>(x: T) -> T {
    const Z: f64 = 1.0 / 16.0;
    let y = x.abs();
    let y = if_else(lt(y, T::from(Z)), -(-y + Z) + Z, y);
    if_else(lt(x, T::zero()), -y, y)
}

/// Constants of the ellipsoid that the geodesic series need.
struct Ellipsoid {
    a: f64,
    f: f64,
    /// `1 − f`.
    f1: f64,
    /// `e′²`.
    ep2: f64,
    /// The third flattening `n = f / (2 − f)`.
    n: f64,
    b: f64,
    /// Below this `sin σ₁₂`, a short line takes the closed form.
    etol2: f64,
    /// [`A3`] at this `n`.
    a3x: [f64; 6],
    /// [`C3`] at this `n`.
    c3x: [f64; 15],
}

impl Ellipsoid {
    fn new(earth: &EarthModel) -> Self {
        let f = earth.f;
        let f1 = 1.0 - f;
        let e2 = f * (2.0 - f);
        let n = f / (2.0 - f);
        let mut a3x = [0.0; 6];
        for (x, (p, div)) in a3x.iter_mut().zip(&A3) {
            *x = horner_f64(p, n) / div;
        }
        let mut c3x = [0.0; 15];
        for (x, (p, div)) in c3x.iter_mut().zip(&C3) {
            *x = horner_f64(p, n) / div;
        }
        Self {
            a: earth.a_m,
            f,
            f1,
            ep2: e2 / (f1 * f1),
            n,
            b: earth.a_m * f1,
            etol2: 0.1 * TOL2 / (f.abs().max(0.001) * (1.0 - f / 2.0).min(1.0) / 2.0).sqrt(),
            a3x,
            c3x,
        }
    }

    /// `A₃(ε)` (Karney 2013, eq. 24).
    fn a3<T: Float>(&self, eps: T) -> T {
        horner(&self.a3x, eps)
    }

    /// `C₃ₗ(ε)`, `l = 1…5` (Karney 2013, eq. 25).
    fn c3<T: Float>(&self, eps: T) -> [T; 5] {
        let mut out = [T::zero(); 5];
        let mut coeffs = self.c3x.iter();
        let mut mult = T::one();
        for (c, &size) in out.iter_mut().zip(&C3_SIZES) {
            mult *= eps;
            let p = coeffs
                .by_ref()
                .take(size)
                .fold(T::zero(), |acc, &k| acc * eps + k);
            *c = mult * p;
        }
        out
    }

    /// `ε` from `k² = e′² cos² α₀` (Karney 2013, eq. 16), written to keep
    /// digits for small `k²`.
    fn eps<T: Float>(k2: T) -> T {
        k2 / (((T::one() + k2).sqrt() + 1.0) * 2.0 + k2)
    }
}

/// Lengths along a geodesic, in units of `b` (GeographicLib's `Lengths`).
struct Lengths<T> {
    /// Distance `s₁₂ / b`.
    s12b: T,
    /// Reduced length `m₁₂ / b`.
    m12b: T,
    /// Geodesic scale `M₁₂`.
    scale12: T,
    /// Geodesic scale `M₂₁`.
    scale21: T,
}

/// Distance, reduced length and geodesic scales between `σ₁` and `σ₂`
/// (Karney 2013, eqs. 7, 38, 39, 40).
#[allow(clippy::too_many_arguments)] // The arguments are GeographicLib's.
fn lengths<T: Float>(
    g: &Ellipsoid,
    eps: T,
    sig12: T,
    (ssig1, csig1, dn1): (T, T, T),
    (ssig2, csig2, dn2): (T, T, T),
    cbet1: T,
    cbet2: T,
) -> Lengths<T> {
    let a1 = a1m1(eps);
    let c1a = series(&C1, eps);
    let a2 = a2m1(eps);
    let c2a = series(&C2, eps);
    let m0x = a1 - a2;
    let a1 = a1 + 1.0;
    let a2 = a2 + 1.0;
    let b1 = sin_series(ssig2, csig2, &c1a) - sin_series(ssig1, csig1, &c1a);
    let b2 = sin_series(ssig2, csig2, &c2a) - sin_series(ssig1, csig1, &c2a);
    let j12 = m0x * sig12 + (a1 * b1 - a2 * b2);
    // The parentheses keep the cancellation exact for coincident points.
    let m12b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * j12;
    let csig12 = csig1 * csig2 + ssig1 * ssig2;
    let t = (cbet1 - cbet2) * (cbet1 + cbet2) * g.ep2 / (dn1 + dn2);
    Lengths {
        s12b: a1 * (sig12 + b1),
        m12b,
        scale12: csig12 + (t * ssig2 - csig2 * j12) * ssig1 / dn1,
        scale21: csig12 - (t * ssig1 - csig1 * j12) * ssig2 / dn2,
    }
}

/// The positive root `k` of `k⁴ + 2k³ − (x² + y² − 1)k² − 2y²k − y² = 0`,
/// GeographicLib's `Astroid` (Karney 2013, eq. 55).
fn astroid<T: Float>(x: T, y: T) -> T {
    let p0 = x * x;
    let q0 = y * y;
    let r0 = (p0 + q0 - 1.0) / 6.0;
    // On y = 0 with |x| ≤ 1, k = 0; stand in values that keep the rest
    // finite there.
    let degenerate = and(eq(q0, T::zero()), le(r0, T::zero()));
    let p = if_else(degenerate, T::zero(), p0);
    let q = if_else(degenerate, T::one(), q0);
    let r = (p + q - 1.0) / 6.0;
    let s = p * q / 4.0;
    let r2 = r * r;
    let r3 = r * r2;
    let disc = s * (s + r3 * 2.0);
    let real = ge(disc, T::zero());
    // disc ≥ 0: one real cube root, signed to avoid cancellation.
    let sd = disc.max(T::zero()).sqrt();
    let t3 = s + r3;
    let t3 = t3 + if_else(lt(t3, T::zero()), -sd, sd);
    let t = t3.cbrt();
    let t_nonzero = ne(t, T::zero());
    let u_real = r + t + if_else(t_nonzero, r2 / den_or_one(t_nonzero, t), T::zero());
    // disc < 0: three real roots; take the one free of cancellation.
    let ang = (-disc).max(T::zero()).sqrt().atan2(-(s + r3));
    let u_complex = r + r * (ang / 3.0).cos() * 2.0;
    let u = if_else(real, u_real, u_complex);
    let v = (u * u + q).sqrt();
    let v = den_or_one(gt(v, T::zero()), v);
    let u_neg = lt(u, T::zero());
    let uv = if_else(u_neg, q / den_or_one(u_neg, v - u), u + v);
    let w = (uv - q) / (v * 2.0);
    let den = (uv + w * w).sqrt() + w;
    let k = uv / den_or_one(gt(den, T::zero()), den);
    if_else(degenerate, T::zero(), k)
}

/// The output of `Λ₁₂(α₁)` (GeographicLib's `Lambda12`): the longitude
/// mismatch and the geodesic quantities at `α₁`.
#[derive(Clone, Copy)]
struct Lambda12<T> {
    /// `λ₁₂(α₁) − λ₁₂`, the residual Newton's method drives to zero.
    v: T,
    /// `dλ₁₂ / dα₁`.
    dv: T,
    salp2: T,
    calp2: T,
    sig12: T,
    ssig1: T,
    csig1: T,
    ssig2: T,
    csig2: T,
    eps: T,
}

impl<T: Float> Lambda12<T> {
    fn zero() -> Self {
        Self {
            v: T::zero(),
            dv: T::zero(),
            salp2: T::zero(),
            calp2: T::zero(),
            sig12: T::zero(),
            ssig1: T::zero(),
            csig1: T::zero(),
            ssig2: T::zero(),
            csig2: T::zero(),
            eps: T::zero(),
        }
    }

    fn select(cond: T, a: &Self, b: &Self) -> Self {
        Self {
            v: if_else(cond, a.v, b.v),
            dv: if_else(cond, a.dv, b.dv),
            salp2: if_else(cond, a.salp2, b.salp2),
            calp2: if_else(cond, a.calp2, b.calp2),
            sig12: if_else(cond, a.sig12, b.sig12),
            ssig1: if_else(cond, a.ssig1, b.ssig1),
            csig1: if_else(cond, a.csig1, b.csig1),
            ssig2: if_else(cond, a.ssig2, b.ssig2),
            csig2: if_else(cond, a.csig2, b.csig2),
            eps: if_else(cond, a.eps, b.eps),
        }
    }
}

/// The reduced latitude `β` of a point, as `(sin β, cos β, √(1 + e′²
/// sin² β))`, with `cos β` kept at least `TINY`.
struct Reduced<T> {
    sbet: T,
    cbet: T,
    dn: T,
}

/// The longitude difference `Λ₁₂(α₁)` on the ellipsoid for azimuth `α₁`
/// at the first point, minus the target `λ₁₂` (Karney 2013, §5, eqs. 5,
/// 8, 11, 12 and 46).
#[allow(clippy::too_many_arguments)] // The arguments are GeographicLib's.
fn lambda12<T: Float>(
    g: &Ellipsoid,
    p1: &Reduced<T>,
    p2: &Reduced<T>,
    salp1: T,
    calp1: T,
    slam120: T,
    clam120: T,
    diffp: bool,
) -> Lambda12<T> {
    let (sbet1, cbet1, dn1) = (p1.sbet, p1.cbet, p1.dn);
    let (sbet2, cbet2, dn2) = (p2.sbet, p2.cbet, p2.dn);
    // Break the degeneracy of the equatorial line.
    let calp1 = if_else(
        and(eq(sbet1, T::zero()), eq(calp1, T::zero())),
        T::from(-TINY),
        calp1,
    );
    let salp0 = salp1 * cbet1;
    let calp0 = calp1.hypot(salp1 * sbet1);
    let somg1 = salp0 * sbet1;
    let comg1 = calp1 * cbet1;
    let (ssig1, csig1) = normalize(sbet1, comg1);
    // Enforce the symmetry |β₂| = −β₁ exactly.
    let salp2 = if_else(ne(cbet2, cbet1), salp0 / cbet2, salp1);
    let near_pole = lt(cbet1, -sbet1);
    let gap = if_else(
        near_pole,
        (cbet2 - cbet1) * (cbet1 + cbet2),
        (sbet1 - sbet2) * (sbet1 + sbet2),
    );
    let cc = calp1 * cbet1;
    let calp2 = if_else(
        or(ne(cbet2, cbet1), ne(sbet2.abs(), -sbet1)),
        (cc * cc + gap).max(T::zero()).sqrt() / cbet2,
        calp1.abs(),
    );
    let somg2 = salp0 * sbet2;
    let comg2 = calp2 * cbet2;
    let (ssig2, csig2) = normalize(sbet2, comg2);
    let sig12 = (csig1 * ssig2 - ssig1 * csig2)
        .max(T::zero())
        .atan2(csig1 * csig2 + ssig1 * ssig2);
    let somg12 = (comg1 * somg2 - somg1 * comg2).max(T::zero());
    let comg12 = comg1 * comg2 + somg1 * somg2;
    let eta = (somg12 * clam120 - comg12 * slam120).atan2(comg12 * clam120 + somg12 * slam120);
    let eps = Ellipsoid::eps(calp0 * calp0 * g.ep2);
    let c3a = g.c3(eps);
    let b312 = sin_series(ssig2, csig2, &c3a) - sin_series(ssig1, csig1, &c3a);
    let domg12 = salp0 * g.a3(eps) * (sig12 + b312) * (-g.f);
    let dv = if diffp {
        let at_vertex = eq(calp2, T::zero());
        let m12b = lengths(
            g,
            eps,
            sig12,
            (ssig1, csig1, dn1),
            (ssig2, csig2, dn2),
            cbet1,
            cbet2,
        )
        .m12b;
        if_else(
            at_vertex,
            dn1 * (-2.0 * g.f1) / den_or_one(ne(sbet1, T::zero()), sbet1),
            m12b * g.f1 / (den_or_one(not(at_vertex), calp2) * cbet2),
        )
    } else {
        T::zero()
    };
    Lambda12 {
        v: eta + domg12,
        dv,
        salp2,
        calp2,
        sig12,
        ssig1,
        csig1,
        ssig2,
        csig2,
        eps,
    }
}

/// A starting azimuth for Newton's method, and the closed-form solution
/// of very short lines (GeographicLib's `InverseStart`; Karney 2013, §4
/// and §5).
struct Start<T> {
    /// 1 where the line is short enough for the closed form.
    short: T,
    /// The closed form's arc length.
    sig12: T,
    salp1: T,
    calp1: T,
    /// The closed form's azimuth at the second point.
    salp2: T,
    calp2: T,
    /// `dn` at the mean latitude, for the closed form.
    dnm: T,
}

fn inverse_start<T: Float>(
    g: &Ellipsoid,
    p1: &Reduced<T>,
    p2: &Reduced<T>,
    lam12: T,
    slam12: T,
    clam12: T,
) -> Start<T> {
    let (sbet1, cbet1) = (p1.sbet, p1.cbet);
    let (sbet2, cbet2) = (p2.sbet, p2.cbet);
    let sbet12 = sbet2 * cbet1 - cbet2 * sbet1;
    let cbet12 = cbet2 * cbet1 + sbet2 * sbet1;
    let sbet12a = sbet2 * cbet1 + cbet2 * sbet1;
    let shortline = and(
        ge(cbet12, T::zero()),
        and(lt(sbet12, T::from(0.5)), lt(cbet2 * lam12, T::from(0.5))),
    );
    // sin²((β₁ + β₂)/2), and dn there.
    let sb = (sbet1 + sbet2) * (sbet1 + sbet2);
    let cb = (cbet1 + cbet2) * (cbet1 + cbet2);
    let sbetm2 = sb / (sb + cb);
    let dnm = (sbetm2 * g.ep2 + 1.0).sqrt();
    let omg12 = lam12 / (dnm * g.f1);
    let somg12 = if_else(shortline, omg12.sin(), slam12);
    let comg12 = if_else(shortline, omg12.cos(), clam12);

    let salp1 = cbet2 * somg12;
    let cpos = ge(comg12, T::zero());
    let ss = somg12 * somg12;
    let calp1 = if_else(
        cpos,
        sbet12 + cbet2 * sbet1 * ss / den_or_one(cpos, comg12 + 1.0),
        sbet12a - cbet2 * sbet1 * ss / den_or_one(not(cpos), -comg12 + 1.0),
    );
    let ssig12 = salp1.hypot(calp1);
    let csig12 = sbet1 * sbet2 + cbet1 * cbet2 * comg12;

    // Very short lines: the spherical solution at the mean latitude.
    let short = and(shortline, lt(ssig12, T::from(g.etol2)));
    let salp2s = cbet1 * somg12;
    let calp2s =
        sbet12 - cbet1 * sbet2 * if_else(cpos, ss / den_or_one(cpos, comg12 + 1.0), -comg12 + 1.0);
    let (salp2s, calp2s) = normalize(salp2s, calp2s);
    let sig12s = ssig12.atan2(csig12);

    // Nearly antipodal points: start from the astroid (Karney 2013, §5).
    // The spherical start is good enough where n ≥ 0.1, and on a sphere.
    let (salp1, calp1) = if g.n >= 0.1 || g.f <= 0.0 {
        (salp1, calp1)
    } else {
        let antipodal = and(
            not(short),
            and(
                lt(csig12, T::zero()),
                lt(ssig12, cbet1 * cbet1 * (6.0 * g.n.abs() * PI)),
            ),
        );
        // There cos β₁ is well above TINY; elsewhere stand in 1 so the
        // scales below stay finite.
        let cb1 = if_else(antipodal, cbet1, T::one());
        let lam12x = (-slam12).atan2(-clam12);
        let eps = Ellipsoid::eps(sbet1 * sbet1 * g.ep2);
        let lamscale = cb1 * g.a3(eps) * (g.f * PI);
        let betscale = lamscale * cb1;
        let x = lam12x / lamscale;
        let y = sbet12a / betscale;
        // Near the cut the astroid is ill-conditioned; use its limit.
        let strip = and(gt(y, T::from(-TOL1)), gt(x, T::from(-1.0 - XTHRESH)));
        let salp1_strip = (-x).min(T::one());
        let calp1_strip = -(-(salp1_strip * salp1_strip) + 1.0).max(T::zero()).sqrt();
        let k = astroid(x, y);
        let omg12a = lamscale * (-x * k / (k + 1.0));
        let somg12a = omg12a.sin();
        let comg12a = -omg12a.cos();
        let salp1_ast = cbet2 * somg12a;
        let one_minus = -comg12a + 1.0;
        let calp1_ast = sbet12a
            - cbet2 * sbet1 * somg12a * somg12a / den_or_one(gt(one_minus, T::zero()), one_minus);
        (
            if_else(antipodal, if_else(strip, salp1_strip, salp1_ast), salp1),
            if_else(antipodal, if_else(strip, calp1_strip, calp1_ast), calp1),
        )
    };
    // Sanity check on the start; NaN falls through to the normalization.
    let bad = le(salp1, T::zero());
    let (ns, nc) = normalize(salp1, calp1);
    Start {
        short,
        sig12: sig12s,
        salp1: if_else(bad, T::one(), ns),
        calp1: if_else(bad, T::zero(), nc),
        salp2: salp2s,
        calp2: calp2s,
        dnm,
    }
}

/// One arm of the inverse problem, before undoing the symmetry swaps.
struct Arm<T> {
    salp1: T,
    calp1: T,
    salp2: T,
    calp2: T,
    sig12: T,
    s12: T,
    m12: T,
    scale12: T,
    scale21: T,
}

impl<T: Float> Arm<T> {
    fn select(cond: T, a: &Self, b: &Self) -> Self {
        Self {
            salp1: if_else(cond, a.salp1, b.salp1),
            calp1: if_else(cond, a.calp1, b.calp1),
            salp2: if_else(cond, a.salp2, b.salp2),
            calp2: if_else(cond, a.calp2, b.calp2),
            sig12: if_else(cond, a.sig12, b.sig12),
            s12: if_else(cond, a.s12, b.s12),
            m12: if_else(cond, a.m12, b.m12),
            scale12: if_else(cond, a.scale12, b.scale12),
            scale21: if_else(cond, a.scale21, b.scale21),
        }
    }
}

/// Newton's method on `Λ₁₂(α₁) = λ₁₂`, safeguarded by a bracket and
/// bisection (GeographicLib's loop in `GenInverse`).
#[allow(clippy::too_many_arguments)] // The arguments are GeographicLib's.
fn newton<T: Float>(
    g: &Ellipsoid,
    p1: &Reduced<T>,
    p2: &Reduced<T>,
    slam12: T,
    clam12: T,
    start_salp1: T,
    start_calp1: T,
) -> Arm<T> {
    let (mut salp1, mut calp1) = (start_salp1, start_calp1);
    let (mut salp1a, mut calp1a) = (T::from(TINY), T::one());
    let (mut salp1b, mut calp1b) = (T::from(TINY), -T::one());
    let (mut tripn, mut tripb) = (T::zero(), T::zero());
    let mut done = T::zero();
    let mut last = Lambda12::zero();
    for numit in 0..=MAXIT2 {
        let l = lambda12(g, p1, p2, salp1, calp1, slam12, clam12, numit < MAXIT1);
        let v = l.v;
        let threshold = if_else(tripn, T::from(8.0 * TOL0), T::from(TOL0));
        let stop = if numit == MAXIT2 {
            T::one()
        } else {
            or(tripb, not(ge(v.abs(), threshold)))
        };
        let fresh = not(done);
        last = Lambda12::select(fresh, &l, &last);
        let active = and(fresh, not(stop));

        // Shrink the bracket.
        let late = if numit > MAXIT1 { T::one() } else { T::zero() };
        let ratio = calp1 / salp1;
        let up_b = and(gt(v, T::zero()), or(late, gt(ratio, calp1b / salp1b)));
        let up_a = and(
            not(up_b),
            and(lt(v, T::zero()), or(late, lt(ratio, calp1a / salp1a))),
        );
        let nsalp1b = if_else(up_b, salp1, salp1b);
        let ncalp1b = if_else(up_b, calp1, calp1b);
        let nsalp1a = if_else(up_a, salp1, salp1a);
        let ncalp1a = if_else(up_a, calp1, calp1a);

        // A Newton step, where the slope is positive and the step stays in
        // (0, π).
        let (newton_ok, ns, nc) = if numit + 1 < MAXIT1 {
            let slope_ok = gt(l.dv, T::zero());
            let dalp1 = -v / den_or_one(slope_ok, l.dv);
            let (sd, cd) = (dalp1.sin(), dalp1.cos());
            let nsalp1 = salp1 * cd + calp1 * sd;
            let ok = and(
                slope_ok,
                and(lt(dalp1.abs(), T::from(PI)), gt(nsalp1, T::zero())),
            );
            let (ns, nc) = normalize(nsalp1, calp1 * cd - salp1 * sd);
            (ok, ns, nc)
        } else {
            (T::zero(), salp1, calp1)
        };
        // Otherwise bisect the bracket.
        let (bs, bc) = normalize((nsalp1a + nsalp1b) * 0.5, (ncalp1a + ncalp1b) * 0.5);
        let trip_bisect = or(
            lt((nsalp1a - bs).abs() + (ncalp1a - bc), T::from(TOLB)),
            lt((bs - nsalp1b).abs() + (bc - ncalp1b), T::from(TOLB)),
        );

        salp1 = if_else(active, if_else(newton_ok, ns, bs), salp1);
        calp1 = if_else(active, if_else(newton_ok, nc, bc), calp1);
        salp1a = if_else(active, nsalp1a, salp1a);
        calp1a = if_else(active, ncalp1a, calp1a);
        salp1b = if_else(active, nsalp1b, salp1b);
        calp1b = if_else(active, ncalp1b, calp1b);
        tripn = if_else(
            active,
            and(newton_ok, le(v.abs(), T::from(16.0 * TOL0))),
            tripn,
        );
        tripb = if_else(active, and(not(newton_ok), trip_bisect), tripb);
        done = or(done, stop);
        // A native solve stops here; a trace runs out the count with the
        // solution held fixed.
        if done.constant() == Some(1.0) {
            break;
        }
    }
    let len = lengths(
        g,
        last.eps,
        last.sig12,
        (last.ssig1, last.csig1, p1.dn),
        (last.ssig2, last.csig2, p2.dn),
        p1.cbet,
        p2.cbet,
    );
    Arm {
        salp1,
        calp1,
        salp2: last.salp2,
        calp2: last.calp2,
        sig12: last.sig12,
        s12: len.s12b * g.b,
        m12: len.m12b * g.b,
        scale12: len.scale12,
        scale21: len.scale21,
    }
}

/// The meridian arm of the inverse problem: the line along the meridian
/// through both points, and 1 where it is the shortest path (Karney 2013,
/// §4). A meridian stops being shortest past a conjugate point, where the
/// reduced length turns negative.
fn meridian_arm<T: Float>(
    g: &Ellipsoid,
    p1: &Reduced<T>,
    p2: &Reduced<T>,
    candidate: T,
    slam12: T,
    clam12: T,
) -> (T, Arm<T>) {
    let (ssig1, csig1) = (p1.sbet, clam12 * p1.cbet);
    let (ssig2, csig2) = (p2.sbet, p2.cbet);
    let sig12m = (csig1 * ssig2 - ssig1 * csig2)
        .max(T::zero())
        .atan2(csig1 * csig2 + ssig1 * ssig2);
    let lm = lengths(
        g,
        T::from(g.n),
        sig12m,
        (ssig1, csig1, p1.dn),
        (ssig2, csig2, p2.dn),
        p1.cbet,
        p2.cbet,
    );
    // A meridian is the shortest path unless it passes a conjugate point.
    let meridian = and(
        candidate,
        or(lt(sig12m, T::from(TOL2)), ge(lm.m12b, T::zero())),
    );
    let tiny_line = or(
        lt(sig12m, T::from(3.0 * TINY)),
        and(
            lt(sig12m, T::from(TOL0)),
            or(lt(lm.s12b, T::zero()), lt(lm.m12b, T::zero())),
        ),
    );
    let arm_meridian = Arm {
        salp1: slam12,
        calp1: clam12,
        salp2: T::zero(),
        calp2: T::one(),
        sig12: if_else(tiny_line, T::zero(), sig12m),
        s12: if_else(tiny_line, T::zero(), lm.s12b * g.b),
        m12: if_else(tiny_line, T::zero(), lm.m12b * g.b),
        scale12: lm.scale12,
        scale21: lm.scale21,
    };
    (meridian, arm_meridian)
}

/// The reduced latitude of a geodetic latitude.
fn reduced<T: Float>(g: &Ellipsoid, lat: T) -> Reduced<T> {
    let (sbet, cbet) = normalize(lat.sin() * g.f1, lat.cos());
    let cbet = cbet.max(T::from(TINY));
    Reduced {
        sbet,
        cbet,
        dn: (sbet * sbet * g.ep2 + 1.0).sqrt(),
    }
}

// ---------------------------------------------------------------------------
// Geodesics: the inverse and direct problems
// ---------------------------------------------------------------------------

/// The shortest path on the ellipsoid from `(lat1_rad, lon1_rad)` to
/// `(lat2_rad, lon2_rad)`: its length, its azimuths at both ends, and its
/// reduced length and geodesic scales.
///
/// Karney's algorithm (Karney 2013, §§3–5; GeographicLib 2.1
/// `Geodesic::GenInverse`). Meridional and equatorial lines and very short
/// lines take closed forms; otherwise the azimuth at the first point
/// solves `Λ₁₂(α₁) = λ₂ − λ₁` (eq. 46) by Newton's method from a
/// spherical or, for nearly antipodal points, an astroid start (§5),
/// safeguarded by bisection. It converges for every pair of points,
/// antipodal ones included; there the azimuth is one of the equally short
/// paths.
///
/// Errors on WGS 84 are about 15 nm in distance and `10⁻¹⁵` rad in
/// azimuth (Karney 2013, §9). For `f < 0` (a prolate ellipsoid) the
/// astroid start is not ported, and Newton's method starts from the
/// sphere.
///
/// Traceable: the arms are joined with [`if_else`] and Newton's method
/// runs a fixed `MAXIT2 = 83` steps when traced, holding the solution once
/// it converges, so derivatives are those of the converged solve.
pub fn geodesic_inverse<T: Float>(
    lat1_rad: T,
    lon1_rad: T,
    lat2_rad: T,
    lon2_rad: T,
    earth: &EarthModel,
) -> GeodesicInverse<T> {
    let g = Ellipsoid::new(earth);

    // λ₁₂ in [-π, π], positive, with the sign kept in lonsign. An exact
    // half turn keeps the sign of the raw difference.
    let raw = lon2_rad - lon1_rad;
    let lon12 = wrap_to_pi(raw);
    let lon12 = if_else(
        and(eq(lon12, T::from(-PI)), gt(raw, T::zero())),
        T::from(PI),
        lon12,
    );
    let lonsign = if_else(lt(lon12, T::zero()), -T::one(), T::one());
    let lam12 = lon12 * lonsign;
    // sin and cos of λ₁₂ from its supplement past π/2, so that sin π is 0
    // exactly.
    let lam12s = -lam12 + PI;
    let supp = gt(lam12, T::from(FRAC_PI_2));
    let slam12 = if_else(supp, lam12s.sin(), lam12.sin());
    let clam12 = if_else(supp, -lam12s.cos(), lam12.cos());

    // Swap so that |φ₁| ≥ |φ₂|, then flip so that φ₁ ≤ 0.
    let lat1 = ang_round(lat1_rad);
    let lat2 = ang_round(lat2_rad);
    let swap = lt(lat1.abs(), lat2.abs());
    let swapp = if_else(swap, -T::one(), T::one());
    let lonsign = lonsign * swapp;
    let (lat1, lat2) = (if_else(swap, lat2, lat1), if_else(swap, lat1, lat2));
    let latsign = if_else(lt(lat1, T::zero()), T::one(), -T::one());
    let lat1 = lat1 * latsign;
    let lat2 = lat2 * latsign;

    let p1 = reduced(&g, lat1);
    let mut p2 = reduced(&g, lat2);
    // Make β₂ = ±β₁ exact where it is meant to be.
    let near_pole = lt(p1.cbet, -p1.sbet);
    p2.sbet = if_else(
        and(near_pole, eq(p2.cbet, p1.cbet)),
        p1.sbet.copysign(p2.sbet),
        p2.sbet,
    );
    p2.cbet = if_else(
        and(not(near_pole), eq(p2.sbet.abs(), -p1.sbet)),
        p1.cbet,
        p2.cbet,
    );
    p2.dn = (p2.sbet * p2.sbet * g.ep2 + 1.0).sqrt();

    // Arm 1: both points on one meridian.
    let meridian_candidate = or(le(lat1, T::from(-FRAC_PI_2)), eq(slam12, T::zero()));
    let (meridian, arm_meridian) = meridian_arm(&g, &p1, &p2, meridian_candidate, slam12, clam12);

    // Arm 2: both points on the equator, and the equator is shortest.
    let equator_short = if g.f <= 0.0 {
        T::one()
    } else {
        ge(lam12s, T::from(g.f * PI))
    };
    let equatorial = and(not(meridian), and(eq(p1.sbet, T::zero()), equator_short));
    let sig12e = lam12 / g.f1;
    let arm_equator = Arm {
        salp1: T::one(),
        calp1: T::zero(),
        salp2: T::one(),
        calp2: T::zero(),
        sig12: sig12e,
        s12: lam12 * g.a,
        m12: sig12e.sin() * g.b,
        scale12: sig12e.cos(),
        scale21: sig12e.cos(),
    };

    // Arm 3: a very short line, in closed form.
    let start = inverse_start(&g, &p1, &p2, lam12, slam12, clam12);
    let sig_dnm = start.sig12 / start.dnm;
    let arm_short = Arm {
        salp1: start.salp1,
        calp1: start.calp1,
        salp2: start.salp2,
        calp2: start.calp2,
        sig12: start.sig12,
        s12: start.sig12 * start.dnm * g.b,
        m12: start.dnm * start.dnm * sig_dnm.sin() * g.b,
        scale12: sig_dnm.cos(),
        scale21: sig_dnm.cos(),
    };

    // Arm 4: Newton's method. A native call skips it when another arm
    // holds.
    let closed = or(meridian, or(equatorial, start.short));
    let arm_newton = if closed.constant() == Some(1.0) {
        Arm::select(T::one(), &arm_short, &arm_short)
    } else {
        newton(&g, &p1, &p2, slam12, clam12, start.salp1, start.calp1)
    };

    let arm = Arm::select(
        meridian,
        &arm_meridian,
        &Arm::select(
            equatorial,
            &arm_equator,
            &Arm::select(start.short, &arm_short, &arm_newton),
        ),
    );

    // Undo the swaps and flips.
    let salp1 = if_else(swap, arm.salp2, arm.salp1) * swapp * lonsign;
    let calp1 = if_else(swap, arm.calp2, arm.calp1) * swapp * latsign;
    let salp2 = if_else(swap, arm.salp1, arm.salp2) * swapp * lonsign;
    let calp2 = if_else(swap, arm.calp1, arm.calp2) * swapp * latsign;
    GeodesicInverse {
        // Adding zero turns -0 into 0.
        distance_m: arm.s12 + T::zero(),
        azimuth1_rad: salp1.atan2(calp1),
        azimuth2_rad: salp2.atan2(calp2),
        arc_rad: arm.sig12,
        reduced_length_m: arm.m12 + T::zero(),
        scale12: if_else(swap, arm.scale21, arm.scale12),
        scale21: if_else(swap, arm.scale12, arm.scale21),
    }
}

/// The end of the geodesic from `(lat1_rad, lon1_rad)` along
/// `azimuth1_rad` for `distance_m` on the ellipsoid, with the azimuth
/// there and the reduced length and geodesic scales.
///
/// Karney's solution (Karney 2013, §§2–3; GeographicLib 2.1
/// `GeodesicLine::GenPosition`): the distance maps to the arc length on
/// the auxiliary sphere through the reverted series `C′₁` (eq. 20), with
/// one Newton correction when `|f| > 0.01`, and the longitude follows from
/// eq. 8. No iteration, so it traces as is. A negative distance goes
/// backwards. The end longitude is wrapped to `[-π, π)`.
pub fn geodesic_direct<T: Float>(
    lat1_rad: T,
    lon1_rad: T,
    azimuth1_rad: T,
    distance_m: T,
    earth: &EarthModel,
) -> GeodesicDirect<T> {
    let g = Ellipsoid::new(earth);
    let azi1 = ang_round(azimuth1_rad);
    let (salp1, calp1) = (azi1.sin(), azi1.cos());
    let p1 = reduced(&g, ang_round(lat1_rad));
    let (sbet1, cbet1, dn1) = (p1.sbet, p1.cbet, p1.dn);

    // α₀, and σ₁ and ω₁ from tan β₁ = tan σ₁ cos α₁ (eqs. 5, 11, 12).
    let salp0 = salp1 * cbet1;
    let calp0 = calp1.hypot(salp1 * sbet1);
    let somg1 = salp0 * sbet1;
    let comg1 = if_else(
        or(ne(sbet1, T::zero()), ne(calp1, T::zero())),
        cbet1 * calp1,
        T::one(),
    );
    let (ssig1, csig1) = normalize(sbet1, comg1);

    let k2 = calp0 * calp0 * g.ep2;
    let eps = Ellipsoid::eps(k2);
    let a1 = a1m1(eps);
    let c1a = series(&C1, eps);
    let b11 = sin_series(ssig1, csig1, &c1a);
    let (sb, cb) = (b11.sin(), b11.cos());
    let stau1 = ssig1 * cb + csig1 * sb;
    let ctau1 = csig1 * cb - ssig1 * sb;
    let c1pa = series(&C1P, eps);
    let a2 = a2m1(eps);
    let c2a = series(&C2, eps);
    let b21 = sin_series(ssig1, csig1, &c2a);
    let c3a = g.c3(eps);
    let a3c = salp0 * g.a3(eps) * (-g.f);
    let b31 = sin_series(ssig1, csig1, &c3a);

    // The distance to the arc length σ₁₂ (eqs. 7, 20).
    let tau12 = distance_m / ((a1 + 1.0) * g.b);
    let (s, c) = (tau12.sin(), tau12.cos());
    let mut b12 = -sin_series(stau1 * c + ctau1 * s, ctau1 * c - stau1 * s, &c1pa);
    let mut sig12 = tau12 - (b12 - b11);
    if g.f.abs() > 0.01 {
        // The reverted series loses accuracy past |f| = 0.01: one Newton
        // step on s(σ) corrects it.
        let (ss12, cs12) = (sig12.sin(), sig12.cos());
        let ssig2 = ssig1 * cs12 + csig1 * ss12;
        let csig2 = csig1 * cs12 - ssig1 * ss12;
        b12 = sin_series(ssig2, csig2, &c1a);
        let serr = (a1 + 1.0) * (sig12 + (b12 - b11)) - distance_m / g.b;
        sig12 -= serr / (ssig2 * ssig2 * k2 + 1.0).sqrt();
        let (ss12, cs12) = (sig12.sin(), sig12.cos());
        let ssig2 = ssig1 * cs12 + csig1 * ss12;
        let csig2 = csig1 * cs12 - ssig1 * ss12;
        b12 = sin_series(ssig2, csig2, &c1a);
    }
    let (ssig12, csig12) = (sig12.sin(), sig12.cos());
    let ssig2 = ssig1 * csig12 + csig1 * ssig12;
    let csig2 = csig1 * csig12 - ssig1 * ssig12;
    let dn2 = (ssig2 * ssig2 * k2 + 1.0).sqrt();
    let ab1 = (a1 + 1.0) * (b12 - b11);

    // The end point (eqs. 5, 6, 8).
    let sbet2 = calp0 * ssig2;
    let cbet2 = salp0.hypot(calp0 * csig2);
    // salp0 = 0 and csig2 = 0: the line passes over a pole.
    let over_pole = eq(cbet2, T::zero());
    let cbet2 = if_else(over_pole, T::from(TINY), cbet2);
    let csig2 = if_else(over_pole, T::from(TINY), csig2);
    let salp2 = salp0;
    let calp2 = calp0 * csig2;
    let somg2 = salp0 * ssig2;
    let comg2 = csig2;
    let e = if_else(lt(salp0, T::zero()), -T::one(), T::one());
    let omg12 = e
        * (sig12 - (ssig2.atan2(csig2) - ssig1.atan2(csig1))
            + ((e * somg2).atan2(comg2) - (e * somg1).atan2(comg1)));
    let lam12 = omg12 + a3c * (sig12 + (sin_series(ssig2, csig2, &c3a) - b31));

    // Reduced length and geodesic scales (eqs. 38–40).
    let b22 = sin_series(ssig2, csig2, &c2a);
    let ab2 = (a2 + 1.0) * (b22 - b21);
    let j12 = (a1 - a2) * sig12 + (ab1 - ab2);
    let m12 = ((dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2)) - csig1 * csig2 * j12) * g.b;
    let t = k2 * (ssig2 - ssig1) * (ssig2 + ssig1) / (dn1 + dn2);
    GeodesicDirect {
        lat2_rad: sbet2.atan2(cbet2 * g.f1),
        lon2_rad: wrap_to_pi(lon1_rad + lam12),
        azimuth2_rad: salp2.atan2(calp2),
        arc_rad: sig12,
        reduced_length_m: m12,
        scale12: csig12 + (t * ssig2 - csig2 * j12) * ssig1 / dn1,
        scale21: csig12 - (t * ssig1 - csig1 * j12) * ssig2 / dn2,
    }
}
