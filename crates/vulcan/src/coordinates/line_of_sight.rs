//! Line-of-sight geometry: look angles and their rates, rays against
//! spheres, planes and the ellipsoid, cones, projections, the ground track
//! point, the horizon and Earth blockage.
//!
//! Every function is branch-free and traces. A test such as "does the ray
//! hit" returns a flag as `T`, 1 or 0, beside the distance, and the
//! distance stays finite either way; [`RayHit::distance_m`] and
//! [`RayCrossing::first_m`] wrap the `f64` results in an [`Option`].
//! Ranges and range rates are [`range_m`](crate::frame_kinematics::range_m)
//! and [`range_rate_mps`](crate::frame_kinematics::range_rate_mps).
//!
//! ```
//! use atlas::linalg::Vector3;
//! use vulcan::earth::WGS84;
//! use vulcan::line_of_sight::{earth_clearance, ray_ellipsoid_crossing};
//!
//! // Looking straight down from 400 km over the equator meets the
//! // surface 400 km ahead.
//! let r_ecef_m = Vector3::new(WGS84.a_m + 400e3, 0.0, 0.0);
//! let hit = ray_ellipsoid_crossing(&r_ecef_m, &Vector3::new(-1.0, 0.0, 0.0), &WGS84);
//! assert!((hit.first_m().unwrap() - 400e3).abs() < 1e-6);
//!
//! // Two satellites on opposite sides of the Earth cannot see each other.
//! let far_side = Vector3::new(-WGS84.a_m - 400e3, 0.0, 0.0);
//! assert!(earth_clearance(&r_ecef_m, &far_side, &WGS84) < 0.0);
//! ```

use atlas::linalg::Vector3;
use atlas::{Float, and, ge, gt, if_else, le, lt, not, or};

use crate::earth::EarthModel;
use crate::geodetic::{Lla, ecef_from_lla, lla_from_ecef};

/// Below this length, in m, a relative position is taken as zero.
const COINCIDENT_M: f64 = 1e-10;

/// A ray against a surface it crosses at most once: a plane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayHit<T> {
    /// 1 where the ray meets the surface ahead of its origin, 0 where it
    /// is parallel or the crossing is behind.
    pub hit: T,
    /// Distance along the ray to the crossing, in m; finite, and
    /// meaningless where `hit` is 0.
    pub t_m: T,
}

impl RayHit<f64> {
    /// The distance to the crossing, if the ray meets the surface ahead.
    pub fn distance_m(&self) -> Option<f64> {
        (self.hit > 0.5).then_some(self.t_m)
    }
}

/// A ray against a closed surface: a sphere or the ellipsoid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RayCrossing<T> {
    /// 1 where the line of the ray meets the surface and the exit is ahead
    /// of the origin, 0 otherwise.
    pub hit: T,
    /// Distance along the ray to the entry, in m; negative when the origin
    /// is inside.
    pub entry_m: T,
    /// Distance along the ray to the exit, in m.
    pub exit_m: T,
}

impl<T: Float> RayCrossing<T> {
    /// The first crossing ahead of the origin, in m: the entry, or the
    /// exit from inside. Meaningless where `hit` is 0.
    pub fn first_crossing_m(&self) -> T {
        if_else(ge(self.entry_m, T::zero()), self.entry_m, self.exit_m)
    }
}

impl RayCrossing<f64> {
    /// The first crossing ahead of the origin, if the ray meets the
    /// surface.
    pub fn first_m(&self) -> Option<f64> {
        (self.hit > 0.5).then(|| self.first_crossing_m())
    }
}

/// `v / |v|` and 1, or `+x` and 0 where `v` is zero, so that branch stays
/// finite and the caller can refuse it.
fn unit<T: Float>(v: &Vector3<T>) -> (Vector3<T>, T) {
    let n2 = v.dot(v);
    let zero = lt(n2, T::from(COINCIDENT_M * COINCIDENT_M));
    let n = if_else(zero, T::one(), n2).sqrt();
    (
        Vector3::new(
            if_else(zero, T::one(), v.x / n),
            if_else(zero, T::zero(), v.y / n),
            if_else(zero, T::zero(), v.z / n),
        ),
        not(zero),
    )
}

/// Azimuth (clockwise from north) and elevation (positive up) of the line
/// of sight `r_rel_ned_m`, in rad.
///
/// The line runs from observer to target in the observer's NED frame:
/// `az = atan2(e, n)`, `el = atan2(-d, √(n² + e²))`.
///
/// Both are zero where target and observer coincide, and the azimuth is
/// zero looking straight up or down; stand-ins keep the derivatives finite
/// there. The order is azimuth then elevation, the C++ Vulcan's.
pub fn los_angles_rad<T: Float>(r_rel_ned_m: &Vector3<T>) -> (T, T) {
    let (n, e, d) = (r_rel_ned_m.x, r_rel_ned_m.y, r_rel_ned_m.z);
    let horizontal2 = n * n + e * e;
    let tiny = T::from(COINCIDENT_M * COINCIDENT_M);
    let coincident = lt(horizontal2 + d * d, tiny);
    let vertical = lt(horizontal2, tiny);
    let horizontal = if_else(vertical, T::one(), horizontal2).sqrt();
    let horizontal = if_else(vertical, T::zero(), horizontal);
    let azimuth = if_else(vertical, T::zero(), e).atan2(if_else(vertical, T::one(), n));
    let elevation =
        if_else(coincident, T::zero(), -d).atan2(if_else(coincident, T::one(), horizontal));
    (azimuth, elevation)
}

/// Rates of the [line-of-sight angles](los_angles_rad), in rad/s.
///
/// `r_rel_ned_m` and `v_rel_ned_mps` are the target's position and
/// velocity relative to the observer, in the observer's NED frame; the
/// frame's own rotation is the caller's.
///
/// Differentiating the `atan2`s: `daz/dt = (n ė − e ṅ) / h²` and `del/dt
/// = (d ḣ − ḋ h) / ρ²`, with `h = √(n² + e²)`, `ḣ = (n ṅ + e ė) / h` and
/// `ρ² = h² + d²`. Each is zero where its angle is undefined.
pub fn los_rates_radps<T: Float>(r_rel_ned_m: &Vector3<T>, v_rel_ned_mps: &Vector3<T>) -> (T, T) {
    let (n, e, d) = (r_rel_ned_m.x, r_rel_ned_m.y, r_rel_ned_m.z);
    let (vn, ve, vd) = (v_rel_ned_mps.x, v_rel_ned_mps.y, v_rel_ned_mps.z);
    let horizontal2 = n * n + e * e;
    let range2 = horizontal2 + d * d;
    let tiny = T::from(COINCIDENT_M * COINCIDENT_M);
    let coincident = lt(range2, tiny);
    let vertical = lt(horizontal2, tiny);
    let h2 = if_else(vertical, T::one(), horizontal2);
    let h = h2.sqrt();
    let az_rate = if_else(vertical, T::zero(), (n * ve - e * vn) / h2);
    let h_rate = if_else(vertical, T::zero(), (n * vn + e * ve) / h);
    let h = if_else(vertical, T::zero(), h);
    let el_rate = if_else(
        coincident,
        T::zero(),
        (-vd * h + d * h_rate) / if_else(coincident, T::one(), range2),
    );
    (az_rate, el_rate)
}

/// Where the ray from `origin_m` along `direction` crosses the sphere of
/// `radius_m` about `center_m`, as distances along the ray in m.
///
/// With `t_ca = (c − o)·û` the distance to closest approach and `d² = |c −
/// o|² − t_ca²` the squared miss distance, the crossings are `t_ca ∓ √(r²
/// − d²)`. The direction need not be a unit vector; a zero direction is
/// no ray, and misses. The C++ Vulcan
/// returned −1 for a miss, which is also a valid distance behind the
/// origin; here the flag says.
pub fn ray_sphere_crossing<T: Float>(
    origin_m: &Vector3<T>,
    direction: &Vector3<T>,
    center_m: &Vector3<T>,
    radius_m: T,
) -> RayCrossing<T> {
    let (u, is_ray) = unit(direction);
    let oc = center_m - origin_m;
    let tca = oc.dot(&u);
    let d2 = oc.dot(&oc) - tca * tca;
    let r2 = radius_m * radius_m;
    let meets = le(d2, r2);
    let thc = (r2 - d2).max(T::zero()).sqrt();
    let exit_m = tca + thc;
    RayCrossing {
        hit: and(is_ray, and(meets, ge(exit_m, T::zero()))),
        entry_m: tca - thc,
        exit_m,
    }
}

/// Where the ray from `origin_m` along `direction` crosses the plane
/// through `plane_point_m` with normal `normal`, at `t = ((p − o)·n̂) /
/// (û·n̂)` in m.
///
/// A ray within `1e-12` of parallel misses; the direction and normal need
/// not be unit vectors, and a zero direction or normal misses.
pub fn ray_plane_crossing<T: Float>(
    origin_m: &Vector3<T>,
    direction: &Vector3<T>,
    normal: &Vector3<T>,
    plane_point_m: &Vector3<T>,
) -> RayHit<T> {
    let (u, is_ray) = unit(direction);
    let (n, is_plane) = unit(normal);
    let denom = u.dot(&n);
    let parallel = or(lt(denom.abs(), T::from(1e-12)), not(and(is_ray, is_plane)));
    let t_m = (plane_point_m - origin_m).dot(&n) / if_else(parallel, T::one(), denom);
    let t_m = if_else(parallel, T::zero(), t_m);
    RayHit {
        hit: and(not(parallel), ge(t_m, T::zero())),
        t_m,
    }
}

/// Where the ray from `r_ecef_m` along `direction` crosses the surface of
/// the ellipsoid, as distances along the ray in m.
///
/// Scaling the axes by `(1/a, 1/a, 1/b)` makes the ellipsoid a unit sphere
/// and the ray `o′ + t u′`; the crossings solve `A t² + 2B t + C = 0` with
/// `A = u′·u′`, `B = o′·u′`, `C = o′·o′ − 1`, taken as `q = −(B + sgn B
/// √(B² − AC))`, `t = q/A` and `C/q` so neither root loses digits (Press
/// et al., *Numerical Recipes*, 3rd ed., §5.6). The C++ Vulcan took the
/// square root of `|disc| + 1e-15` and so reported a crossing for every
/// ray; here a miss is a miss, as is a zero direction.
pub fn ray_ellipsoid_crossing<T: Float>(
    r_ecef_m: &Vector3<T>,
    direction: &Vector3<T>,
    earth: &EarthModel,
) -> RayCrossing<T> {
    let (unit_dir, is_ray) = unit(direction);
    let scale: Vector3<T> =
        Vector3::new(1.0 / earth.a_m, 1.0 / earth.a_m, 1.0 / earth.b_m).map(T::from);
    let origin = r_ecef_m.component_mul(&scale);
    let dir = unit_dir.component_mul(&scale);
    let a = dir.dot(&dir);
    let b = origin.dot(&dir);
    let c = origin.dot(&origin) - 1.0;
    let b2 = b * b;
    let disc = b2 - a * c;
    let meets = ge(disc, T::zero());
    let root = disc.max(T::zero()).sqrt();
    let q = -(b + if_else(lt(b, T::zero()), -root, root));
    // q is zero only for a ray tangent at its origin on the surface (b = 0
    // and c = 0), where both crossings are 0.
    let q_zero = lt(q.abs(), T::from(f64::MIN_POSITIVE));
    let t1 = q / a;
    let t2 = if_else(q_zero, T::zero(), c / if_else(q_zero, T::one(), q));
    let entry_m = t1.min(t2);
    let exit_m = t1.max(t2);
    RayCrossing {
        hit: and(is_ray, and(meets, ge(exit_m, T::zero()))),
        entry_m,
        exit_m,
    }
}

/// The angle between the cone axis `axis` from `apex_m` and the
/// direction to `point_m`, in rad, in `[0, π]`.
///
/// `atan2(|â × p̂|, â·p̂)`, well conditioned near both 0 and π. Zero where
/// the point is at the apex; π, outside every cone, for a zero axis.
pub fn off_axis_angle_rad<T: Float>(
    point_m: &Vector3<T>,
    apex_m: &Vector3<T>,
    axis: &Vector3<T>,
) -> T {
    let to_point = point_m - apex_m;
    let at_apex = lt(
        to_point.dot(&to_point),
        T::from(COINCIDENT_M * COINCIDENT_M),
    );
    let (p, _) = unit(&to_point);
    let (a, has_axis) = unit(axis);
    let cross = a.cross(&p);
    let s2 = cross.dot(&cross);
    let tiny = T::from(f64::MIN_POSITIVE);
    let s = if_else(
        lt(s2, tiny),
        T::zero(),
        if_else(lt(s2, tiny), T::one(), s2).sqrt(),
    );
    if_else(
        at_apex,
        T::zero(),
        if_else(has_axis, s.atan2(a.dot(&p)), T::from(core::f64::consts::PI)),
    )
}

/// 1 where `point_m` lies within the cone of half-angle `half_angle_rad`
/// about `axis` from `apex_m`, such as a sensor's field of view, else 0.
///
/// A point at the apex is inside; with a zero axis nothing else is. [`off_axis_angle_rad`] is the smooth quantity
/// behind it, for optimizers.
pub fn point_in_cone<T: Float>(
    point_m: &Vector3<T>,
    apex_m: &Vector3<T>,
    axis: &Vector3<T>,
    half_angle_rad: T,
) -> T {
    le(off_axis_angle_rad(point_m, apex_m, axis), half_angle_rad)
}

/// `point_m` projected onto the plane through `plane_point_m` with normal
/// `normal`: `p − ((p − q)·n̂) n̂`.
///
/// The normal need not be a unit vector; a zero normal defines no plane
/// and leaves the point where it is.
pub fn project_onto_plane<T: Float>(
    point_m: &Vector3<T>,
    normal: &Vector3<T>,
    plane_point_m: &Vector3<T>,
) -> Vector3<T> {
    let (n, has_normal) = unit(normal);
    let n = n * has_normal;
    point_m - n * (point_m - plane_point_m).dot(&n)
}

/// The point on the ellipsoid under `r_ecef_m` along the ellipsoid normal:
/// its geodetic latitude and longitude at height 0.
pub fn ground_track_point<T: Float>(r_ecef_m: &Vector3<T>, earth: &EarthModel) -> Lla<T> {
    let lla = lla_from_ecef(r_ecef_m, earth);
    Lla {
        alt_m: T::zero(),
        ..lla
    }
}

/// [`ground_track_point`] in ECEF, in m.
pub fn ground_track_ecef_m<T: Float>(r_ecef_m: &Vector3<T>, earth: &EarthModel) -> Vector3<T> {
    ecef_from_lla(&ground_track_point(r_ecef_m, earth), earth)
}

/// Straight-line distance from height `alt_m` above a sphere of radius
/// `radius_m` to the horizon, the tangent point: `√(h (2R + h))`, in m.
///
/// The C++ Vulcan called this the distance along the surface; that is
/// [`horizon_arc_m`]. Zero at and below the surface.
pub fn horizon_range_m<T: Float>(alt_m: T, radius_m: f64) -> T {
    let h = alt_m.max(T::zero());
    let r2 = h * (h + 2.0 * radius_m);
    if_else(
        gt(r2, T::zero()),
        if_else(gt(r2, T::zero()), r2, T::one()).sqrt(),
        T::zero(),
    )
}

/// Distance along the surface of a sphere of radius `radius_m` from the
/// point under height `alt_m` to the horizon, in m.
///
/// `R acos(R / (R + h))`, written `R atan2(√(h (2R + h)), R)`, which keeps
/// its digits at low heights. Zero at and below the surface.
pub fn horizon_arc_m<T: Float>(alt_m: T, radius_m: f64) -> T {
    horizon_range_m(alt_m, radius_m).atan2(T::from(radius_m)) * radius_m
}

/// How clear of the ellipsoid the straight line between `r1_ecef_m` and
/// `r2_ecef_m` passes: negative where the Earth blocks the view, zero or
/// more where the two points see each other.
///
/// Scaling the axes by `(1/a, 1/a, 1/b)` makes the ellipsoid a unit
/// sphere. Where the point of the line nearest the center lies between the
/// two, the clearance is its distance from the center minus 1:
/// dimensionless, about the miss distance in Earth radii. Elsewhere the
/// segment only rises from its lower end, nothing blocks it, and the
/// clearance is that end's height in the same units, or 0 for an end on
/// the surface. The two forms meet where the nearest point reaches an end,
/// so the clearance is continuous. Both points are taken to be on or above
/// the surface; no refraction and no terrain.
///
/// The C++ Vulcan's `is_visible` compared the sum of two spherical horizon
/// distances to a great-circle distance, which is wrong for points at
/// different heights; this is exact on the ellipsoid.
pub fn earth_clearance<T: Float>(
    r1_ecef_m: &Vector3<T>,
    r2_ecef_m: &Vector3<T>,
    earth: &EarthModel,
) -> T {
    let scale: Vector3<T> =
        Vector3::new(1.0 / earth.a_m, 1.0 / earth.a_m, 1.0 / earth.b_m).map(T::from);
    let p = r1_ecef_m.component_mul(&scale);
    let q = r2_ecef_m.component_mul(&scale);
    let d = q - p;
    let dd = d.dot(&d);
    // The point of the line nearest the center, at s; the segment is s in
    // [0, 1].
    let same = lt(dd, T::from(1e-30));
    let s = -p.dot(&d) / if_else(same, T::one(), dd);
    let between = and(not(same), and(gt(s, T::zero()), lt(s, T::one())));
    let s = if_else(between, s, if_else(ge(s, T::one()), T::one(), T::zero()));
    let s = if_else(same, T::zero(), s);
    let nearest = p + d * s;
    let r2 = nearest.dot(&nearest);
    let off_center = gt(r2, T::zero());
    let clearance = if_else(
        off_center,
        if_else(off_center, r2, T::one()).sqrt(),
        T::zero(),
    ) - 1.0;
    if_else(between, clearance, clearance.max(T::zero()))
}
