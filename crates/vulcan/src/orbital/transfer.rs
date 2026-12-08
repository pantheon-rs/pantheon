//! Impulsive transfers between circular orbits and plane changes, as
//! speed changes in m/s (Vallado, *Fundamentals of Astrodynamics and
//! Applications*, 4th ed., ch. 6).
//!
//! Every `Δv` is a magnitude, so it has a corner, and no derivative,
//! where it is zero: a Hohmann transfer between equal radii, a plane
//! change of nothing. An optimizer whose search may reach such a point
//! should minimize `Δv²` instead.
//!
//! ```
//! use vulcan::orbital::transfer::{hohmann_delta_v_mps, hohmann_transfer_time_s};
//!
//! // LEO to GEO: about 3.9 km/s over 5.28 hours.
//! let gm = 3.986_004_418e14;
//! let [dv1, dv2] = hohmann_delta_v_mps(6.678e6, 42.164e6, gm);
//! assert!((dv1 + dv2 - 3_893.0).abs() < 5.0);
//! assert!((hohmann_transfer_time_s(6.678e6, 42.164e6, gm) / 3600.0 - 5.275).abs() < 0.001);
//! ```

use atlas::Float;

use super::quantities::{circular_speed_mps, period_s, vis_viva_speed_mps};

/// The two burns of a Hohmann transfer from a circular orbit of radius
/// `r1_m` to one of `r2_m`, as magnitudes in m/s: departure, then
/// arrival. Inward transfers work too.
pub fn hohmann_delta_v_mps<T: Float>(r1_m: T, r2_m: T, gm_m3ps2: f64) -> [T; 2] {
    let a = (r1_m + r2_m) * 0.5;
    [
        (vis_viva_speed_mps(r1_m, a, gm_m3ps2) - circular_speed_mps(r1_m, gm_m3ps2)).abs(),
        (circular_speed_mps(r2_m, gm_m3ps2) - vis_viva_speed_mps(r2_m, a, gm_m3ps2)).abs(),
    ]
}

/// Time of flight of a Hohmann transfer, half the transfer orbit's
/// period, in s.
pub fn hohmann_transfer_time_s<T: Float>(r1_m: T, r2_m: T, gm_m3ps2: f64) -> T {
    period_s((r1_m + r2_m) * 0.5, gm_m3ps2) * 0.5
}

/// The three burns of a bi-elliptic transfer from radius `r1_m` out to
/// `r_intermediate_m` and back to `r2_m`, as magnitudes in m/s.
///
/// It costs less than a Hohmann transfer for `r2 / r1` above about 11.94
/// with a distant enough intermediate radius.
pub fn bielliptic_delta_v_mps<T: Float>(
    r1_m: T,
    r2_m: T,
    r_intermediate_m: T,
    gm_m3ps2: f64,
) -> [T; 3] {
    let a1 = (r1_m + r_intermediate_m) * 0.5;
    let a2 = (r_intermediate_m + r2_m) * 0.5;
    [
        (vis_viva_speed_mps(r1_m, a1, gm_m3ps2) - circular_speed_mps(r1_m, gm_m3ps2)).abs(),
        (vis_viva_speed_mps(r_intermediate_m, a2, gm_m3ps2)
            - vis_viva_speed_mps(r_intermediate_m, a1, gm_m3ps2))
        .abs(),
        (circular_speed_mps(r2_m, gm_m3ps2) - vis_viva_speed_mps(r2_m, a2, gm_m3ps2)).abs(),
    ]
}

/// A pure plane change of `delta_i_rad` at speed `speed_mps`,
/// `Δv = 2 v |sin(Δi / 2)|`, in m/s.
///
/// A magnitude: its derivative is undefined at `Δi = 0`, where `Δv` has
/// a corner. An optimizer that may reach it should minimize `Δv²` or
/// keep `Δi` signed.
pub fn plane_change_delta_v_mps<T: Float>(speed_mps: T, delta_i_rad: T) -> T {
    speed_mps * (delta_i_rad * 0.5).sin().abs() * 2.0
}

/// One burn from speed `v1_mps` to `v2_mps` turning the plane by
/// `delta_i_rad`, in m/s.
///
/// The law of cosines `v₁² + v₂² - 2 v₁ v₂ cos Δi`, written as
/// `(v₁ - v₂)² + 4 v₁ v₂ sin²(Δi / 2)` so a small change keeps its digits.
///
/// Like every `Δv` here it is a magnitude, with no derivative where it is
/// zero (`v₁ = v₂`, `Δi = 0`); square it for an objective that may reach
/// that point.
pub fn combined_maneuver_delta_v_mps<T: Float>(v1_mps: T, v2_mps: T, delta_i_rad: T) -> T {
    let s = (delta_i_rad * 0.5).sin();
    ((v1_mps - v2_mps).square() + v1_mps * v2_mps * s * s * 4.0).sqrt()
}
