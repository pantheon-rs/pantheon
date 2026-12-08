//! Orbital mechanics optimized: Vulcan's transfer and orbit relations,
//! written once over `Float`, solved through Mercury's `Opti`.
//!
//! 1. The intermediate apoapsis of a bi-elliptic transfer.
//! 2. The phase angle for a Hohmann rendezvous, against its closed form.
//! 3. How to split a plane change between the two burns of a transfer to
//!    GEO.
//!
//! The port of the C++ Vulcan's `orbital_optimization` demo; its lunar
//! timing problem belongs with the lunar transfer demo, which needs the
//! Moon's ephemeris.

use core::f64::consts::{PI, TAU};

use atlas::Float;
use mercury::opti::{Opti, SolveOptions, Var};
use vulcan::earth::WGS84;
use vulcan::orbital::quantities::{circular_speed_mps, mean_motion_radps, vis_viva_speed_mps};
use vulcan::orbital::transfer::{
    bielliptic_delta_v_mps, combined_maneuver_delta_v_mps, hohmann_delta_v_mps,
    hohmann_transfer_time_s,
};

const GM: f64 = WGS84.gm_m3ps2;

fn sum<T: Float, const N: usize>(parts: [T; N]) -> T {
    parts.into_iter().fold(T::zero(), |a, b| a + b)
}

/// The two burns of a Hohmann transfer from `r_low` to `r_high`, the
/// first turning the plane by `fraction` of `delta_i` and the second by
/// the rest: the Δv of the whole transfer, in m/s.
fn plane_change_delta_v_mps<T: Float>(fraction: T, r_low: f64, r_high: f64, delta_i: f64) -> T {
    let a_transfer = f64::midpoint(r_low, r_high);
    let first = combined_maneuver_delta_v_mps(
        T::from(circular_speed_mps(r_low, GM)),
        T::from(vis_viva_speed_mps(r_low, a_transfer, GM)),
        fraction * delta_i,
    );
    let second = combined_maneuver_delta_v_mps(
        T::from(vis_viva_speed_mps(r_high, a_transfer, GM)),
        T::from(circular_speed_mps(r_high, GM)),
        (-fraction + 1.0) * delta_i,
    );
    first + second
}

fn main() -> mercury::Result<()> {
    let options = SolveOptions::default();

    // 1. Bi-elliptic transfer from 7,000 km to 105,000 km, a radius ratio
    // of 15: past 11.94 a bi-elliptic transfer can beat Hohmann's, and its
    // cost falls the farther out the middle apoapsis goes.
    let (r1, r2) = (7_000e3, 105_000e3);
    let hohmann = sum(hohmann_delta_v_mps(r1, r2, GM));
    let mut opti = Opti::new();
    let r_b = opti.variable(Var::new(150_000e3).bounds(1.01 * r2, 10.0 * r2))?;
    opti.minimize_scaled(
        sum(bielliptic_delta_v_mps(r1.into(), r2.into(), r_b, GM)),
        1e-3,
    )?;
    let solution = opti.solve(&options)?;
    let r_b_best = solution.value(r_b)?;
    let bielliptic = sum(bielliptic_delta_v_mps(r1, r2, r_b_best, GM));
    println!("1. bi-elliptic transfer, 7,000 km to 105,000 km");
    println!("   Hohmann            {:.4} km/s", hohmann / 1e3);
    println!(
        "   bi-elliptic        {:.4} km/s through {:.0} km, {:.2}% less",
        bielliptic / 1e3,
        r_b_best / 1e3,
        (hohmann - bielliptic) / hohmann * 100.0
    );
    // Δv falls monotonically in r_b, so the optimum is the upper bound; an
    // interior-point solver stops just inside it.
    assert!((r_b_best / (10.0 * r2) - 1.0).abs() < 1e-4);
    assert!(bielliptic < hohmann);

    // 2. Rendezvous from 400 km with a target at 450 km: the target must
    // lead by π − n_target t_transfer when the chaser burns.
    let (r_chaser, r_target) = (WGS84.a_m + 400e3, WGS84.a_m + 450e3);
    let t_transfer = hohmann_transfer_time_s(r_chaser, r_target, GM);
    let n_target = mean_motion_radps(r_target, GM);
    let lead = (PI - n_target * t_transfer).rem_euclid(TAU);
    let mut opti = Opti::new();
    let phase = opti.variable(Var::new(PI).bounds(0.0, TAU))?;
    // 1 − cos of the miss angle is zero only when the two meet. The C++
    // demo squared its sine, which is also zero with the target opposite,
    // and that is where its solve from π lands.
    opti.minimize(-(phase + n_target * t_transfer - PI).cos() + 1.0);
    let solution = opti.solve(&options)?;
    let phase_best = solution.value(phase)?;
    let wait = lead / (mean_motion_radps(r_chaser, GM) - n_target);
    println!();
    println!("2. Hohmann rendezvous, 400 km to 450 km");
    println!("   transfer           {:.2} min", t_transfer / 60.0);
    println!(
        "   lead angle         {:.4}° (closed form {:.4}°), reached after {:.1} min of phasing",
        phase_best.to_degrees(),
        lead.to_degrees(),
        wait / 60.0
    );
    assert!((phase_best - lead).abs() < 1e-6);

    // 3. 300 km at 28.5° to GEO: a fraction of the plane change at
    // perigee, the rest at apogee, where the speed is low.
    let (r_low, r_geo, delta_i) = (6_678e3, 42_164e3, 28.5_f64.to_radians());
    let mut opti = Opti::new();
    let fraction = opti.variable(Var::new(0.5).bounds(0.0, 1.0))?;
    opti.minimize(plane_change_delta_v_mps(fraction, r_low, r_geo, delta_i));
    let solution = opti.solve(&options)?;
    let best = solution.value(fraction)?;
    let delta_v = |f: f64| plane_change_delta_v_mps(f, r_low, r_geo, delta_i);
    println!();
    println!("3. 300 km at 28.5° to GEO");
    println!(
        "   best split         {:.2}% of the plane change at perigee, {:.2}% at apogee",
        best * 100.0,
        (1.0 - best) * 100.0
    );
    println!("   total Δv           {:.4} km/s", delta_v(best) / 1e3);
    println!("   all at apogee      {:.4} km/s", delta_v(0.0) / 1e3);
    // A stationary point: Δv rises a hundred-thousandth either side.
    assert!(delta_v(best - 1e-5) > delta_v(best) && delta_v(best + 1e-5) > delta_v(best));
    assert!(delta_v(best) < delta_v(0.0));
    Ok(())
}
