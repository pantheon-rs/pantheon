//! A chaser in a 400 km orbit plans a rendezvous with a target 2000 km
//! higher and 40° ahead: a scan of times of flight by Lambert's problem
//! for the cheapest two-burn transfer, then the chosen transfer flown by
//! the universal-variable propagator to check it arrives.

use atlas::linalg::Vector3;
use vulcan::earth::WGS84;
use vulcan::orbital::InertialState;
use vulcan::orbital::lambert::{Direction, lambert};
use vulcan::orbital::propagation::propagate;
use vulcan::orbital::quantities::circular_speed_mps;

/// A circular equatorial orbit of radius `r_m`, at angle `angle_rad`.
fn circular(r_m: f64, angle_rad: f64, gm: f64) -> InertialState<f64> {
    let (s, c) = angle_rad.sin_cos();
    InertialState {
        r_m: Vector3::new(c, s, 0.0) * r_m,
        v_mps: Vector3::new(-s, c, 0.0) * circular_speed_mps(r_m, gm),
    }
}

fn main() {
    let gm = WGS84.gm_m3ps2;
    let chaser = circular(WGS84.a_m + 400e3, 0.0, gm);
    let target = circular(WGS84.a_m + 2_400e3, 40_f64.to_radians(), gm);

    println!(
        "{:>8} {:>10} {:>10} {:>10}",
        "tof min", "burn 1", "burn 2", "total m/s"
    );
    let mut best: Option<(f64, f64)> = None;
    for minutes in (20..=90).step_by(5) {
        let tof = f64::from(minutes) * 60.0;
        // Where the target will be at arrival.
        let meet = propagate(&target, tof, gm);
        let Ok(arc) = lambert(
            &chaser.r_m,
            &meet.r_m,
            tof,
            gm,
            Direction::Prograde,
            0,
            None,
        ) else {
            continue;
        };
        let burn1 = (arc.v1_mps - chaser.v_mps).norm();
        let burn2 = (meet.v_mps - arc.v2_mps).norm();
        println!(
            "{minutes:>8} {burn1:>10.1} {burn2:>10.1} {:>10.1}",
            burn1 + burn2
        );
        if best.is_none_or(|(_, dv)| burn1 + burn2 < dv) {
            best = Some((tof, burn1 + burn2));
        }
    }

    let Some((tof, dv)) = best else { return };
    let meet = propagate(&target, tof, gm);
    let arc = lambert(
        &chaser.r_m,
        &meet.r_m,
        tof,
        gm,
        Direction::Prograde,
        0,
        None,
    )
    .expect("solved in the scan");
    let flown = propagate(
        &InertialState {
            r_m: chaser.r_m,
            v_mps: arc.v1_mps,
        },
        tof,
        gm,
    );
    println!(
        "\nbest: {:.0} min for {dv:.1} m/s; flown, the chaser misses the target by {:.2e} m",
        tof / 60.0,
        (flown.r_m - meet.r_m).norm()
    );
}
