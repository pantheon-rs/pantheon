//! A transfer from a 400 km parking orbit to a 100 km lunar orbit in
//! January 2027, against the Moon's real motion: a porkchop of Lambert
//! arcs over the month, then `Opti` refining the best by shooting the
//! two-body arc onto the Moon.
//!
//! The transfer is a zero-sphere-of-influence patched conic: the arc feels
//! only the Earth and ends at the Moon's centre, where the arrival
//! velocity less the Moon's is the excess speed of the capture hyperbola.
//! The parking orbit lies in the plane of the Moon's motion at arrival.
//!
//! The C++ demo ignored the departure date (its Moon "travel angle" was the
//! mean motion times the flight time), added a quadratic penalty about a
//! lead angle of 64° that it wrote in, and never ran its optimizer. Here
//! the date, flight time and departure point move the Moon and the arc.

use atlas::linalg::{Vector3, norm, normalize};
use mercury::opti::{Opti, SolveOptions, Var};
use mercury::{Float, Sym};
use vulcan::constants::moon;
use vulcan::earth::WGS84;
use vulcan::ephemeris::moon_position_gcrs_m;
use vulcan::orbital::InertialState;
use vulcan::orbital::lambert::{Direction, lambert};
use vulcan::orbital::propagation::propagate;
use vulcan::orbital::quantities::circular_speed_mps;
use vulcan::orbital::transfer::hohmann_delta_v_mps;

/// Parking orbit radius, m.
const PARKING_M: f64 = 6_378_137.0 + 400_000.0;
/// Lunar orbit radius, m.
const LUNAR_ORBIT_M: f64 = moon::RADIUS_M + 100_000.0;
/// 2027-01-01 00:00 TT, in seconds from J2000.
const WINDOW_START_S: f64 = (2_461_406.5 - 2_451_545.0) * 86_400.0;
const DAY_S: f64 = 86_400.0;

/// The Moon's velocity, m/s: a central difference of the series over a
/// minute.
fn moon_velocity<T: Float>(t: T) -> Vector3<T> {
    (moon_position_gcrs_m(t + 60.0) - moon_position_gcrs_m(t - 60.0)) / T::from(120.0)
}

/// Where the parking orbit leaves from and its velocity there: at angle
/// `angle_rad` past the Moon's arrival direction, in the plane of the
/// Moon's motion at arrival.
fn parking_state<T: Float>(arrival_s: T, angle_rad: T) -> InertialState<T> {
    let r = moon_position_gcrs_m(arrival_s);
    let x = normalize(&r);
    let normal = normalize(&r.cross(&moon_velocity(arrival_s)));
    let y = normal.cross(&x);
    let radial = x * angle_rad.cos() + y * angle_rad.sin();
    let along = normal.cross(&radial);
    InertialState {
        r_m: radial * T::from(PARKING_M),
        v_mps: along * circular_speed_mps(T::from(PARKING_M), WGS84.gm_m3ps2),
    }
}

/// Burn to leave the lunar approach for the circular lunar orbit, from the
/// arrival excess velocity, m/s.
fn capture_dv<T: Float>(v_inf: &Vector3<T>) -> T {
    let v_inf2 = v_inf.dot(v_inf);
    let periapsis = (v_inf2 + T::from(2.0 * moon::GM_M3PS2 / LUNAR_ORBIT_M)).sqrt();
    periapsis - circular_speed_mps(T::from(LUNAR_ORBIT_M), moon::GM_M3PS2)
}

/// Departure and capture burns of the Lambert arc leaving `depart_s` at
/// `angle_rad` and reaching the Moon `tof_s` later.
fn porkchop_cell(depart_s: f64, tof_s: f64, angle_rad: f64) -> Option<(f64, f64)> {
    let arrival = depart_s + tof_s;
    let start = parking_state(arrival, angle_rad);
    let arc = lambert(
        &start.r_m,
        &moon_position_gcrs_m(arrival),
        tof_s,
        WGS84.gm_m3ps2,
        Direction::Prograde,
        0,
        None,
    )
    .ok()?;
    let tli = norm(&(arc.v1_mps - start.v_mps));
    Some((tli, capture_dv(&(arc.v2_mps - moon_velocity(arrival)))))
}

fn main() -> mercury::Result<()> {
    println!("total burn in km/s, departure angle 178° from the Moon at arrival");
    print!("day \\ tof d");
    let flight_days = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0];
    for tof in flight_days {
        print!(" {tof:>6.1}");
    }
    println!();
    let angle = 178_f64.to_radians();
    let mut best = (f64::INFINITY, 0.0, 0.0);
    for day in (0..30).step_by(3) {
        print!("{day:>11}");
        let depart = WINDOW_START_S + f64::from(day) * DAY_S;
        for tof in flight_days {
            match porkchop_cell(depart, tof * DAY_S, angle) {
                Some((tli, loi)) => {
                    print!(" {:>6.3}", (tli + loi) / 1000.0);
                    if tli + loi < best.0 {
                        best = (tli + loi, depart, tof * DAY_S);
                    }
                }
                None => print!(" {:>6}", "-"),
            }
        }
        println!();
    }
    let (_, depart0, tof0) = best;
    let (tli0, loi0) = porkchop_cell(depart0, tof0, angle).expect("the best cell solved");
    println!(
        "best cell: day {:.0}, {:.1} d, TLI {tli0:.1} + LOI {loi0:.1} m/s",
        (depart0 - WINDOW_START_S) / DAY_S,
        tof0 / DAY_S
    );

    // Refine: departure date, flight time, departure point and the TLI
    // burn's three components, with the coasted arc required to end at the
    // Moon.
    let mut opti = Opti::new();
    let day = opti.variable(Var::new((depart0 - WINDOW_START_S) / DAY_S).bounds(0.0, 30.0))?;
    let tof_d = opti.variable(Var::new(tof0 / DAY_S).bounds(2.0, 8.0))?;
    let angle_var = opti.variable(Var::new(angle).bounds(2.8, 3.6))?;
    let arrival = (day + tof_d) * DAY_S + WINDOW_START_S;
    let start = parking_state(arrival, angle_var);
    let guess_arc = {
        let arrival0 = depart0 + tof0;
        let s = parking_state(arrival0, angle);
        lambert(
            &s.r_m,
            &moon_position_gcrs_m(arrival0),
            tof0,
            WGS84.gm_m3ps2,
            Direction::Prograde,
            0,
            None,
        )
        .expect("the best cell solved")
        .v1_mps
            - s.v_mps
    };
    let burn: Vec<Sym> = (0..3)
        .map(|i| opti.variable(Var::new(guess_arc[i]).bounds(-4_000.0, 4_000.0)))
        .collect::<mercury::Result<_>>()?;
    let burn = Vector3::new(burn[0], burn[1], burn[2]);
    let coast = propagate(
        &InertialState {
            r_m: start.r_m,
            v_mps: start.v_mps + burn,
        },
        tof_d * DAY_S,
        WGS84.gm_m3ps2,
    );
    let miss = (coast.r_m - moon_position_gcrs_m(arrival)) / Sym::from(1.0e6);
    for i in 0..3 {
        opti.subject_to_eq(miss[i], 0.0)?;
    }
    let tli = (burn.dot(&burn) + 1e-6).sqrt();
    let loi = capture_dv(&(coast.v_mps - moon_velocity(arrival)));
    opti.minimize((tli + loi) / 1000.0);
    let sol = opti.solve(&SolveOptions::default())?;

    let (day, tof_d, angle) = (sol.value(day)?, sol.value(tof_d)?, sol.value(angle_var)?);
    let (tli, loi) = (sol.value(tli)?, sol.value(loi)?);
    println!(
        "\noptimum: depart day {day:.2}, {tof_d:.3} d, {:.2}° from the Moon",
        angle.to_degrees()
    );
    println!(
        "  TLI {tli:.1} m/s + LOI {loi:.1} m/s = {:.1} m/s",
        tli + loi
    );
    // The refined arc is a Lambert arc too: solve it independently.
    let (tli_check, loi_check) =
        porkchop_cell(WINDOW_START_S + day * DAY_S, tof_d * DAY_S, angle).expect("solves");
    println!("  Lambert check: TLI {tli_check:.3} m/s, LOI {loi_check:.3} m/s");
    assert!((tli_check - tli).abs() < 0.1 && (loi_check - loi).abs() < 0.1);
    assert!(tli + loi <= tli0 + loi0);
    // Nearly a Hohmann transfer to the Moon's distance at arrival.
    let moon_r = norm(&moon_position_gcrs_m(
        WINDOW_START_S + (day + tof_d) * DAY_S,
    ));
    let hohmann = hohmann_delta_v_mps(PARKING_M, moon_r, WGS84.gm_m3ps2)[0];
    println!("  Hohmann to {:.0} km: {hohmann:.1} m/s", moon_r / 1000.0);
    assert!((tli - hohmann).abs() < 0.005 * hohmann);
    Ok(())
}
