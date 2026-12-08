//! A 400 km circular orbit at 51.6° on the June 2024 solstice: each
//! orbit's entry into and exit from the Earth's shadow by the conical
//! model, the penumbra's length, and the Sun's and Moon's pulls on the
//! spacecraft beside the Earth's.

use atlas::linalg::Vector3;
use vulcan::calendar::Date;
use vulcan::constants::{moon, sun};
use vulcan::earth::WGS84;
use vulcan::eclipse::shadow_conical;
use vulcan::ephemeris::{moon_position_gcrs_m, sun_position_gcrs_m};
use vulcan::epoch::{Epoch, UtcTime};
use vulcan::gravity::{point_mass_acceleration_mps2, third_body_acceleration_mps2};

fn main() {
    let date = Date::new(2024, 6, 21).expect("a valid date");
    let start = Epoch::from_utc(UtcTime::new(date, 0, 0, 0, 0)).expect("covered by the table");
    let tt0 = start.tt_since_j2000().as_secs_f64();

    let radius = WGS84.a_m + 400e3;
    let mean_motion = (WGS84.gm_m3ps2 / radius.powi(3)).sqrt();
    let (inclination, raan) = (51.6_f64.to_radians(), 0.0_f64);
    // A circular orbit in GCRS: perifocal axes from the node.
    let p_hat = Vector3::new(raan.cos(), raan.sin(), 0.0);
    let q_hat = Vector3::new(
        -raan.sin() * inclination.cos(),
        raan.cos() * inclination.cos(),
        inclination.sin(),
    );
    let position = |t: f64| {
        let angle = mean_motion * t;
        (p_hat * angle.cos() + q_hat * angle.sin()) * radius
    };
    let illumination = |t: f64| {
        let sun = sun_position_gcrs_m(tt0 + t);
        shadow_conical(&position(t), &sun, WGS84.a_m, sun::RADIUS_M)
    };

    println!(
        "orbit period {:.1} min; times in s from 2024-06-21 00:00 UTC",
        std::f64::consts::TAU / mean_motion / 60.0
    );
    println!(
        "{:>10} {:>10} {:>10} {:>12} {:>12}",
        "dims at", "umbra in", "umbra out", "penumbra s", "eclipse min"
    );
    // Sample each second; mark where the illumination leaves 1 and
    // reaches 0, and where it returns.
    let (mut dims, mut dark, mut leaves) = (None, None, None);
    // The model is exactly 1 in full Sun and 0 in the umbra.
    let phase = |t: f64| {
        let nu = illumination(t);
        (nu >= 1.0, nu <= 0.0)
    };
    let mut previous = phase(0.0);
    for second in 1..(3 * 5_560) {
        let t = f64::from(second);
        let now = phase(t);
        if previous.0 && !now.0 {
            dims = Some(t);
        }
        if !previous.1 && now.1 {
            dark = Some(t);
        }
        if previous.1 && !now.1 {
            leaves = Some(t);
        }
        if !previous.0 && now.0 {
            if let (Some(d), Some(u), Some(l)) = (dims, dark, leaves) {
                println!(
                    "{d:>10.0} {u:>10.0} {l:>10.0} {:>12.0} {:>12.1}",
                    u - d,
                    (t - d) / 60.0
                );
            }
            (dims, dark, leaves) = (None, None, None);
        }
        previous = now;
    }

    println!();
    println!(
        "{:>8} {:>14} {:>14} {:>14}",
        "t s", "Earth m/s²", "Sun m/s²", "Moon m/s²"
    );
    for minute in (0..=90).step_by(15) {
        let t = f64::from(minute) * 60.0;
        let r_sat = position(t);
        let earth = point_mass_acceleration_mps2(&r_sat, WGS84.gm_m3ps2);
        let sun =
            third_body_acceleration_mps2(&r_sat, &sun_position_gcrs_m(tt0 + t), sun::GM_M3PS2);
        let moon =
            third_body_acceleration_mps2(&r_sat, &moon_position_gcrs_m(tt0 + t), moon::GM_M3PS2);
        println!(
            "{t:>8.0} {:>14.6} {:>14.3e} {:>14.3e}",
            earth.norm(),
            sun.norm(),
            moon.norm()
        );
    }
}
