//! IMU noise and its Allan deviation: each grade's datasheet figures, then
//! one hour of a tactical-grade gyro at 100 Hz, whose simulated Allan
//! deviation is printed beside the three IEEE Std 952-1997 terms it is
//! built from. White noise dominates short averages, the bias floor
//! takes over near 100 s; past a few hundred seconds an hour holds only a
//! few independent clusters, so the estimate there scatters by tens of
//! percent.

use atlas::random::Key;
use vulcan::imu_noise::{
    CONSUMER, FLICKER_ALLAN_FLOOR, INDUSTRIAL, ImuDraws, ImuNoise, ImuNoiseState, NAVIGATION,
    TACTICAL,
};
use vulcan::noise::{random_walk_allan_deviation, white_allan_deviation};

/// Degrees per hour in rad/s.
const DEG_PER_HR: f64 = core::f64::consts::PI / 180.0 / 3_600.0;

fn main() {
    println!(
        "{:>11} {:>10} {:>10} {:>12}",
        "grade", "ARW °/√hr", "BI °/hr", "VRW m/s/√hr"
    );
    for (name, grade) in [
        ("consumer", CONSUMER),
        ("industrial", INDUSTRIAL),
        ("tactical", TACTICAL),
        ("navigation", NAVIGATION),
    ] {
        println!(
            "{name:>11} {:>10.4} {:>10.3} {:>12.4}",
            grade.gyro.white_density / DEG_PER_HR / 60.0,
            grade.gyro.bias_instability / DEG_PER_HR,
            grade.accel.white_density * 60.0,
        );
    }

    // One hour of the x gyro of a tactical IMU at 100 Hz.
    let dt = 0.01;
    let imu = ImuNoise::new(&TACTICAL, dt);
    let key = Key::from_ids(&[2026, Key::id("imu_allan")]);
    let mut state = ImuNoiseState::default();
    let rate: Vec<f64> = (0..360_000)
        .map(|k| {
            let (next, sample) = imu.step(&state, &ImuDraws::from_key(&key, k));
            state = next;
            sample.gyro_radps[0]
        })
        .collect();

    // Overlapping Allan deviation from the integrated angle.
    let mut theta = vec![0.0];
    for y in &rate {
        theta.push(theta[theta.len() - 1] + y * dt);
    }
    let adev = |m: u32| {
        let tau = f64::from(m) * dt;
        let m = m as usize;
        let (sum, count) = (0..theta.len() - 2 * m).fold((0.0, 0.0), |(sum, count), k| {
            let d = theta[k + 2 * m] - 2.0 * theta[k + m] + theta[k];
            (sum + d * d, count + 1.0)
        });
        (sum / (2.0 * tau * tau * count)).sqrt()
    };

    let p = TACTICAL.gyro;
    println!();
    println!(
        "{:>8} {:>12} {:>12} {:>12} {:>12}",
        "τ s", "ADEV °/hr", "white", "BI floor", "rate walk"
    );
    for m in [1, 10, 100, 1_000, 10_000, 100_000] {
        let tau = f64::from(m) * dt;
        println!(
            "{tau:>8.2} {:>12.4} {:>12.4} {:>12.4} {:>12.4}",
            adev(m) / DEG_PER_HR,
            white_allan_deviation(p.white_density, tau) / DEG_PER_HR,
            FLICKER_ALLAN_FLOOR * p.bias_instability / DEG_PER_HR,
            random_walk_allan_deviation(p.rate_random_walk, tau) / DEG_PER_HR,
        );
    }
}
