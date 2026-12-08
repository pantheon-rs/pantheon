//! The shadow models: eclipse durations of circular orbits against their
//! closed forms, and the penumbra against the solar disk integrated point
//! by point on the sphere.
#![allow(
    clippy::float_cmp,
    reason = "the shadows are exactly 0 or 1 outside the penumbra"
)]

use core::f64::consts::PI;

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::constants::{moon, sun};
use vulcan::earth::WGS84;
use vulcan::eclipse::{is_in_shadow, is_sunlit, shadow_conical, shadow_cylindrical};

const GM_EARTH: f64 = 3.986_004_418e14;

const fn sun_at_x() -> Vector3<f64> {
    Vector3::new(sun::AU_M, 0.0, 0.0)
}

/// The visible fraction of the Sun's disk from `r_sat`, past a body of
/// radius `body_radius` at the origin: the disk sampled on an `n × n`
/// grid in its tangent plane, each sample a direction tested against the
/// body's cap on the sphere. Shares nothing with the closed form.
#[allow(clippy::many_single_char_names, reason = "the closed form's names")]
fn integrated_visibility(
    r_sat: &Vector3<f64>,
    r_sun: &Vector3<f64>,
    body_radius: f64,
    n: usize,
) -> f64 {
    let to_sun = r_sun - r_sat;
    let u = to_sun.normalize();
    let a = (sun::RADIUS_M / to_sun.norm()).asin();
    let to_body = (-r_sat).normalize();
    let b = (body_radius / r_sat.norm()).asin();
    let e1 = u.cross(&Vector3::new(0.3, 0.5, 0.8)).normalize();
    let e2 = u.cross(&e1);
    let (mut total, mut visible) = (0_u32, 0_u32);
    for i in 0..n {
        for j in 0..n {
            #[allow(clippy::cast_precision_loss, reason = "grid indices")]
            let (p, q) = (
                ((i as f64 + 0.5) / n as f64).mul_add(2.0, -1.0),
                ((j as f64 + 0.5) / n as f64).mul_add(2.0, -1.0),
            );
            if p * p + q * q > 1.0 {
                continue;
            }
            // A point of the disk, at angle `a √(p² + q²)` from its center.
            let (rho, phi) = (p.hypot(q) * a, q.atan2(p));
            let direction = u * rho.cos() + (e1 * phi.cos() + e2 * phi.sin()) * rho.sin();
            total += 1;
            if direction.dot(&to_body).acos() > b {
                visible += 1;
            }
        }
    }
    f64::from(visible) / f64::from(total)
}

#[test]
fn the_cylinder_shades_only_behind_the_body() {
    let s = sun_at_x();
    let r = WGS84.a_m;
    for (sat, lit) in [
        (Vector3::new(-7e6, 0.0, 0.0), 0.0),
        (Vector3::new(-7e6, 0.99 * r, 0.0), 0.0),
        (Vector3::new(-7e6, 0.0, 1.01 * r), 1.0),
        (Vector3::new(7e6, 0.0, 0.0), 1.0),
        (Vector3::new(-4e8, 1e6, 0.0), 0.0),
    ] {
        assert_eq!(shadow_cylindrical(&sat, &s, r), lit, "{sat:?}");
        assert_eq!(is_sunlit(&sat, &s, r), lit);
        assert_eq!(is_in_shadow(&sat, &s, r), 1.0 - lit);
    }
}

/// The time a circular orbit of radius `r` with the Sun `beta` out of its
/// plane spends in the cylindrical shadow, by sampling every `dt` s.
fn sampled_shadow_time(r: f64, beta: f64, dt: f64) -> f64 {
    let n = (GM_EARTH / r.powi(3)).sqrt();
    let s = Vector3::new(beta.cos(), 0.0, beta.sin()) * sun::AU_M;
    let mut shaded = 0.0;
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a positive count of a few thousand"
    )]
    let steps = (2.0 * PI / n / dt).ceil() as u32;
    for k in 0..steps {
        let t = f64::from(k) * dt;
        let sat = Vector3::new((n * t).cos(), (n * t).sin(), 0.0) * r;
        shaded += is_in_shadow(&sat, &s, WGS84.a_m) * dt;
    }
    shaded
}

#[test]
fn leo_eclipses_last_as_the_closed_form_says() {
    let r = 6_778e3_f64;
    let n = (GM_EARTH / r.powi(3)).sqrt();
    let ratio = WGS84.a_m / r;
    for beta in [0.0_f64, 30.0_f64.to_radians(), 60.0_f64.to_radians()] {
        // Shadowed while cos(β) |sin ν| < R / r, behind the Earth.
        let expected = 2.0 * (((1.0 - ratio * ratio).sqrt()) / beta.cos()).acos() / n;
        let sampled = sampled_shadow_time(r, beta, 0.25);
        assert!(
            (sampled - expected).abs() < 0.5,
            "β {beta}: {sampled} s vs {expected} s"
        );
    }
    // Past β = acos(√(1 − (R/r)²)) the orbit never enters the shadow.
    assert_eq!(sampled_shadow_time(r, 75.0_f64.to_radians(), 1.0), 0.0);
}

#[test]
fn the_penumbra_matches_the_integrated_disk() {
    let s = sun_at_x();
    let r = 6_778e3;
    // Across the shadow's edge in LEO: the angle from the anti-Sun axis
    // where the Earth's limb crosses the Sun, ± the Sun's radius.
    let edge = (WGS84.a_m / r).asin();
    let mut worst = 0.0_f64;
    let mut previous = 0.0;
    for k in 0..=40 {
        let angle = edge + (f64::from(k) / 40.0 - 0.5) * 0.012;
        let sat = Vector3::new(-angle.cos(), angle.sin(), 0.0) * r;
        let got = shadow_conical(&sat, &s, WGS84.a_m, sun::RADIUS_M);
        let expected = integrated_visibility(&sat, &s, WGS84.a_m, 300);
        worst = worst.max((got - expected).abs());
        assert!(got >= previous, "not monotonic at {angle}");
        previous = got;
    }
    // The closed form treats the Earth's 66° cap as a flat disk; that and
    // the grid's resolution are worth 2.5e-4.
    assert!(worst < 1e-3, "worst {worst}");
    assert_eq!(previous, 1.0);
}

#[test]
fn the_moon_far_off_eclipses_annularly() {
    // 5e8 m behind the Moon, the Moon (0.2°) sits inside the Sun (0.27°).
    let s = sun_at_x();
    let sat = Vector3::new(-5e8, 0.0, 0.0);
    let got = shadow_conical(&sat, &s, moon::RADIUS_M, sun::RADIUS_M);
    let to_sun = s - sat;
    let a = (sun::RADIUS_M / to_sun.norm()).asin();
    let b = (moon::RADIUS_M / 5e8).asin();
    assert!((got - (1.0 - b * b / (a * a))).abs() < 1e-15);
    let expected = integrated_visibility(&sat, &s, moon::RADIUS_M, 400);
    assert!((got - expected).abs() < 5e-4, "{got} vs {expected}");
    // Nearer, the Moon covers the Sun: total.
    let near = Vector3::new(-3e8, 0.0, 0.0);
    assert_eq!(
        shadow_conical(&near, &s, moon::RADIUS_M, sun::RADIUS_M),
        0.0
    );
}

#[test]
fn the_conical_shadow_traces() {
    // Angles from the anti-Sun axis in the penumbra and in full Sun.
    let m = model!(|x| {
        let r = 6_778e3;
        let sat = Vector3::new(-x[0].cos() * r, x[0].sin() * r, x[1] * r);
        let s = Vector3::new(sun::AU_M, 0.0, 0.0).map(Into::into);
        vec![
            shadow_conical(&sat, &s, WGS84.a_m, sun::RADIUS_M),
            shadow_cylindrical(&sat, &s, WGS84.a_m),
        ]
    });
    let edge = (WGS84.a_m / 6_778e3).asin();
    let points: [&[f64]; 3] = [&[edge - 0.002, 0.0], &[edge + 0.001, 0.0], &[2.0, 0.1]];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn a_zero_sun_vector_reads_as_sunlit_in_the_cylindrical_model() {
    // As documented: no Sun direction, so no shadow.
    let zero = Vector3::new(0.0, 0.0, 0.0);
    for sat in [
        Vector3::new(7.0e6, 0.0, 0.0),
        Vector3::new(-7.0e6, 1.0e5, 0.0),
    ] {
        assert_eq!(shadow_cylindrical(&sat, &zero, WGS84.a_m), 1.0);
    }
}
