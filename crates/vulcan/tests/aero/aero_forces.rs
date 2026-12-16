//! Forces and moments from coefficients: the wind-to-body force against
//! Stevens, Lewis & Johnson's component equations and against the
//! definition of drag and lift (along and across the air velocity),
//! moment scaling and transfer, nondimensional rates, and traced
//! derivatives.

#![allow(clippy::float_cmp)] // Exact zeros and exactly representable products compare exactly.
#![allow(clippy::many_single_char_names)] // Short math names mirror the formulas.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::aero_forces::{
    AeroWrench, BodyForceCoefficients, MIN_AIRSPEED_MPS, MomentCoefficients, ReferenceGeometry,
    WindForceCoefficients, force_body_from_wind_n, force_body_n, force_wind_n, moment_about_cg_nm,
    moment_ref_nm, nondimensional_rates, wrench, wrench_body,
};
use vulcan::air_data::{AirData, air_data, airspeed_mps};
use vulcan::atmosphere::ussa1976;
use vulcan::vehicle_frames::dcm_wind_from_body;

/// A deterministic stream of numbers in `[-1, 1)`.
fn stream(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = u32::try_from(state >> 43).unwrap();
        f64::from(bits) / f64::from(1_u32 << 20) - 1.0
    }
}

const fn geometry() -> ReferenceGeometry<f64> {
    ReferenceGeometry {
        area_m2: 0.55,
        chord_m: 0.19,
        span_m: 2.9,
        moment_ref_body_m: Vector3::new(0.05, 0.0, -0.01),
    }
}

fn close(a: &Vector3<f64>, b: &Vector3<f64>, tol: f64) -> bool {
    (a - b).amax() <= tol * b.amax().max(1.0)
}

#[test]
fn wind_to_body_matches_the_component_equations() {
    // Stevens, Lewis & Johnson, Aircraft Control and Simulation, 3rd ed.,
    // §2.3: X, Y, Z from drag, side force and lift.
    let mut next = stream(1);
    for _ in 0..200 {
        let (alpha, beta) = (next() * 3.0, next() * 1.5);
        let (cd, cy, cl) = (next() * 0.5 + 0.5, next() * 0.3, next() * 1.5);
        let (q, s) = (5_000.0 * (next() + 1.0), 2.0);
        let c = WindForceCoefficients {
            drag: cd,
            side: cy,
            lift: cl,
        };
        let got = force_body_from_wind_n(q, s, alpha, beta, &c);
        let (sa, ca, sb, cb) = (alpha.sin(), alpha.cos(), beta.sin(), beta.cos());
        let want = Vector3::new(
            -cd * ca * cb - cy * ca * sb + cl * sa,
            -cd * sb + cy * cb,
            -cd * sa * cb - cy * sa * sb - cl * ca,
        ) * (q * s);
        assert!(
            close(&got, &want, 1e-14),
            "α {alpha}, β {beta}: {got} vs {want}"
        );
    }
}

#[test]
fn drag_opposes_the_air_velocity_and_lift_is_perpendicular_to_it() {
    // Independent of the rotation: build the air velocity, read α and β
    // off it with air_data, and check the force against its direction.
    let mut next = stream(2);
    let atmosphere = ussa1976::state(2_000.0);
    for _ in 0..100 {
        let v_air = Vector3::new(80.0 + 40.0 * next(), 30.0 * next(), 30.0 * next());
        let air = air_data(&atmosphere, &v_air, 1.0);
        let along = v_air / airspeed_mps(&v_air);
        let qs = air.dynamic_pressure_pa * 0.5;
        let drag = force_body_from_wind_n(
            air.dynamic_pressure_pa,
            0.5,
            air.alpha_rad,
            air.beta_rad,
            &WindForceCoefficients {
                drag: 0.3,
                side: 0.0,
                lift: 0.0,
            },
        );
        assert!(close(&drag, &(along * (-0.3 * qs)), 1e-13));
        let lift = force_body_from_wind_n(
            air.dynamic_pressure_pa,
            0.5,
            air.alpha_rad,
            air.beta_rad,
            &WindForceCoefficients {
                drag: 0.0,
                side: 0.0,
                lift: 1.2,
            },
        );
        assert!(lift.dot(&along).abs() <= 1e-12 * lift.norm());
        assert!((lift.norm() - 1.2 * qs).abs() <= 1e-12 * qs);
        // Lift lies in the plane of body x and z, on the up (-z) side
        // for a forward-moving body.
        assert_eq!(lift.y, 0.0);
        assert!(lift.z < 0.0);
    }
}

#[test]
fn level_flight_has_drag_back_lift_up_and_side_force_right() {
    let c = WindForceCoefficients {
        drag: 0.1,
        side: 0.2,
        lift: 0.8,
    };
    let f = force_body_from_wind_n(1_000.0, 2.0, 0.0, 0.0, &c);
    assert_eq!(f, Vector3::new(-200.0, 400.0, -1_600.0));
    assert_eq!(force_wind_n(1_000.0, 2.0, &c), f);
    // The wind-axes force goes back to wind axes unchanged.
    let back = dcm_wind_from_body(0.3, -0.2) * force_body_from_wind_n(1_000.0, 2.0, 0.3, -0.2, &c);
    assert!(close(&back, &f, 1e-15));
}

#[test]
fn body_coefficients_scale_by_dynamic_pressure_and_area() {
    let c = BodyForceCoefficients {
        x: -0.05,
        y: 0.25,
        z: -1.5,
    };
    assert_eq!(
        force_body_n(2_000.0, 0.5, &c),
        Vector3::new(-50.0, 250.0, -1_500.0)
    );
}

#[test]
fn moments_scale_by_span_and_chord() {
    let g = ReferenceGeometry {
        area_m2: 2.0,
        chord_m: 0.5,
        span_m: 4.0,
        moment_ref_body_m: Vector3::zeros(),
    };
    let c = MomentCoefficients {
        roll: 0.25,
        pitch: -0.5,
        yaw: 0.125,
    };
    assert_eq!(
        moment_ref_nm(1_000.0, &g, &c),
        Vector3::new(2_000.0, -500.0, 1_000.0)
    );
}

#[test]
fn moment_transfer_adds_the_lever_arm() {
    let g = geometry();
    let cg = Vector3::new(0.0, 0.0, 0.0);
    // 100 N up (-z) at 5 cm ahead of the CG pitches the nose up by 5 N m.
    let up = Vector3::new(0.0, 0.0, -100.0);
    let m = moment_about_cg_nm(&up, &Vector3::zeros(), &g, &cg);
    assert!(close(&m, &Vector3::new(0.0, 5.0, 0.0), 1e-15));
    // A moment about the reference point carries over unchanged, and a
    // force through the CG adds nothing.
    let m0 = Vector3::new(1.0, -2.0, 3.0);
    let at_cg = ReferenceGeometry {
        moment_ref_body_m: cg,
        ..g
    };
    assert_eq!(moment_about_cg_nm(&up, &m0, &at_cg, &cg), m0);
    // In general, M + (r_ref - r_cg) × F.
    let mut next = stream(3);
    for _ in 0..50 {
        let f = Vector3::new(next(), next(), next()) * 500.0;
        let cg = Vector3::new(next(), next(), next()) * 0.2;
        let r = g.moment_ref_body_m - cg;
        let want = m0
            + Vector3::new(
                r.y * f.z - r.z * f.y,
                r.z * f.x - r.x * f.z,
                r.x * f.y - r.y * f.x,
            );
        assert!(close(&moment_about_cg_nm(&f, &m0, &g, &cg), &want, 1e-14));
    }
}

#[test]
fn nondimensional_rates_use_half_span_and_half_chord_over_airspeed() {
    let g = geometry();
    let hat = nondimensional_rates(&Vector3::new(1.0, 0.5, -0.2), 25.0, &g);
    let want = Vector3::new(2.9 / 50.0, 0.5 * 0.19 / 50.0, -0.2 * 2.9 / 50.0);
    assert!(close(&hat, &want, 1e-15));
    // Below 1 m/s the divisor holds at 1 m/s: at rest p̂ = p b / 2, not
    // a number that grows without bound.
    assert_eq!(MIN_AIRSPEED_MPS, 1.0);
    let omega = Vector3::new(1.0, 1.0, 1.0);
    let still = nondimensional_rates(&omega, 0.0, &g);
    assert!(close(&still, &Vector3::new(1.45, 0.095, 1.45), 1e-15));
    assert_eq!(nondimensional_rates(&omega, 0.5, &g), still);
    assert!(close(
        &nondimensional_rates(&omega, 2.0, &g),
        &(still / 2.0),
        1e-15
    ));
}

#[test]
fn wrench_combines_the_pieces() {
    let g = geometry();
    let air = air_data(
        &ussa1976::state(1_000.0),
        &Vector3::new(25.0, 1.0, 2.0),
        0.19,
    );
    let cg = Vector3::new(-0.02, 0.0, 0.01);
    let forces = WindForceCoefficients {
        drag: 0.04,
        side: -0.02,
        lift: 0.6,
    };
    let moments = MomentCoefficients {
        roll: 0.01,
        pitch: -0.03,
        yaw: 0.005,
    };
    let w: AeroWrench<f64> = wrench(&air, &g, &cg, &forces, &moments);
    let q = air.dynamic_pressure_pa;
    let f = force_body_from_wind_n(q, g.area_m2, air.alpha_rad, air.beta_rad, &forces);
    assert_eq!(w.force_body_n, f);
    assert_eq!(
        w.moment_body_nm,
        moment_about_cg_nm(&f, &moment_ref_nm(q, &g, &moments), &g, &cg)
    );
    // The same force given as body coefficients gives the same wrench.
    let c = f / (q * g.area_m2);
    let body = BodyForceCoefficients {
        x: c.x,
        y: c.y,
        z: c.z,
    };
    let wb = wrench_body(&air, &g, &cg, &body, &moments);
    assert!(close(&wb.force_body_n, &w.force_body_n, 1e-14));
    assert!(close(&wb.moment_body_nm, &w.moment_body_nm, 1e-14));
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let g = ReferenceGeometry {
            area_m2: x[0],
            chord_m: x[1],
            span_m: x[2],
            moment_ref_body_m: Vector3::new(x[3], T::zero(), x[4]),
        };
        let air = AirData {
            airspeed_mps: x[5],
            dynamic_pressure_pa: x[6],
            mach: T::zero(),
            reynolds: T::zero(),
            alpha_rad: x[7],
            beta_rad: x[8],
        };
        let forces = WindForceCoefficients {
            drag: x[9],
            side: x[10],
            lift: x[11],
        };
        let moments = MomentCoefficients {
            roll: x[12],
            pitch: x[13],
            yaw: x[14],
        };
        let cg = Vector3::new(x[15], T::zero(), T::zero());
        let w = wrench(&air, &g, &cg, &forces, &moments);
        let body = BodyForceCoefficients {
            x: x[9],
            y: x[10],
            z: x[11],
        };
        let wb = wrench_body(&air, &g, &cg, &body, &moments);
        let hat = nondimensional_rates(&Vector3::new(x[16], x[17], x[18]), x[5], &g);
        let mut out = Vec::new();
        out.extend(w.force_body_n.iter().map(|&v| v / 1e3));
        out.extend(w.moment_body_nm.iter().map(|&v| v / 1e3));
        out.extend(wb.force_body_n.iter().map(|&v| v / 1e3));
        out.extend(wb.moment_body_nm.iter().map(|&v| v / 1e3));
        out.extend(hat.iter().copied());
        out
    });
    let points: [&[f64]; 2] = [
        &[
            0.55, 0.19, 2.9, 0.05, -0.01, 25.0, 380.0, 0.08, 0.02, 0.04, -0.02, 0.6, 0.01, -0.03,
            0.005, -0.02, 0.3, -0.1, 0.05,
        ],
        &[
            12.0, 1.2, 0.3, -0.4, 0.0, 600.0, 40_000.0, -0.3, 0.4, 0.5, 0.1, -0.8, 0.0, 0.2, -0.1,
            0.1, 2.0, 1.0, -3.0,
        ],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
