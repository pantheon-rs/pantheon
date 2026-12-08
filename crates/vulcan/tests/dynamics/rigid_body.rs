//! 6-DOF equations of motion: Euler's equations against their closed
//! forms, conservation through torque-free tumbling (with the
//! intermediate-axis flip), ECEF against ECI propagation, the
//! variable-mass terms, and traced through Mercury.

use atlas::linalg::{Matrix3, SVector, Vector3};
use atlas::quaternion::Quaternion;
use atlas::rotation::{Axis, rotation_matrix_3d};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::earth::WGS84;
use vulcan::gravity::point_mass_acceleration_mps2;
use vulcan::mass::MassProperties;
use vulcan::rigid_body::{
    MassRates, RigidBodyDerivative, RigidBodyState, acceleration_ecef_mps2,
    angular_acceleration_radps2, derivative, derivative_with_mass_rates, moment_about_cg_nm,
    velocity_body_rate_mps2,
};

/// One classical Runge-Kutta step of `ẋ = f(x)`.
fn rk4<const N: usize>(
    x: &SVector<f64, N>,
    dt: f64,
    f: impl Fn(&SVector<f64, N>) -> SVector<f64, N>,
) -> SVector<f64, N> {
    let k1 = f(x);
    let k2 = f(&(x + k1 * (dt / 2.0)));
    let k3 = f(&(x + k2 * (dt / 2.0)));
    let k4 = f(&(x + k3 * dt));
    x + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0)
}

fn spinning(omega: Vector3<f64>) -> RigidBodyState<f64> {
    RigidBodyState {
        r_m: Vector3::zeros(),
        v_body_mps: Vector3::zeros(),
        q_ref_from_body: Quaternion::identity(),
        omega_body_radps: omega,
    }
}

/// Integrates a torque-free body, renormalizing the quaternion each step.
fn tumble(
    body: &MassProperties<f64>,
    omega: Vector3<f64>,
    dt: f64,
    steps: usize,
    mut each: impl FnMut(&RigidBodyState<f64>),
) -> RigidBodyState<f64> {
    let zero = Vector3::zeros();
    let mut x = spinning(omega).to_vector();
    for _ in 0..steps {
        x = rk4(&x, dt, |x| {
            derivative(&RigidBodyState::from_vector(x), &zero, &zero, body).to_vector()
        });
        let mut s = RigidBodyState::from_vector(&x);
        s.q_ref_from_body = s.q_ref_from_body.normalized();
        each(&s);
        x = s.to_vector();
    }
    RigidBodyState::from_vector(&x)
}

#[test]
#[allow(clippy::many_single_char_names)] // The textbook's symbols.
fn euler_equations_match_their_closed_forms() {
    // Principal axes: I₁ ω̇₁ = M₁ - (I₃ - I₂) ω₂ ω₃, and cyclically.
    let (i1, i2, i3) = (2.0, 3.0, 5.0);
    let inertia = Matrix3::from_diagonal(&Vector3::new(i1, i2, i3));
    let w = Vector3::new(0.3, -0.7, 1.1);
    let m = Vector3::new(0.5, 0.2, -0.4);
    let got = angular_acceleration_radps2(&w, &m, &inertia);
    let want = Vector3::new(
        (m.x - (i3 - i2) * w.y * w.z) / i1,
        (m.y - (i1 - i3) * w.z * w.x) / i2,
        (m.z - (i2 - i1) * w.x * w.y) / i3,
    );
    assert!((got - want).amax() < 1e-15);

    // A full tensor against a general solve.
    let body =
        MassProperties::from_products(10.0, Vector3::zeros(), [4.0, 6.0, 7.5], [0.4, -0.3, 0.6]);
    let got = angular_acceleration_radps2(&w, &m, &body.inertia_kgm2);
    let want = body.inertia_kgm2.try_inverse().unwrap() * (m - w.cross(&(body.inertia_kgm2 * w)));
    assert!((got - want).amax() < 1e-14);

    // F / m - ω × v.
    let v = Vector3::new(100.0, 5.0, -2.0);
    let f = Vector3::new(30.0, 0.0, 12.0);
    let a = velocity_body_rate_mps2(&v, &w, &f, 6.0);
    assert!((a - (f / 6.0 - w.cross(&v))).amax() < 1e-14);
}

#[test]
fn packs_to_and_from_13_vectors() {
    let s = RigidBodyState {
        r_m: Vector3::new(1.0, 2.0, 3.0),
        v_body_mps: Vector3::new(4.0, 5.0, 6.0),
        q_ref_from_body: Quaternion::new(0.5, 0.5, -0.5, 0.5),
        omega_body_radps: Vector3::new(7.0, 8.0, 9.0),
    };
    let x = s.to_vector();
    assert_eq!(
        x.as_slice(),
        &[
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, 0.5, -0.5, 0.5, 7.0, 8.0, 9.0
        ]
    );
    assert_eq!(RigidBodyState::from_vector(&x), s);
    let d = RigidBodyDerivative::from_vector(&x);
    assert_eq!(d.to_vector(), x);
}

#[test]
fn moves_along_its_velocity_in_the_reference_frame() {
    // Body x along reference y: a body-x velocity moves the CG along y.
    let mut s = spinning(Vector3::zeros());
    s.q_ref_from_body = Quaternion::from_axis_angle(&Vector3::z(), core::f64::consts::FRAC_PI_2);
    s.v_body_mps = Vector3::new(10.0, 0.0, 0.0);
    let body = MassProperties::solid_sphere(1.0, 1.0, Vector3::zeros());
    let d = derivative(&s, &Vector3::zeros(), &Vector3::zeros(), &body);
    assert!((d.r_dot_mps - Vector3::new(0.0, 10.0, 0.0)).amax() < 1e-14);
    assert_eq!(d.v_body_dot_mps2, Vector3::zeros());
    assert_eq!(d.omega_body_dot_radps2, Vector3::zeros());
}

#[test]
fn a_symmetric_top_precesses_at_the_closed_form_rate() {
    // I₁ = I₂: ω₃ is constant and (ω₁, ω₂) turns at λ = (I₃ - I₁) ω₃ / I₁
    // (Goldstein §5.6).
    let (i1, i3) = (2.0, 5.0);
    let body = MassProperties::diagonal(1.0, Vector3::zeros(), i1, i1, i3);
    let omega0 = Vector3::new(0.4, 0.0, 1.5);
    // 10 s in 10,000 steps.
    let t = 10.0;
    let end = tumble(&body, omega0, 1e-3, 10_000, |_| {});
    let lambda = (i3 - i1) * omega0.z / i1;
    let want = Vector3::new(
        omega0.x * (lambda * t).cos(),
        omega0.x * (lambda * t).sin(),
        omega0.z,
    );
    assert!((end.omega_body_radps - want).amax() < 1e-11);
}

#[test]
fn tumbling_conserves_energy_and_momentum_through_the_flip() {
    // Spin near the intermediate axis is unstable: it flips over and over
    // (the Dzhanibekov effect). Energy and the reference-frame angular
    // momentum are conserved throughout.
    let body = MassProperties::diagonal(1.0, Vector3::zeros(), 1.0, 2.0, 3.0);
    let inertia = body.inertia_kgm2;
    let omega0 = Vector3::new(0.01, 2.0, 0.01);
    let energy = |w: &Vector3<f64>| 0.5 * w.dot(&(inertia * w));
    let momentum =
        |s: &RigidBodyState<f64>| s.q_ref_from_body.rotate(&(inertia * s.omega_body_radps));
    let (e0, h0) = (energy(&omega0), inertia * omega0);
    let mut flipped = false;
    let mut worst = (0.0_f64, 0.0_f64);
    tumble(&body, omega0, 1e-3, 20_000, |s| {
        flipped |= s.omega_body_radps.y < -1.9;
        worst.0 = worst.0.max((energy(&s.omega_body_radps) - e0).abs() / e0);
        worst.1 = worst.1.max((momentum(s) - h0).norm() / h0.norm());
    });
    assert!(flipped, "the spin never flipped");
    assert!(worst.0 < 1e-10, "energy drifted by {:e}", worst.0);
    assert!(worst.1 < 1e-9, "momentum drifted by {:e}", worst.1);
}

#[test]
fn ecef_and_eci_propagation_agree() {
    // A low orbit under point-mass gravity for ten minutes, once in ECI
    // and once in ECEF with Coriolis and centrifugal terms; the frames
    // coincide at t = 0 and ECEF turns at ω about z.
    let gm = 3.986_004_418e14;
    let w = WGS84.omega_radps;
    let r0 = Vector3::new(6.778e6, 0.0, 0.0);
    let v0_eci = Vector3::new(0.0, 5_000.0, 5_000.0);
    let pack = |r: &Vector3<f64>, v: &Vector3<f64>| {
        SVector::<f64, 6>::from_column_slice(&[r.x, r.y, r.z, v.x, v.y, v.z])
    };
    let split = |x: &SVector<f64, 6>| {
        (
            x.fixed_rows::<3>(0).into_owned(),
            x.fixed_rows::<3>(3).into_owned(),
        )
    };
    let earth_rate = Vector3::new(0.0, 0.0, w);
    let mut eci = pack(&r0, &v0_eci);
    let mut ecef = pack(&r0, &(v0_eci - earth_rate.cross(&r0)));
    let (dt, steps) = (0.5, 1_200_u32);
    for _ in 0..steps {
        eci = rk4(&eci, dt, |x| {
            let (r, v) = split(x);
            pack(&v, &point_mass_acceleration_mps2(&r, gm))
        });
        ecef = rk4(&ecef, dt, |x| {
            let (r, v) = split(x);
            let g = point_mass_acceleration_mps2(&r, gm);
            pack(&v, &acceleration_ecef_mps2(&r, &v, &g, &WGS84))
        });
    }
    let t = dt * f64::from(steps);
    // ECEF has turned ω t about z, so ECI vectors turn back by ω t in it
    // (`rotation_matrix_3d` rotates vectors actively).
    let ecef_from_eci = rotation_matrix_3d(Axis::Z, -w * t);
    let (r_inertial, v_inertial) = split(&eci);
    let (r_ecef, v_ecef) = split(&ecef);
    let r_want = ecef_from_eci * r_inertial;
    let v_want = ecef_from_eci * v_inertial - earth_rate.cross(&r_want);
    assert!(
        (r_ecef - r_want).norm() < 1e-4,
        "{}",
        (r_ecef - r_want).norm()
    );
    assert!(
        (v_ecef - v_want).norm() < 1e-7,
        "{}",
        (v_ecef - v_want).norm()
    );
}

#[test]
fn zero_mass_rates_change_nothing() {
    let body =
        MassProperties::from_products(50.0, Vector3::zeros(), [4.0, 6.0, 7.5], [0.4, -0.3, 0.6]);
    let mut s = spinning(Vector3::new(0.3, -0.2, 0.9));
    s.v_body_mps = Vector3::new(200.0, 1.0, -3.0);
    let (f, m) = (Vector3::new(100.0, 2.0, 3.0), Vector3::new(1.0, -2.0, 0.5));
    let rates = MassRates {
        mass_rate_kgps: 0.0,
        inertia_rate_kgm2ps: Matrix3::zeros(),
        exit_from_cg_m: Vector3::new(-2.0, 0.0, 0.0),
    };
    assert_eq!(
        derivative_with_mass_rates(&s, &f, &m, &body, &rates),
        derivative(&s, &f, &m, &body)
    );
}

#[test]
fn jet_damping_opposes_transverse_rate() {
    // A rocket pitching at q with its nozzle 2 m aft, burning 3 kg/s:
    // the jet-damping moment is ṁ L² q about pitch, against the rate.
    let body = MassProperties::diagonal(100.0, Vector3::zeros(), 5.0, 80.0, 80.0);
    let q = 0.2;
    let s = spinning(Vector3::new(0.0, q, 0.0));
    let rates = MassRates {
        mass_rate_kgps: -3.0,
        inertia_rate_kgm2ps: Matrix3::zeros(),
        exit_from_cg_m: Vector3::new(-2.0, 0.0, 0.0),
    };
    let zero = Vector3::zeros();
    let d = derivative_with_mass_rates(&s, &zero, &zero, &body, &rates);
    assert!(
        (d.omega_body_dot_radps2 - Vector3::new(0.0, -3.0 * 4.0 * q / 80.0, 0.0)).amax() < 1e-15
    );
    // The roll rate about the nozzle axis is not damped.
    let roll = spinning(Vector3::new(1.0, 0.0, 0.0));
    let d = derivative_with_mass_rates(&roll, &zero, &zero, &body, &rates);
    assert_eq!(d.omega_body_dot_radps2, Vector3::zeros());
}

#[test]
fn shrinking_inertia_spins_up_at_constant_momentum() {
    // About a principal axis with no moment, I ω̇ = -İ ω: d(I ω)/dt = 0,
    // as a skater pulling in their arms.
    let body = MassProperties::diagonal(10.0, Vector3::zeros(), 2.0, 2.0, 4.0);
    let s = spinning(Vector3::new(0.0, 0.0, 3.0));
    let rates = MassRates {
        mass_rate_kgps: 0.0,
        inertia_rate_kgm2ps: Matrix3::from_diagonal(&Vector3::new(0.0, 0.0, -0.5)),
        exit_from_cg_m: Vector3::zeros(),
    };
    let zero = Vector3::zeros();
    let d = derivative_with_mass_rates(&s, &zero, &zero, &body, &rates);
    // İ ω + I ω̇ = -0.5 · 3 + 4 ω̇ = 0.
    assert!((d.omega_body_dot_radps2.z - 1.5 / 4.0).abs() < 1e-15);
}

#[test]
fn moment_about_cg_is_lever_cross_force() {
    // 1000 N of thrust along x applied 3 m aft and 0.01 m below a CG at
    // the origin pitches nose up: (-3, 0, 0.01) × (1000, 0, 0) = (0, 10, 0).
    let m = moment_about_cg_nm(
        &Vector3::new(1_000.0, 0.0, 0.0),
        &Vector3::new(-3.0, 0.0, 0.01),
        &Vector3::zeros(),
    );
    assert!((m - Vector3::new(0.0, 10.0, 0.0)).amax() < 1e-12);
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let v = |i: usize| Vector3::new(x[i], x[i + 1], x[i + 2]);
        let q = Quaternion::new(x[6], x[7], x[8], x[9]);
        let state = RigidBodyState {
            r_m: v(0),
            v_body_mps: v(3),
            q_ref_from_body: q,
            omega_body_radps: v(10),
        };
        let body = MassProperties::from_products(
            x[13],
            Vector3::zeros(),
            [x[14], x[15], x[16]],
            [x[17], x[18], x[19]],
        );
        let rates = MassRates {
            mass_rate_kgps: x[20],
            inertia_rate_kgm2ps: body.inertia_kgm2.map(|e| e * x[20] * 0.01),
            exit_from_cg_m: v(0),
        };
        let force = v(3).map(|e| e * 10.0);
        let moment = v(10);
        let mut out: Vec<_> = derivative(&state, &force, &moment, &body)
            .to_vector()
            .iter()
            .copied()
            .collect();
        // The packing both ways, for the state and the derivative.
        let packed = state.to_vector();
        out.extend(
            RigidBodyState::from_vector(&packed)
                .to_vector()
                .iter()
                .copied(),
        );
        out.extend(
            RigidBodyDerivative::from_vector(&packed)
                .to_vector()
                .iter()
                .copied(),
        );
        out.extend(
            derivative_with_mass_rates(&state, &force, &moment, &body, &rates)
                .to_vector()
                .iter()
                .copied(),
        );
        out.extend(moment_about_cg_nm(&force, &v(0), &v(10)).iter().copied());
        let r = v(0).map(|e| e * 1e6);
        out.extend(
            acceleration_ecef_mps2(&r, &v(3), &v(10), &WGS84)
                .iter()
                .copied(),
        );
        out
    });
    let points: [&[f64]; 2] = [
        &[
            6.4, -1.0, 0.5, 120.0, 3.0, -4.0, 0.9, 0.1, -0.3, 0.3, 0.2, -0.1, 0.4, 80.0, 10.0,
            14.0, 19.0, 0.5, -0.4, 0.8, -2.0,
        ],
        &[
            -2.0, 5.0, 3.0, -40.0, 60.0, 9.0, 0.5, 0.5, 0.5, -0.5, -1.0, 0.6, 0.0, 12.0, 3.0, 5.0,
            6.0, -0.2, 0.3, 0.1, -0.5,
        ],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
