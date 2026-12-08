//! Mass properties: shapes against their textbook closed forms, joining
//! and removing parts against hand calculations and against shapes built
//! from pieces, frame changes, and the physical checks.

use atlas::linalg::{Matrix3, Vector3};
use atlas::rotation::{Axis, rotation_matrix_3d};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::mass::{MassError, MassProperties, aggregate};

fn close(a: &Matrix3<f64>, b: &Matrix3<f64>, tol: f64) -> bool {
    (a - b).amax() <= tol
}

#[test]
#[allow(clippy::float_cmp, clippy::many_single_char_names)] // Exact small sums; points named a to f.
fn joins_point_masses_by_hand() {
    // The C++ Vulcan's cases.
    let a = MassProperties::point_mass(1.0, Vector3::zeros());
    let b = MassProperties::point_mass(1.0, Vector3::new(2.0, 0.0, 0.0));
    let ab = a + b;
    assert_eq!(ab.mass_kg, 2.0);
    assert_eq!(ab.cg_m, Vector3::new(1.0, 0.0, 0.0));
    assert!(close(
        &ab.inertia_kgm2,
        &Matrix3::from_diagonal(&Vector3::new(0.0, 2.0, 2.0)),
        1e-15
    ));

    // 2 kg at 0 and 1 kg at 3: CG at 1, Iyy = 2·1² + 1·2² = 6.
    let c = MassProperties::point_mass(2.0, Vector3::zeros());
    let d = MassProperties::point_mass(1.0, Vector3::new(3.0, 0.0, 0.0));
    let cd = c + d;
    assert_eq!(cd.cg_m.x, 1.0);
    assert!((cd.inertia_kgm2[(1, 1)] - 6.0).abs() < 1e-15);

    // Off-axis points give products of inertia: 1 kg at (1, 1, 0) and
    // (-1, -1, 0), Ixy = ∫ x y dm = 2, entering the tensor as -2.
    let e = MassProperties::point_mass(1.0, Vector3::new(1.0, 1.0, 0.0));
    let f = MassProperties::point_mass(1.0, Vector3::new(-1.0, -1.0, 0.0));
    let ef = e + f;
    assert!(close(
        &ef.inertia_kgm2,
        &Matrix3::new(2.0, -2.0, 0.0, -2.0, 2.0, 0.0, 0.0, 0.0, 4.0),
        1e-15
    ));
    let from_products =
        MassProperties::from_products(2.0, Vector3::zeros(), [2.0, 2.0, 4.0], [2.0, 0.0, 0.0]);
    assert_eq!(ef, from_products);

    // Three points, aggregated: CG at (2/3, 2/3, 0).
    let parts = [
        a,
        b,
        MassProperties::point_mass(1.0, Vector3::new(0.0, 2.0, 0.0)),
    ];
    let all = aggregate(&parts);
    assert_eq!(all.mass_kg, 3.0);
    assert!((all.cg_m - Vector3::new(2.0, 2.0, 0.0) / 3.0).norm() < 1e-15);
    assert_eq!(aggregate(&parts[..1]), a);
    let none: [MassProperties<f64>; 0] = [];
    assert_eq!(aggregate(&none).mass_kg, 0.0);
}

#[test]
fn shapes_have_their_closed_forms() {
    let cg = Vector3::new(0.5, -1.0, 2.0);
    let sphere = MassProperties::solid_sphere(10.0, 1.0, cg);
    assert!(close(
        &sphere.inertia_kgm2,
        &Matrix3::from_diagonal_element(4.0),
        1e-15
    ));
    assert_eq!(sphere.cg_m, cg);
    // Cylinder, m = 12, r = 1, L = 2: Izz = 6, Ixx = 12 (3 + 4) / 12 = 7.
    let cylinder = MassProperties::solid_cylinder(12.0, 1.0, 2.0, cg);
    assert!(close(
        &cylinder.inertia_kgm2,
        &Matrix3::from_diagonal(&Vector3::new(7.0, 7.0, 6.0)),
        1e-14
    ));
    // Box, m = 12, edges 1, 2, 3: Ixx = 4 + 9, Iyy = 1 + 9, Izz = 1 + 4.
    let cuboid = MassProperties::solid_box(12.0, [1.0, 2.0, 3.0], cg);
    assert!(close(
        &cuboid.inertia_kgm2,
        &Matrix3::from_diagonal(&Vector3::new(13.0, 10.0, 5.0)),
        1e-14
    ));
}

#[test]
fn a_box_is_its_eight_octants() {
    // Each octant is a box of half the edges, at (±dx/4, ±dy/4, ±dz/4):
    // the parallel axis theorem must rebuild the whole box exactly.
    let (m, [dx, dy, dz]) = (8.0, [1.0, 2.0, 3.0]);
    let octants: [MassProperties<f64>; 8] = core::array::from_fn(|i| {
        let sign = |bit: usize| if i >> bit & 1 == 0 { -0.25 } else { 0.25 };
        MassProperties::solid_box(
            m / 8.0,
            [dx / 2.0, dy / 2.0, dz / 2.0],
            Vector3::new(sign(0) * dx, sign(1) * dy, sign(2) * dz),
        )
    });
    let whole = MassProperties::solid_box(m, [dx, dy, dz], Vector3::zeros());
    let rebuilt = aggregate(&octants);
    assert!((rebuilt.mass_kg - m).abs() < 1e-15);
    assert!(rebuilt.cg_m.norm() < 1e-15);
    assert!(close(&rebuilt.inertia_kgm2, &whole.inertia_kgm2, 1e-14));
}

#[test]
fn a_tube_is_a_cylinder_less_its_bore() {
    // A thick-walled tube of radii a < b and length L has
    // Izz = m (a² + b²) / 2 and Ixx = m (3 (a² + b²) + L²) / 12.
    let (a, b, length, density) = (0.3, 0.5, 2.0, 1_000.0);
    let mass = |r: f64| density * core::f64::consts::PI * r * r * length;
    let cg = Vector3::new(1.0, 2.0, 3.0);
    let outer = MassProperties::solid_cylinder(mass(b), b, length, cg);
    let bore = MassProperties::solid_cylinder(mass(a), a, length, cg);
    let tube = outer - bore;
    let m = mass(b) - mass(a);
    assert!((tube.mass_kg - m).abs() < 1e-9);
    assert!((tube.cg_m - cg).norm() < 1e-13);
    let izz = m * (a * a + b * b) / 2.0;
    let ixx = m * (3.0 * (a * a + b * b) + length * length) / 12.0;
    assert!(close(
        &tube.inertia_kgm2,
        &Matrix3::from_diagonal(&Vector3::new(ixx, ixx, izz)),
        1e-10
    ));
}

#[test]
fn removing_a_part_undoes_adding_it() {
    let body = MassProperties::from_products(
        120.0,
        Vector3::new(1.2, -0.1, 0.3),
        [40.0, 55.0, 70.0],
        [1.5, -2.0, 0.7],
    );
    let tank = MassProperties::solid_cylinder(35.0, 0.4, 1.1, Vector3::new(-0.5, 0.2, 0.0));
    let back = body + tank - tank;
    assert!((back.mass_kg - body.mass_kg).abs() < 1e-12);
    assert!((back.cg_m - body.cg_m).norm() < 1e-14);
    assert!(close(&back.inertia_kgm2, &body.inertia_kgm2, 1e-12));
    // The C++ Vulcan's case: 10 kg at 0 less 2 kg at x = 1.
    let solid = MassProperties::point_mass(10.0, Vector3::zeros());
    let hole = MassProperties::point_mass(2.0, Vector3::new(1.0, 0.0, 0.0));
    assert!(((solid - hole).cg_m.x + 0.25).abs() < 1e-15);
}

#[test]
fn moves_inertia_to_a_point() {
    // The C++ Vulcan's case: a 10 kg, 1 m sphere at x = 2, about the
    // origin: Jxx = 4, Jyy = Jzz = 4 + 10 · 4.
    let sphere = MassProperties::solid_sphere(10.0, 1.0, Vector3::new(2.0, 0.0, 0.0));
    let j = sphere.inertia_about_point_kgm2(&Vector3::zeros());
    assert!(close(
        &j,
        &Matrix3::from_diagonal(&Vector3::new(4.0, 44.0, 44.0)),
        1e-13
    ));
    // About its own CG it is unchanged.
    assert_eq!(
        sphere.inertia_about_point_kgm2(&sphere.cg_m),
        sphere.inertia_kgm2
    );
}

#[test]
fn changes_frame() {
    // A box turned 90° about z swaps its x and y moments, and its CG
    // follows the new axes from the new origin.
    let cuboid = MassProperties::solid_box(12.0, [1.0, 2.0, 3.0], Vector3::new(1.0, 0.0, 0.0));
    let c = rotation_matrix_3d(Axis::Z, core::f64::consts::FRAC_PI_2);
    let moved = cuboid.in_frame(&c, &Vector3::new(0.0, 0.0, -1.0));
    assert!((moved.cg_m - c * Vector3::new(1.0, 0.0, 1.0)).norm() < 1e-15);
    assert!(close(
        &moved.inertia_kgm2,
        &Matrix3::from_diagonal(&Vector3::new(10.0, 13.0, 5.0)),
        1e-14
    ));
    // Principal axes of a rotated body recover the moments, ascending.
    let tilted = cuboid.in_frame(&rotation_matrix_3d(Axis::X, 0.4), &Vector3::zeros());
    let e = tilted.principal_axes().unwrap();
    assert!((e.values - Vector3::new(5.0, 10.0, 13.0)).amax() < 1e-13);
}

#[test]
#[allow(clippy::float_cmp)] // Exact scaling by powers of two.
fn scales_with_density() {
    let sphere = MassProperties::solid_sphere(100.0, 2.0, Vector3::zeros());
    let half = sphere * 0.5;
    assert_eq!(half.mass_kg, 50.0);
    assert_eq!(half.inertia_kgm2, sphere.inertia_kgm2 * 0.5);
    assert_eq!(sphere.scaled(2.0).mass_kg, 200.0);
}

#[test]
fn checks_physical_validity() {
    let sphere = MassProperties::solid_sphere(100.0, 2.0, Vector3::zeros());
    assert_eq!(sphere.check_physical(), Ok(()));
    assert_eq!(
        MassProperties::point_mass(3.0, Vector3::zeros()).check_physical(),
        Ok(())
    );
    // A flat plate sits on the triangle inequality's edge: Izz = Ixx + Iyy.
    let plate = MassProperties::solid_box(2.0, [1.0, 2.0, 0.0], Vector3::zeros());
    assert_eq!(plate.check_physical(), Ok(()));

    assert_eq!(
        MassProperties::point_mass(-1.0, Vector3::zeros()).check_physical(),
        Err(MassError::InvalidMass)
    );
    assert_eq!(
        MassProperties::point_mass(f64::NAN, Vector3::zeros()).check_physical(),
        Err(MassError::InvalidMass)
    );
    let zero = Vector3::zeros();
    assert_eq!(
        MassProperties::diagonal(1.0, zero, -1.0, 2.0, 2.0).check_physical(),
        Err(MassError::NegativeMoment)
    );
    assert_eq!(
        MassProperties::diagonal(1.0, zero, 1.0, 1.0, 3.0).check_physical(),
        Err(MassError::TriangleInequality)
    );
    let mut lopsided = sphere;
    lopsided.inertia_kgm2[(0, 1)] = 5.0;
    assert!(matches!(
        lopsided.check_physical(),
        Err(MassError::InvalidTensor(_))
    ));
    let mut lost = sphere;
    lost.cg_m.y = f64::INFINITY;
    assert_eq!(lost.check_physical(), Err(MassError::InvalidCg));
    assert_eq!(
        MassProperties::diagonal(0.0, zero, 1.0, 1.0, 1.0).check_physical(),
        Err(MassError::InertiaWithoutMass)
    );
}

#[test]
fn massless_sums_stay_defined() {
    // Two massless markers, and a part taken from itself, give a massless
    // body at the origin, not NaN.
    let marker = MassProperties::point_mass(0.0, Vector3::new(1.0, 2.0, 3.0));
    let both = aggregate(&[marker, marker]);
    assert!(both.mass_kg.abs() < f64::MIN_POSITIVE);
    assert_eq!(both.cg_m, Vector3::zeros());
    assert_eq!(both.check_physical(), Ok(()));
    let tank = MassProperties::solid_sphere(40.0, 0.5, Vector3::new(1.0, 0.0, -0.2));
    let empty = tank - tank;
    assert!(empty.mass_kg.abs() < f64::MIN_POSITIVE);
    assert_eq!(empty.cg_m, Vector3::zeros());
    assert!(empty.inertia_kgm2.amax() < 1e-12);
}

#[test]
fn near_cancellation_counts_as_massless() {
    // A residual of one rounding error is noise, so its CG would be too:
    // the sum is massless at the origin. A real small remainder is kept.
    let heavy = MassProperties::point_mass(1.0 + f64::EPSILON, Vector3::new(1.0, 2.0, 3.0));
    let light = MassProperties::point_mass(1.0, Vector3::new(-1.0, 0.0, 0.0));
    let residue = heavy - light;
    assert!(residue.mass_kg.abs() < f64::MIN_POSITIVE);
    assert_eq!(residue.cg_m, Vector3::zeros());
    let part = MassProperties::point_mass(0.999, Vector3::new(1.0, 2.0, 3.0));
    let rest = MassProperties::point_mass(1.0, Vector3::new(1.0, 2.0, 3.0)) - part;
    assert!((rest.mass_kg - 0.001).abs() < 1e-15);
    assert!((rest.cg_m - Vector3::new(1.0, 2.0, 3.0)).amax() < 1e-9);
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let cg = Vector3::new(x[0], x[1], x[2]);
        let sphere = MassProperties::solid_sphere(x[3], x[4], cg);
        let cylinder = MassProperties::solid_cylinder(x[3], x[4], x[5], -cg);
        let cuboid = MassProperties::solid_box(x[5], [x[3], x[4], x[5]], cg * x[4]);
        let point = MassProperties::point_mass(x[4], Vector3::new(x[5], x[0], x[1]));
        let joined = aggregate(&[sphere, cylinder, cuboid]) - point;
        let c = rotation_matrix_3d(Axis::Y, x[0]);
        let moved = (joined * x[5]).in_frame(&c, &cg);
        let mut out = vec![joined.mass_kg, moved.mass_kg];
        out.extend(joined.cg_m.iter().copied());
        out.extend(joined.inertia_kgm2.iter().copied());
        out.extend(moved.cg_m.iter().copied());
        out.extend(moved.inertia_kgm2.iter().copied());
        out.extend(joined.inertia_about_point_kgm2(&cg).iter().copied());
        out
    });
    let points: [&[f64]; 2] = [
        &[0.3, -0.2, 0.5, 4.0, 1.5, 2.5],
        &[-1.0, 0.4, 0.1, 9.0, 0.7, 1.2],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn principal_axes_trace() {
    // Distinct moments, so the traced closed form is well conditioned.
    let m = model!(|x| {
        let body = MassProperties::from_products(
            x[0],
            Vector3::zeros(),
            [x[1], x[2], x[3]],
            [x[4], x[5], x[6]],
        );
        let e = body.principal_axes().unwrap();
        e.values.iter().copied().collect::<Vec<_>>()
    });
    let points: [&[f64]; 2] = [
        &[10.0, 4.0, 7.0, 9.0, 0.5, -0.3, 0.2],
        &[3.0, 12.0, 15.0, 20.0, -1.0, 0.8, 1.5],
    ];
    assert_differentiable(&m, &points, &Options::default());
}
