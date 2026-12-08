//! The centered dipole: its closed forms, the Earth's field directions
//! (where the C++ Vulcan had the sign reversed), and the C++ cases.

use core::f64::consts::FRAC_PI_4;

use atlas::linalg::Vector3;
use vulcan::earth::WGS84;
use vulcan::geodetic::Lla;
use vulcan::magnetic::{Dipole, FieldElements};

/// The C++ Vulcan's constants: 31.2 µT, an axial dipole.
fn axial() -> Dipole {
    Dipole::new(3.12e-5, WGS84.a_m, 90.0_f64.to_radians(), 0.0)
}

#[test]
fn the_field_points_north_at_the_equator_and_down_at_the_north_pole() {
    let dipole = axial();
    let equator = dipole.field_ecef_t(&Vector3::new(WGS84.a_m, 0.0, 0.0));
    assert!(equator.x.abs() < 1e-20 && equator.y.abs() < 1e-20);
    assert!((equator.z - 3.12e-5).abs() < 1e-15, "{equator:?}");
    let pole = dipole.field_ecef_t(&Vector3::new(0.0, 0.0, WGS84.a_m));
    assert!((pole.z + 6.24e-5).abs() < 1e-15, "{pole:?}");
    let ned = dipole.field_ned_t(
        &Lla {
            lat_rad: 1.2,
            lon_rad: -0.4,
            alt_m: 0.0,
        },
        &WGS84,
    );
    assert!(ned.x > 0.0 && ned.z > 0.0 && ned.y.abs() < 1e-18, "{ned:?}");
}

#[test]
fn intensities_follow_the_closed_forms() {
    let dipole = axial();
    // C++ cases: B₀ at the equator, √2.5 B₀ at 45°, 2 B₀ at the pole.
    assert!((dipole.surface_intensity_t(0.0) - 3.12e-5).abs() < 1e-18);
    assert!((dipole.surface_intensity_t(FRAC_PI_4) / 3.12e-5 - 2.5_f64.sqrt()).abs() < 1e-12);
    assert!((dipole.surface_intensity_t(90.0_f64.to_radians()) / 3.12e-5 - 2.0).abs() < 1e-12);
    // |B| falls as r⁻³, to about 100 nT at GEO.
    let r = Vector3::new(3.0e6, 4.0e6, 5.0e6);
    let doubled = r * 2.0;
    assert!((dipole.magnitude_t(&r) / dipole.magnitude_t(&doubled) - 8.0).abs() < 1e-12);
    let geo = dipole.magnitude_t(&Vector3::new(42_164e3, 0.0, 0.0)) * 1e9;
    assert!((50.0..200.0).contains(&geo), "{geo} nT");
    for r in [r, Vector3::new(-1e6, 7e6, -2e6)] {
        let field = dipole.field_ecef_t(&r).norm();
        assert!((field / dipole.magnitude_t(&r) - 1.0).abs() < 1e-14);
    }
}

#[test]
fn inclination_is_atan_of_twice_the_tangent() {
    let dipole = axial();
    assert!(dipole.inclination_rad(0.0_f64).abs() < 1e-15);
    assert!((dipole.inclination_rad(90.0_f64.to_radians()) - 90.0_f64.to_radians()).abs() < 1e-12);
    let lat = FRAC_PI_4;
    assert!((dipole.inclination_rad(lat) - (2.0 * lat.tan()).atan()).abs() < 1e-15);
    assert!((dipole.inclination_rad(-lat) + (2.0 * lat.tan()).atan()).abs() < 1e-15);
    // And the field's own dip agrees, on a sphere.
    let r = Vector3::new(2.0e6, 3.0e6, 5.0e6) * (WGS84.a_m / 6.164e6);
    let lat_m: f64 = dipole.magnetic_latitude_rad(&r);
    let spherical = Lla {
        lat_rad: lat_m,
        lon_rad: r.y.atan2(r.x),
        alt_m: 0.0,
    };
    let b_ned = vulcan::local_frames::dcm_ned_from_ecef(spherical.lat_rad, spherical.lon_rad)
        * dipole.field_ecef_t(&r);
    let dip = FieldElements::from_ned(&b_ned).inclination_rad;
    assert!((dip - dipole.inclination_rad(lat_m)).abs() < 1e-12);
}

#[test]
fn a_tilted_dipole_uses_its_axis_everywhere() {
    // The C++ field_ned ignored the tilt it declared; here the magnetic
    // equator through the tilted axis has no vertical field.
    let dipole = Dipole::new(
        3.12e-5,
        WGS84.a_m,
        (90.0_f64 - 11.5).to_radians(),
        (-72.6_f64).to_radians(),
    );
    let [x, y, z] = dipole.north_pole_ecef();
    let axis = Vector3::new(x, y, z);
    let across = axis.cross(&Vector3::new(0.0, 0.0, 1.0)).normalize() * WGS84.a_m;
    assert!(dipole.magnetic_latitude_rad(&across).abs() < 1e-12);
    let field = dipole.field_ecef_t(&across);
    assert!(field.dot(&across).abs() / field.norm() / WGS84.a_m < 1e-12);
    assert!((field.normalize() - axis).norm() < 1e-12);
}

#[test]
fn the_constructor_keeps_its_inputs_and_a_unit_axis() {
    let dipole = Dipole::new(2.9e-5, 6.3712e6, 1.4, -1.2);
    assert_eq!(dipole.equatorial_field_t().to_bits(), 2.9e-5_f64.to_bits());
    assert_eq!(dipole.radius_m().to_bits(), 6.3712e6_f64.to_bits());
    let [x, y, z] = dipole.north_pole_ecef();
    assert!(((x * x + y * y + z * z).sqrt() - 1.0).abs() < 1e-15);
    assert!((z - 1.4_f64.sin()).abs() < 1e-15);
    assert!((y.atan2(x) - (-1.2)).abs() < 1e-15);
}
