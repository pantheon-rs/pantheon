//! The fields traced through Mercury: native against traced values and
//! derivatives against finite differences, over the poles too.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::earth::WGS84;
use vulcan::geodetic::Lla;
use vulcan::magnetic::{Dipole, FieldElements, IGRF14};

#[test]
fn spherical_harmonic_field_traces() {
    let m = model!(|x| {
        let field = IGRF14
            .coefficients_at(2025.0)
            .unwrap_or_else(|_| unreachable!());
        let r = Vector3::new(x[0] * 1e6, x[1] * 1e6, x[2] * 1e6);
        field
            .field_ecef_t(&r)
            .iter()
            .map(|&b| b * 1e5)
            .collect::<Vec<_>>()
    });
    let points: [&[f64]; 3] = [
        &[4.0, -3.0, 3.5],
        &[0.0, 0.0, 6.4], // Over the pole.
        &[-6.9, 0.2, -0.1],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn dipole_and_elements_trace() {
    const LAT: f64 = 1.4;
    let m = model!(|x| {
        let dipole = Dipole::new(3e-5, WGS84.a_m, LAT, -1.2);
        let r = Vector3::new(x[0] * 1e6, x[1] * 1e6, x[2] * 1e6);
        let b = dipole.field_ecef_t(&r).map(|c| c * 1e5);
        let elements = FieldElements::from_ned(&b);
        let mut out: Vec<_> = b.iter().copied().collect();
        out.push(dipole.magnitude_t(&r) * 1e5);
        out.push(dipole.magnetic_latitude_rad(&r));
        out.push(dipole.surface_intensity_t(x[0]) * 1e5);
        out.push(dipole.inclination_rad(x[1]));
        out.extend([
            elements.horizontal_t,
            elements.total_t,
            elements.inclination_rad,
            elements.declination_rad,
        ]);
        out
    });
    let points: [&[f64]; 2] = [&[4.0, -3.0, 3.5], &[-1.0, 6.0, -2.0]];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn ned_fields_trace_in_latitude_longitude_and_altitude() {
    let m = model!(|x| {
        let field = IGRF14
            .coefficients_at(2025.0)
            .unwrap_or_else(|_| unreachable!());
        let dipole = field.dipole();
        let lla = Lla {
            lat_rad: x[0],
            lon_rad: x[1],
            alt_m: x[2] * 1e5,
        };
        let mut out: Vec<_> = field
            .field_ned_t(&lla, &WGS84)
            .iter()
            .map(|&b| b * 1e5)
            .collect();
        out.extend(dipole.field_ned_t(&lla, &WGS84).iter().map(|&b| b * 1e5));
        out
    });
    let points: [&[f64]; 3] = [&[0.7, -1.3, 0.0], &[-1.2, 2.5, 4.0], &[1.5, 0.3, 0.1]];
    assert_differentiable(&m, &points, &Options::default());
}
