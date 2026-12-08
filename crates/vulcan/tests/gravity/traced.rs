//! Every gravity model traced through Mercury: native and traced values
//! agree, and derivatives match finite differences, over the poles too.

use atlas::linalg::Vector3;
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::gravity::{
    SphericalHarmonics, Zonal, point_mass_acceleration_mps2, point_mass_potential_m2ps2,
};

/// Positions in Mm, so finite differences see well-scaled inputs.
const POINTS: [&[f64]; 5] = [
    &[6.378_137, 0.0, 0.0],
    &[4.5, -2.1, 4.6],
    &[-3.0, 5.2, -2.6],
    &[0.0, 0.0, 6.356_752],
    &[0.0, 0.0, -6.5],
];

#[test]
fn point_mass_and_zonal_trace() {
    let m = model!(|x| {
        let r = Vector3::new(x[0], x[1], x[2]).map(|e| e * 1e6);
        let mut out: Vec<_> = point_mass_acceleration_mps2(&r, 3.986e14)
            .iter()
            .copied()
            .collect();
        out.push(point_mass_potential_m2ps2(&r, 3.986e14) / 1e7);
        out.extend(Zonal::EGM2008.acceleration_mps2(&r).iter().copied());
        out.push(Zonal::EGM2008.potential_m2ps2(&r) / 1e7);
        out
    });
    assert_differentiable(&m, &POINTS, &Options::default());
}

#[test]
fn spherical_harmonics_trace() {
    let m = model!(|x| {
        let r = Vector3::new(x[0], x[1], x[2]).map(|e| e * 1e6);
        let model = SphericalHarmonics::EGM2008.truncated(16);
        let mut out: Vec<_> = model.acceleration_mps2(&r).iter().copied().collect();
        out.push(model.potential_m2ps2(&r) / 1e7);
        out
    });
    assert_differentiable(&m, &POINTS, &Options::default());
}
