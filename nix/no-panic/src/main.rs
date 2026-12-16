//! Calls every public `f64` entry point of the flight crates, matrices at
//! every order from 1 to 9 and at 12, from a bare-metal binary whose panic
//! handler calls a symbol that does not exist. nix/no-panic.nix links it:
//! the link fails if any panic path survives optimization.

#![no_std]
#![no_main]

use atlas::euler::{
    EulerSequence, dcm_from_euler, euler_from_dcm, euler_from_quaternion, quaternion_from_euler,
};
use atlas::linalg::{
    SMatrix, SVector, Vector3, det, eig_symmetric, expm, expm_squarings, expm_with_squarings,
    inner, inv, norm, normalize, pinv, solve,
};
use atlas::quaternion::{Quaternion, attitude_error, slerp, squad, squad_control_point};
use atlas::rotation::{
    Axis, axis_angle_from_dcm, body_rate_from_dcm_rate, dcm_from_axis_angle,
    dcm_from_rotation_vector, dcm_from_small_angle, dcm_rate, is_valid_rotation_matrix,
    rotation_matrix_2d, rotation_matrix_3d, rotation_matrix_from_euler_angles,
    rotation_vector_from_dcm, skew, small_angle_from_dcm, unskew,
};
use atlas::table::{Extrapolation, Table1, Table2, Table3};
use atlas::time::Time;
use atlas::{logic, random, spacing};
use core::hint::black_box;
use vulcan::atmosphere::{self, exponential, ussa1976};
use vulcan::calendar::{self, Date, Weekday};
use vulcan::earth_orientation::{
    self, EarthOrientation, EarthOrientationParameters, EopTable, OrientationClock,
};
use vulcan::earth_rotation::EarthRotation;
use vulcan::epoch::{self, Epoch, GpsWeek, UtcTime};
use vulcan::geodetic::{self, Lla, Spherical};
use vulcan::imu_noise::{self, ImuDraws, ImuNoise, ImuNoiseState};
use vulcan::julian_date::{self, JulianDate};
use vulcan::magnetic::{Dipole, FieldElements, IGRF14, WMM2025};
use vulcan::mass::MassProperties;
use vulcan::noise::{self, GaussMarkov, RandomWalk};
use vulcan::orbital::elements::OrbitalElements;
use vulcan::orbital::equinoctial::ModifiedEquinoctial;
use vulcan::orbital::lambert::{Branch, Direction};
use vulcan::orbital::{InertialState, anomaly, lambert, propagation, quantities, transfer};
use vulcan::turbulence::{Exceedance, Severity, Spectrum};
use vulcan::{
    aero_forces, air_data, angle, dryden, earth, frame_kinematics, geodesic, gravity, guided,
    leap_seconds, line_of_sight, linear_systems, local_frames, mass, nonlinear_elements,
    oscillators, point_mass, propulsion, rail_launch, rigid_body, slosh, trim, turbulence, units,
    vehicle_frames, von_karman, wind_profile,
};
use vulcan::{eclipse, ephemeris};

unsafe extern "C" {
    fn no_panic_path_reached() -> !;
}

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // SAFETY: never runs; the link fails if anything can reach it.
    unsafe { no_panic_path_reached() }
}

/// An input the optimizer cannot see through.
fn opaque<T>(value: T) -> T {
    black_box(value)
}

/// An output the optimizer must compute.
fn keep<T>(value: T) {
    black_box(value);
}

fn square<const N: usize>() {
    let a = opaque(SMatrix::<f64, N, N>::identity());
    keep(solve(&a, &opaque(SVector::<f64, N>::zeros())));
    keep(inv(&a));
    keep(det(&a));
    keep(eig_symmetric(&a));
    keep(norm(&a));
    keep(inner(&a, &a));
    keep(normalize(&opaque(SVector::<f64, N>::zeros())));
    keep(is_valid_rotation_matrix(&a, 1e-9));
    keep(expm(&a));
    keep(expm_with_squarings(&a, opaque(3)));
}

fn rectangular<const R: usize, const C: usize>() {
    keep(pinv(&opaque(SMatrix::<f64, R, C>::zeros())));
}

fn attitude() {
    let q = opaque(Quaternion::<f64>::identity());
    let v = opaque(SVector::<f64, 3>::zeros());
    keep(Quaternion::new(opaque(1.0), 0.0, 0.0, 0.0));
    keep(Quaternion::from_coeffs(&q.coeffs()));
    keep(q.vector());
    keep(q.scale(opaque(2.0)));
    keep(q.conjugate());
    keep(q.squared_norm());
    keep(q.norm());
    keep(q + q);
    keep(-q);
    keep(q.normalized());
    keep(q.inverse());
    keep(q.rotate(&v));
    keep(q * q);
    keep(q.to_rotation_matrix());
    keep(Quaternion::from_rotation_matrix(&q.to_rotation_matrix()));
    keep(q.to_euler());
    keep(Quaternion::from_euler(opaque(0.1), 0.2, 0.3));
    keep(Quaternion::from_axis_angle(&v, opaque(0.1)));
    keep(Quaternion::from_rotation_vector(&v));
    keep(q.to_rotation_vector());
    keep(slerp(&q, &q, opaque(0.5)));
    keep(rotation_matrix_2d(opaque(0.1)));
    keep(rotation_matrix_3d(opaque(Axis::X), opaque(0.1)));
    keep(rotation_matrix_from_euler_angles(opaque(0.1), 0.2, 0.3));
    let m = q.to_rotation_matrix();
    keep(skew(&v));
    keep(unskew(&m));
    keep(dcm_from_small_angle(&v));
    keep(small_angle_from_dcm(&m));
    keep(dcm_from_axis_angle(&v, opaque(0.1)));
    keep(dcm_from_rotation_vector(&v));
    keep(rotation_vector_from_dcm(&m));
    keep(axis_angle_from_dcm(&m));
    keep(dcm_rate(&m, &v));
    keep(body_rate_from_dcm_rate(&m, &m));
    keep(Axis::index(opaque(Axis::Y)));
    keep(Quaternion::exp(&v));
    keep(q.log());
    keep(q.rate(&v));
    keep(q.body_rate(&q));
    keep(attitude_error(&q, &q));
    keep(squad_control_point(&q, &q, &q));
    keep(squad(&q, &q, &q, &q, opaque(0.5)));
    keep(expm_squarings(opaque(10.0)));
    let sequence = opaque(EulerSequence::ZXZ);
    keep(sequence.axes());
    keep(sequence.is_proper());
    keep(dcm_from_euler(sequence, &v));
    keep(quaternion_from_euler(sequence, &v));
    keep(euler_from_dcm(sequence, &m));
    keep(euler_from_quaternion(sequence, &q));
}

fn sampling_and_logic() {
    let mut out = [0.0_f64; 16];
    let out = opaque(&mut out[..]);
    keep(spacing::linspace(opaque(0.0), 1.0, out));
    keep(spacing::cosine_spacing(opaque(0.0), 1.0, out));
    keep(spacing::sinspace(opaque(0.0), 1.0, opaque(true), out));
    keep(spacing::logspace(opaque(0.0), 1.0, out));
    keep(spacing::geomspace(opaque(1.0), 2.0, out));
    let key = random::Key::from_ids(opaque(&[1_u64, 2, 3][..]));
    keep(random::Key::id(opaque("imu")));
    keep(random::philox4x64(opaque([1, 2, 3, 4]), key.0));
    let i = opaque(7_u64);
    keep(random::random_u64(&key, i));
    keep(random::uniform(&key, i));
    keep(random::uniform_in(&key, i, -1.0, 1.0));
    keep(random::uniform_int(&key, i, opaque(-5), 5));
    keep(random::normal(&key, i));
    keep(random::normal_with(&key, i, 1.0, 2.0));
    keep(random::gaussian::<3>(&key, i));
    keep(random::correlated_gaussian(
        &key,
        i,
        &opaque(SMatrix::<f64, 3, 3>::identity()),
    ));
    let x = opaque(0.5_f64);
    keep(logic::if_else(logic::lt(x, 1.0), x, 2.0));
    keep(logic::and(logic::le(x, 1.0), logic::gt(x, 0.0)));
    keep(logic::or(logic::ge(x, 1.0), logic::eq(x, 0.0)));
    keep(logic::not(logic::ne(x, 0.0)));
    keep(logic::clamp(x, 0.0, 1.0));
    keep(logic::all(out));
    keep(logic::any(out));
    keep(logic::select(opaque([x; 4]), [1.0, 2.0, 3.0, 4.0], 0.0));
    keep(logic::sigmoid_blend(x, 0.0, 1.0, 2.0, 10.0));
}

/// Gridded tables at two sizes per axis, so the cell loop is probed at its
/// edge (two points) and inside.
fn tables() {
    let x = opaque(0.3);
    let mode = opaque(Extrapolation::Linear);
    let t1 = Table1::new(opaque([0.0, 1.0, 2.0, 4.0]), opaque([1.0, 2.0, 0.0, 3.0]));
    if let Ok(t) = t1 {
        let t = t.with_extrapolation(mode);
        keep(t.eval(x));
        keep(t.grid());
        keep(t.values());
        keep(t.extrapolation());
    }
    let t2 = Table2::new(
        opaque([0.0, 1.0]),
        opaque([0.0, 1.0, 2.0]),
        opaque([[1.0; 3]; 2]),
    );
    if let Ok(t) = t2 {
        let t = t.with_extrapolation(mode);
        keep(t.eval(x, x));
        keep(t.grid1());
        keep(t.grid2());
        keep(t.values());
        keep(t.extrapolation());
    }
    let t3 = Table3::new(
        opaque([0.0, 1.0]),
        opaque([0.0, 1.0, 2.0]),
        opaque([0.0, 1.0, 2.0, 3.0, 4.0]),
        opaque([[[1.0; 5]; 3]; 2]),
    );
    if let Ok(t) = t3 {
        let t = t.with_extrapolation(mode);
        keep(t.eval(x, x, x));
        keep(t.grid1());
        keep(t.grid2());
        keep(t.grid3());
        keep(t.values());
        keep(t.extrapolation());
    }
}

fn time() {
    let n = opaque(1_500_000_000_i64);
    let t = Time::from_nanos(n);
    keep(Time::from_micros(n));
    keep(Time::from_millis(n));
    keep(Time::from_secs(n));
    keep(Time::from_secs_nanos(n, n));
    keep(Time::from_secs_f64(opaque(1.25)));
    keep(t.as_nanos());
    keep(t.whole_secs());
    keep(t.subsec_nanos());
    keep(t.as_secs_f64());
    keep(t.secs_since(opaque(Time::MIN)));
    keep(t.checked_add(opaque(Time::MAX)));
    keep(t.checked_sub(opaque(Time::MIN)));
    keep(t.checked_mul(n));
    keep(t.checked_div_euclid(opaque(Time::ZERO)));
    keep(t.checked_rem_euclid(opaque(Time::ZERO)));
}

/// Vulcan's base: the Earth model, units and angles.
fn vulcan_base() {
    let x = opaque(0.5_f64);
    keep(earth::EarthModel::new(opaque(6_378_137.0), 0.003, 7e-5, 4e14).mean_radius_m());
    keep(units::ft_to_m(x));
    keep(units::m_to_ft(x));
    keep(units::in_to_m(x));
    keep(units::m_to_in(x));
    keep(units::nmi_to_m(x));
    keep(units::m_to_nmi(x));
    keep(units::km_to_m(x));
    keep(units::m_to_km(x));
    keep(units::kt_to_mps(x));
    keep(units::mps_to_kt(x));
    keep(units::fps_to_mps(x));
    keep(units::mps_to_fps(x));
    keep(units::lbm_to_kg(x));
    keep(units::kg_to_lbm(x));
    keep(units::slug_to_kg(x));
    keep(units::kg_to_slug(x));
    keep(units::slug_to_lbm(x));
    keep(units::lbm_to_slug(x));
    keep(units::lbf_to_n(x));
    keep(units::n_to_lbf(x));
    keep(units::slugft2_to_kgm2(x));
    keep(units::kgm2_to_slugft2(x));
    keep(units::lbmft2_to_kgm2(x));
    keep(units::kgm2_to_lbmft2(x));
    keep(units::slugin2_to_kgm2(x));
    keep(units::kgm2_to_slugin2(x));
    keep(units::lbmin2_to_kgm2(x));
    keep(units::kgm2_to_lbmin2(x));
    keep(units::psi_to_pa(x));
    keep(units::pa_to_psi(x));
    keep(units::atm_to_pa(x));
    keep(units::pa_to_atm(x));
    keep(units::celsius_to_kelvin(x));
    keep(units::kelvin_to_celsius(x));
    keep(units::rankine_to_kelvin(x));
    keep(units::kelvin_to_rankine(x));
    keep(units::fahrenheit_to_kelvin(x));
    keep(units::kelvin_to_fahrenheit(x));
    keep(angle::deg_to_rad(x));
    keep(angle::rad_to_deg(x));
    keep(angle::arcsec_to_rad(x));
    keep(angle::rad_to_arcsec(x));
    keep(angle::wrap_to_2pi(x));
    keep(angle::wrap_to_pi(x));
    keep(angle::wrap_to_360(x));
    keep(angle::wrap_to_180(x));
}

fn vulcan_atmosphere() {
    let z = opaque(12_000.0_f64);
    keep(ussa1976::geopotential_altitude_m(z));
    keep(ussa1976::geometric_altitude_m(z));
    keep(ussa1976::gravity_mps2(z));
    keep(ussa1976::temperature_k(z));
    keep(ussa1976::pressure_pa(z));
    keep(ussa1976::density_kgpm3(z));
    keep(ussa1976::speed_of_sound_mps(z));
    keep(ussa1976::dynamic_viscosity_pas(z));
    keep(atmosphere::sutherland_viscosity_pas(z));
    keep(exponential::isothermal_scale_height_m(z));
    let model = opaque(exponential::STANDARD);
    keep(model.density_kgpm3(z));
    keep(model.pressure_pa(z));
    keep(model.altitude_from_density_m(z));
    keep(model.altitude_from_pressure_m(z));
    keep(model.speed_of_sound_mps());
    keep(model.state(z));
    let atmosphere = ussa1976::state(z);
    let v_ground = Vector3::new(opaque(200.0), 3.0, 5.0);
    let v_air = air_data::air_velocity_mps(&v_ground, &Vector3::new(1.0, opaque(2.0), 0.0));
    let speed = air_data::airspeed_mps(&v_air);
    keep(air_data::dynamic_pressure_pa(
        atmosphere.density_kgpm3,
        speed,
    ));
    keep(air_data::mach(speed, atmosphere.speed_of_sound_mps));
    keep(air_data::reynolds(
        atmosphere.density_kgpm3,
        speed,
        z,
        atmosphere.dynamic_viscosity_pas,
    ));
    keep(air_data::alpha_beta_rad(&v_air));
    let air = air_data::air_data(&atmosphere, &v_air, opaque(3.0));
    keep(air);
    let geometry = aero_forces::ReferenceGeometry {
        area_m2: opaque(0.55),
        chord_m: 0.19,
        span_m: 2.9,
        moment_ref_body_m: Vector3::new(opaque(0.05), 0.0, 0.0),
    };
    let wind = aero_forces::WindForceCoefficients {
        drag: opaque(0.04),
        side: 0.0,
        lift: 0.6,
    };
    let body = aero_forces::BodyForceCoefficients {
        x: opaque(-0.04),
        y: 0.0,
        z: -0.6,
    };
    let moments = aero_forces::MomentCoefficients {
        roll: opaque(0.01),
        pitch: -0.02,
        yaw: 0.0,
    };
    let q = air.dynamic_pressure_pa;
    let force = aero_forces::force_body_n(q, geometry.area_m2, &body);
    keep(aero_forces::force_wind_n(q, geometry.area_m2, &wind));
    keep(aero_forces::force_body_from_wind_n(
        q,
        geometry.area_m2,
        air.alpha_rad,
        air.beta_rad,
        &wind,
    ));
    let moment = aero_forces::moment_ref_nm(q, &geometry, &moments);
    keep(aero_forces::moment_about_cg_nm(
        &force, &moment, &geometry, &v_ground,
    ));
    keep(aero_forces::nondimensional_rates(&v_air, speed, &geometry));
    keep(aero_forces::wrench(
        &air, &geometry, &v_ground, &wind, &moments,
    ));
    keep(aero_forces::wrench_body(
        &air, &geometry, &v_ground, &body, &moments,
    ));
    let slope = opaque(3.45);
    let cl = |a: f64, d: f64| 0.28 + slope * a + 0.36 * d;
    let cm = |a: f64, d: f64| -0.02 - 0.38 * a - 0.5 * d;
    let cl_req = trim::required_lift_coefficient(opaque(132.0), 1.0, 400.0, 0.55);
    keep(trim::trim_alpha(
        |a| cl(a, 0.0),
        cl_req,
        opaque(0.0),
        opaque(8),
    ));
    keep(trim::trim_longitudinal(
        cl,
        cm,
        cl_req,
        opaque(0.0),
        0.0,
        opaque(8),
    ));
}

fn vulcan_coordinates() {
    let earth = opaque(earth::WGS84);
    let lla = Lla {
        lat_rad: opaque(0.5),
        lon_rad: 0.2,
        alt_m: 100.0,
    };
    let r = geodetic::ecef_from_lla(&lla, &earth);
    keep(geodetic::lla_from_ecef(&r, &earth));
    keep(geodetic::spherical_from_ecef(&r));
    keep(geodetic::ecef_from_spherical(&Spherical {
        lat_gc_rad: opaque(0.5),
        lon_rad: 0.2,
        radius_m: 7e6,
    }));
    keep(geodetic::geocentric_latitude_rad(lla.lat_rad, &earth));
    keep(geodetic::geodetic_latitude_rad(lla.lat_rad, &earth));
    keep(geodetic::prime_vertical_radius_m(lla.lat_rad, &earth));
    keep(geodetic::meridian_radius_m(lla.lat_rad, &earth));
    let angle = opaque(0.3);
    keep(local_frames::dcm_ned_from_ecef(lla.lat_rad, angle));
    keep(local_frames::dcm_enu_from_ecef(lla.lat_rad, angle));
    let enu_from_ned: atlas::linalg::Matrix3<f64> = local_frames::dcm_enu_from_ned();
    keep(enu_from_ned);
    keep(local_frames::dcm_ned_from_ecef_at(&r, &earth));
    keep(local_frames::dcm_enu_from_ecef_at(&r, &earth));
    keep(local_frames::dcm_geocentric_ned_from_ecef_at(&r));
    keep(local_frames::dcm_rail_from_ned(angle, angle));
    keep(local_frames::dcm_cda_from_ned(angle));
    let ned = local_frames::ned_from_ecef_m(&r, &lla, &earth);
    keep(local_frames::ecef_from_ned_m(&ned, &lla, &earth));
    let enu = local_frames::enu_from_ecef_m(&r, &lla, &earth);
    keep(local_frames::ecef_from_enu_m(&enu, &lla, &earth));
    let cda = local_frames::cda_from_ecef_m(&r, &lla, angle, &earth);
    keep(local_frames::ecef_from_cda_m(&cda, &lla, angle, &earth));
}

fn vulcan_frames() {
    let earth = opaque(earth::WGS84);
    let angle = opaque(0.3);
    let v = Vector3::new(opaque(120.0), -40.0, 5.0);
    let r = Vector3::new(opaque(4.2e6), -1.1e6, 4.6e6);
    keep(vehicle_frames::dcm_body_from_ned(angle, angle, angle));
    keep(vehicle_frames::flight_path_angles_rad(&v));
    keep(vehicle_frames::dcm_path_from_ned(&v));
    keep(vehicle_frames::dcm_stability_from_body(angle));
    keep(vehicle_frames::dcm_wind_from_body(angle, angle));
    let c = vehicle_frames::dcm_body_from_ned(0.0, 0.0, angle);
    let earth_rate: Vector3<f64> = frame_kinematics::earth_rate_ecef_radps(&earth);
    keep(earth_rate);
    keep(frame_kinematics::earth_rate_ned_radps(angle, &earth));
    keep(frame_kinematics::inertial_velocity_ecef_mps(&r, &v, &earth));
    keep(frame_kinematics::eci_velocity_mps(&c, &r, &v, &earth));
    keep(frame_kinematics::ecef_velocity_mps(&c, &r, &v, &earth));
    keep(frame_kinematics::coriolis_mps2(&v, &earth));
    keep(frame_kinematics::centrifugal_mps2(&r, &earth));
    keep(frame_kinematics::transport_rate_ned_radps(
        &v, angle, 100.0, &earth,
    ));
    keep(frame_kinematics::ned_rate_inertial_radps(
        &v, angle, 100.0, &earth,
    ));
    keep(frame_kinematics::range_m(&r, &v));
    keep(frame_kinematics::range_rate_mps(&r, &v, &v, &r));
}

fn vulcan_geodesic() {
    let earth = opaque(earth::WGS84);
    let (lat1, lon1) = (opaque(0.7), opaque(-1.3));
    let (lat2, lon2) = (opaque(-0.6), opaque(1.8));
    let r = earth.mean_radius_m();
    keep(geodesic::great_circle_distance_m(lat1, lon1, lat2, lon2, r));
    keep(geodesic::great_circle_initial_bearing_rad(
        lat1, lon1, lat2, lon2,
    ));
    keep(geodesic::great_circle_final_bearing_rad(
        lat1, lon1, lat2, lon2,
    ));
    keep(geodesic::great_circle_destination(
        lat1, lon1, lat2, 1.0e6, r,
    ));
    keep(geodesic::geodesic_inverse(lat1, lon1, lat2, lon2, &earth));
    keep(geodesic::geodesic_direct(lat1, lon1, lat2, 1.0e7, &earth));
}

fn vulcan_gravity() {
    let r = Vector3::new(opaque(4.5e6), -2.1e6, 4.6e6);
    keep(gravity::point_mass_acceleration_mps2(&r, 3.986e14));
    keep(gravity::point_mass_potential_m2ps2(&r, 3.986e14));
    let zonal = opaque(gravity::Zonal::EGM2008);
    keep(zonal.acceleration_mps2(&r));
    keep(zonal.potential_m2ps2(&r));
    let degree = opaque(70);
    for model in [
        gravity::SphericalHarmonics::EGM2008,
        gravity::SphericalHarmonics::EGM96,
    ] {
        let model = opaque(model).truncated(degree);
        keep(model.acceleration_mps2(&r));
        keep(model.potential_m2ps2(&r));
        keep((model.gm_m3ps2(), model.radius_m(), model.degree()));
    }
    let c = opaque([1.0, 0.0, 0.0]);
    keep(gravity::SphericalHarmonics::new(
        3.986e14,
        6.378e6,
        opaque(1),
        &c,
        &c,
    ));
}

fn vulcan_line_of_sight() {
    let earth = opaque(earth::WGS84);
    let p = Vector3::new(opaque(7.0e6), -2.0e6, 3.0e6);
    let q = Vector3::new(opaque(-1.0e6), 6.5e6, 1.0e6);
    let d = Vector3::new(opaque(-0.8), 0.25, -0.3);
    keep(line_of_sight::los_angles_rad(&p));
    keep(line_of_sight::los_rates_radps(&p, &d));
    let sphere = line_of_sight::ray_sphere_crossing(&p, &d, &q, opaque(1.0e6));
    keep((sphere.first_crossing_m(), sphere.first_m()));
    let plane = line_of_sight::ray_plane_crossing(&p, &d, &q, &q);
    keep(plane.distance_m());
    keep(line_of_sight::ray_ellipsoid_crossing(&p, &d, &earth));
    keep(line_of_sight::off_axis_angle_rad(&p, &q, &d));
    keep(line_of_sight::point_in_cone(&p, &q, &d, opaque(0.3)));
    keep(line_of_sight::project_onto_plane(&p, &d, &q));
    keep(line_of_sight::ground_track_point(&p, &earth));
    keep(line_of_sight::ground_track_ecef_m(&p, &earth));
    keep(line_of_sight::horizon_range_m(opaque(1.0e4), 6.371e6));
    keep(line_of_sight::horizon_arc_m(opaque(1.0e4), 6.371e6));
    keep(line_of_sight::earth_clearance(&p, &q, &earth));
}

fn vulcan_sensors() {
    let x = opaque(0.3);
    keep(noise::white_sigma(x, 0.01));
    keep(noise::variance_from_psd(x, 0.01));
    keep(noise::psd_from_variance(x, 0.01));
    keep(noise::random_walk_variance(x, 10.0));
    keep(noise::gauss_markov_driving_psd(x, 100.0));
    keep(noise::gauss_markov_autocorrelation(x, 100.0, 2.0));
    keep(noise::gauss_markov_psd(x, 100.0, 0.1));
    keep(noise::gauss_markov_allan_variance(1.0, 100.0, x));
    keep(noise::white_allan_deviation(x, 10.0));
    keep(noise::random_walk_allan_deviation(x, 10.0));
    keep(RandomWalk::new(x, 0.01).step(x, x));
    keep(GaussMarkov::new(x, 100.0, 0.01).step(x, x));
    let key = random::Key::from_ids(&[opaque(3)]);
    let params: imu_noise::ImuParams<f64> = opaque(imu_noise::TACTICAL).cast();
    let imu = ImuNoise::new(&params, opaque(0.01));
    let gyro_params: imu_noise::AllanParams<f64> = opaque(imu_noise::CONSUMER).gyro.cast();
    let gyro = imu_noise::AxisNoise::new(&gyro_params, 0.01);
    keep(gyro.step(&imu_noise::AxisState::default(), [x, x, x]));
    keep(imu.step(&ImuNoiseState::default(), &ImuDraws::from_key(&key, 5)));
    keep(imu_noise::deg_per_rthr_to_rad_per_rts(x));
    keep(imu_noise::deg_per_hr_to_rad_per_s(x));
    keep(imu_noise::deg_per_hr_per_rthr_to_rad_per_s_per_rts(x));
    keep(imu_noise::mps_per_rthr_to_mps_per_rts(x));
    keep(imu_noise::ug_to_mps2(x));
    keep(imu_noise::ug_per_rthz_to_mps2_per_rthz(x));
}

fn vulcan_mass() {
    let cg = Vector3::new(opaque(0.3), -0.2, 0.5);
    let m = opaque(12.0);
    let parts = [
        MassProperties::point_mass(m, cg),
        MassProperties::diagonal(m, cg, 1.0, 2.0, 2.5),
        MassProperties::from_products(m, cg, [4.0, 5.0, 6.0], [0.1, 0.2, 0.3]),
        MassProperties::solid_sphere(m, 0.5, cg),
        MassProperties::solid_cylinder(m, 0.5, 2.0, cg),
        MassProperties::solid_box(m, [1.0, 2.0, 3.0], cg),
    ];
    let body = opaque(mass::aggregate(&parts)) - parts[0];
    keep(body.inertia_about_point_kgm2(&cg));
    keep(body.in_frame(&atlas::linalg::Matrix3::identity(), &cg));
    keep(body.scaled(m));
    keep(body * m);
    keep(body.principal_axes());
    keep(body.check_physical());
}

fn vulcan_wind() {
    let x = opaque(30.0);
    let v = wind_profile::wind_from_direction_ned_mps(x, 0.5);
    keep(wind_profile::wind_speed_direction(&v));
    keep(wind_profile::linear_shear_mps(x, 10.0, 10.0, 0.01));
    keep(wind_profile::power_law_factor(
        x,
        10.0,
        wind_profile::POWER_LAW_NEUTRAL,
    ));
    keep(wind_profile::log_law_mps(x, 0.5, 0.03, 0.0));
    keep(wind_profile::friction_velocity_mps(x, 10.0, 0.03, 0.0));
    keep(wind_profile::log_law_factor(x, 10.0, 0.03, 0.0));
    let severity = opaque(Severity::Moderate);
    keep(severity.exceedance().probability());
    keep(opaque(Spectrum::VonKarman).high_altitude_scale_m());
    keep(turbulence::exceedance_sigma_mps(
        x * 300.0,
        opaque(Exceedance::OneIn10k),
    ));
    let params = turbulence::mil_spec_params(
        x * 10.0,
        severity.wind_20ft_mps(),
        severity.exceedance(),
        Spectrum::Dryden,
    );
    keep(turbulence::discrete_gust_mps(x, 5.0, 100.0));
    let key = random::Key::from_ids(&[opaque(9)]);
    let dryden_draws = dryden::DrydenDraws::from_key(&key, 3);
    let dryden_state = dryden::DrydenState::stationary(&dryden_draws);
    let (_, gust) = dryden::step(&dryden_state, &params, x, 0.01, &dryden_draws);
    keep(dryden::psd_u(x, 1.0, 300.0));
    keep(dryden::psd_vw(x, 1.0, 300.0));
    let karman_draws = von_karman::VonKarmanDraws::from_key(&key, 3);
    let karman_state = von_karman::VonKarmanState::stationary(&karman_draws);
    keep(von_karman::step(
        &karman_state,
        &params,
        x,
        0.01,
        &karman_draws,
    ));
    keep(von_karman::psd_u(x, 1.0, 300.0));
    keep(von_karman::psd_vw(x, 1.0, 300.0));
    keep(turbulence::gust_rates_step(
        &turbulence::GustRateState::default(),
        &params,
        10.0,
        x,
        0.01,
        &gust,
        0.5,
    ));
}

fn vulcan_rigid_body() {
    let v = Vector3::new(opaque(120.0), 2.0, -3.0);
    let w = Vector3::new(opaque(0.1), -0.2, 0.3);
    let body = MassProperties::from_products(opaque(50.0), w, [4.0, 6.0, 7.5], [0.4, -0.3, 0.6]);
    let state = rigid_body::RigidBodyState {
        r_m: v,
        v_body_mps: v,
        q_ref_from_body: Quaternion::new(opaque(1.0), 0.0, 0.0, 0.0),
        omega_body_radps: w,
    };
    let x = opaque(state.to_vector());
    let state = rigid_body::RigidBodyState::from_vector(&x);
    keep(state.v_ref_mps());
    let rates = rigid_body::MassRates {
        mass_rate_kgps: opaque(-3.0),
        inertia_rate_kgm2ps: body.inertia_kgm2,
        exit_from_cg_m: w,
    };
    let d = rigid_body::derivative(&state, &v, &w, &body);
    keep(rigid_body::RigidBodyDerivative::from_vector(&opaque(
        d.to_vector(),
    )));
    keep(rigid_body::derivative_with_mass_rates(
        &state, &v, &w, &body, &rates,
    ));
    keep(rigid_body::velocity_body_rate_mps2(
        &v,
        &w,
        &v,
        opaque(50.0),
    ));
    keep(rigid_body::angular_acceleration_radps2(
        &w,
        &v,
        &body.inertia_kgm2,
    ));
    keep(rigid_body::moment_about_cg_nm(&v, &w, &v));
    keep(rigid_body::acceleration_ecef_mps2(
        &v,
        &w,
        &v,
        &earth::WGS84,
    ));
}

fn vulcan_point_mass() {
    let r = Vector3::new(opaque(6.7e6), 1.0e5, -2.0e5);
    let v = Vector3::new(opaque(120.0), 2.0, -3.0);
    let s = point_mass::PointMassState { r_m: r, v_mps: v };
    let s = point_mass::PointMassState::from_vector(&opaque(s.to_vector()));
    keep(point_mass::derivative(&s, &v, opaque(50.0)));
    keep(point_mass::load_factor(&v));
    keep(point_mass::velocity_ned_mps(opaque(100.0), 0.1, 0.2));
    keep(point_mass::specific_energy_jpkg(&r, &v, 3.986e14));
    keep(point_mass::specific_energy_flat_jpkg(
        opaque(1_000.0),
        100.0,
    ));
    let (a, b, c) = (opaque(0.1), opaque(0.2), opaque(0.3));
    keep(guided::second_order_response(a, b, c, 4.0, 0.7));
    keep(guided::axis_direction_ned(a, b));
    keep(guided::lift_direction_btt_ned(a, b, c));
    keep(guided::normal_direction_stt_ned(a, b));
    keep(guided::side_direction_stt_ned(a));
    keep(guided::velocity_rate_btt_mps2(c, a, b, 10.0, 9.8, a, b, c));
    keep(guided::velocity_rate_stt_mps2(c, a, b, c, 10.0, 9.8, a, b));
    keep(guided::turn_rates_btt_radps(c, a, b, c, 9.8));
    keep(guided::load_factor_from_lift(a, b));
    keep(guided::bank_for_turn_rad(a, b, 9.8));
}

fn vulcan_systems() {
    let (a, b, c) = (opaque(0.3), opaque(2.0), opaque(0.01));
    let lag = linear_systems::FirstOrder::new(a, b, c);
    keep(lag.step(a, b));
    keep(linear_systems::first_order_step_response(a, b, c));
    let sys = linear_systems::SecondOrder::new(b, a, b, c);
    keep(sys.step(&atlas::linalg::Vector2::new(a, b), c));
    keep(linear_systems::second_order_step_response(b, a, b, c));
    keep(linear_systems::peak_overshoot(a));
    keep(linear_systems::settling_time_s(b, a));
    let m = opaque(SMatrix::<f64, 3, 3>::identity());
    let u = opaque(SMatrix::<f64, 3, 2>::zeros());
    keep(linear_systems::zoh(&m, &u, c));
    keep(linear_systems::zoh_with_halvings(&m, &u, c, opaque(4)));
    keep(linear_systems::tustin(&m, &u, c));
    keep(linear_systems::forward_euler(&m, &u, c));
    keep(linear_systems::backward_euler(&m, &u, c));
    keep(nonlinear_elements::saturate(a, -b, b));
    keep(nonlinear_elements::rate_limit(a, b, b, c));
    keep(nonlinear_elements::deadband(a, c));
    keep(nonlinear_elements::hysteresis(a, b, c));
    keep(nonlinear_elements::smooth_saturate(a, -b, b, b));
    keep(nonlinear_elements::smooth_deadband(a, c, b));
}

fn vulcan_propulsion() {
    let (a, b, c) = (opaque(450.0), opaque(2.0), opaque(0.5));
    keep(propulsion::exhaust_velocity_mps(a));
    keep(propulsion::specific_impulse_s(a, b));
    keep(propulsion::thrust_n(a, b));
    keep(propulsion::mass_flow_kgps(a, b));
    keep(propulsion::burn_time_s(a, b));
    keep(propulsion::delta_v_mps(a, b, c));
    keep(propulsion::propellant_mass_kg(a, b, c));
    keep(propulsion::nozzle_thrust_n(a, b, c, a, b));
    keep(propulsion::thrust_at_pressure_n(a, b, c));
    keep(propulsion::thrust_coefficient(a, b, c));
    keep(propulsion::characteristic_velocity_mps(a, b, c));
    keep(propulsion::electric_thrust_n(a, b, c));
    keep(propulsion::electric_mass_flow_kgps(a, b, c));
    keep(propulsion::electric_exhaust_velocity_mps(a, b, c));
    keep(propulsion::fuel_flow_kgps(a, c));
    keep(propulsion::breguet_range_m(a, c, b, a, b));
    keep(propulsion::breguet_endurance_s(c, b, a, b));
}

/// Vulcan's time: calendar, Julian dates, leap seconds, epochs, Earth
/// rotation.
fn vulcan_time() {
    let (year, month, day) = (opaque(2016_i32), opaque(12_u8), opaque(31_u8));
    let n = opaque(57_753_i64);
    keep(calendar::is_leap_year(year));
    keep(calendar::days_in_month(year, month));
    keep(Weekday::from_days_after_sunday(n));
    keep(opaque(Weekday::Monday).days_from_sunday());
    let Some(date) = Date::new(year, month, day) else {
        return;
    };
    keep((date.year(), date.month(), date.day(), date.mjd()));
    keep(Date::from_mjd(n));
    keep(date.day_of_year());
    keep(Date::from_day_of_year(year, opaque(366_u16)));
    keep(date.weekday());
    keep(leap_seconds::tai_minus_utc_s(date));
    keep(leap_seconds::ends_with_leap_second(date));
    keep(leap_seconds::next_leap_second(date));

    let jd = JulianDate::new(opaque(2_451_545.0), opaque(0.25));
    keep(JulianDate::from_mjd(opaque(51_544.0), opaque(0.5)));
    keep((
        jd.jd(),
        jd.mjd(),
        jd.days_since_j2000(),
        jd.centuries_since_j2000(),
    ));
    keep(julian_date::julian_centuries(opaque(1e8_f64)));
    keep(epoch::tdb_minus_tt_s(opaque(1e8_f64)));

    let t = Time::from_nanos(opaque(1_500_000_000_i64));
    let utc = UtcTime::new(date, opaque(23), opaque(59), opaque(60), opaque(5));
    let e = opaque(Epoch::TAI_J2000);
    keep(Epoch::from_tai_since_j2000(t));
    keep(Epoch::from_tt_since_j2000(t));
    keep(Epoch::from_gps_since_gps_epoch(t));
    keep((
        e.tai_since_j2000(),
        e.tt_since_j2000(),
        e.gps_since_gps_epoch(),
    ));
    let gps = e.gps_week();
    keep(Epoch::from_gps_week(gps));
    keep(GpsWeek::resolve(n, opaque(1_024), t, e));
    keep((gps.weekday(), gps.time_of_day()));
    keep(Epoch::from_tai_jd(jd));
    keep(Epoch::from_tt_jd(jd));
    keep(Epoch::from_gps_jd(jd));
    keep((e.tai_jd(), e.tt_jd(), e.gps_jd(), e.tdb_jd()));
    keep(e.tt_centuries_since_j2000());
    keep(Epoch::from_utc(utc));
    keep(e.to_utc());
    keep(e.tai_minus_utc_s());
    keep(e.utc_jd());
    keep(Epoch::from_utc_jd(jd));
    keep(e.checked_add(t));
    keep(e.since(opaque(Epoch::TAI_J2000)));
    keep(e.secs_since(opaque(Epoch::TAI_J2000)));

    for model in [
        EarthRotation::constant_rate(&earth::WGS84, opaque(0.1)),
        opaque(EarthRotation::Gmst82 { ut1_at_zero: jd }),
    ] {
        keep(model.angle_rad(opaque(100.0_f64)));
    }
}

/// Vulcan's geomagnetic field.
fn vulcan_magnetic() {
    let r = Vector3::new(opaque(4.0e6), opaque(-3.0e6), opaque(3.5e6));
    let lla = Lla {
        lat_rad: opaque(0.7),
        lon_rad: opaque(-1.8),
        alt_m: opaque(400.0),
    };
    keep(opaque(Date::new(2026, 12, 8)).map(|d| d.decimal_year(opaque(0.5))));
    keep(IGRF14.degree());
    for model in [opaque(WMM2025), opaque(IGRF14)] {
        if let Ok(field) = model.coefficients_at(opaque(2026.5)) {
            keep(field.degree());
            keep(field.truncated(opaque(4)).field_ecef_t(&r));
            let b_ned = field.field_ned_t(&lla, &earth::WGS84);
            keep(FieldElements::from_ned(&b_ned));
            keep(field.dipole());
        }
    }
    let dipole = Dipole::new(opaque(3.0e-5), opaque(6.4e6), opaque(1.4), opaque(-1.2));
    keep(dipole.field_ecef_t(&r));
    keep(dipole.field_ned_t(&lla, &earth::WGS84));
    keep(dipole.magnitude_t(&r));
    keep(dipole.magnetic_latitude_rad(&r));
    keep(dipole.surface_intensity_t(opaque(0.3)));
    keep(dipole.inclination_rad(opaque(0.3)));
    keep((
        dipole.equatorial_field_t(),
        dipole.radius_m(),
        dipole.north_pole_ecef(),
    ));
}

/// Vulcan's Earth orientation: the IAU 2006/2000A chain and its pieces.
fn vulcan_earth_orientation() {
    let eop = opaque(EarthOrientationParameters::ZERO);
    let rows = [eop, eop, eop];
    let table = EopTable {
        first_mjd: opaque(57_753),
        rows: opaque(&rows[..]),
    };
    keep(table.at(opaque(57_753.5)));
    keep(eop.validated());
    let Ok(clock) = OrientationClock::new(opaque(Epoch::TAI_J2000), &eop) else {
        return;
    };
    keep((clock.tt_at_zero(), clock.ut1_at_zero()));
    for model in [
        EarthOrientation::ConstantRate,
        EarthOrientation::Gmst82,
        EarthOrientation::Iau2000B,
        EarthOrientation::Iau2006A,
    ] {
        keep(clock.dcm_itrs_from_gcrs(opaque(model), opaque(100.0_f64)));
    }
    let t = opaque(0.1_f64);
    let x = opaque(1e-4_f64);
    keep(earth_orientation::fundamental_arguments_rad(t));
    keep(earth_orientation::cip_xy_2006a_rad(t));
    keep(earth_orientation::cip_xy_2000b_rad(t));
    keep(earth_orientation::cio_locator_rad(t, x, x));
    keep(earth_orientation::tio_locator_rad(t));
    keep(earth_orientation::earth_rotation_angle_rad(
        clock.ut1_at_zero(),
        opaque(100.0_f64),
    ));
    keep(earth_orientation::dcm_cirs_from_gcrs(x, x, x));
    keep(earth_orientation::dcm_itrs_from_tirs(x, x, x));
}

/// Vulcan's Sun and Moon: ephemerides, shadows and third-body pulls.
fn vulcan_solar_system() {
    let t = opaque(7.5e8_f64);
    keep(earth_orientation::dcm_ecliptic_from_gcrs(opaque(0.24_f64)));
    let sun = ephemeris::sun_position_gcrs_m(t);
    let moon = ephemeris::moon_position_gcrs_m(t);
    keep(ephemeris::sun_unit_gcrs(t));
    keep(ephemeris::sun_distance_m(t));
    keep(ephemeris::sun_ra_dec_rad(t));
    keep(ephemeris::moon_distance_m(t));
    let Ok(clock) =
        OrientationClock::new(opaque(Epoch::TAI_J2000), &EarthOrientationParameters::ZERO)
    else {
        return;
    };
    let model = opaque(EarthOrientation::Iau2000B);
    keep(ephemeris::sun_position_itrs_m(
        &clock,
        model,
        opaque(60.0_f64),
    ));
    keep(ephemeris::sun_unit_itrs(&clock, model, opaque(60.0_f64)));
    keep(ephemeris::moon_position_itrs_m(
        &clock,
        model,
        opaque(60.0_f64),
    ));

    let sat = opaque(Vector3::new(-7.0e6_f64, 1.0e5, 0.0));
    let radius = opaque(6.378e6);
    keep(eclipse::shadow_cylindrical(&sat, &sun, radius));
    keep(eclipse::shadow_conical(&sat, &sun, radius, opaque(6.957e8)));
    keep(eclipse::is_in_shadow(&sat, &sun, radius));
    keep(eclipse::is_sunlit(&sat, &sun, radius));
    keep(gravity::third_body_acceleration_mps2(
        &sat,
        &moon,
        opaque(4.9e12),
    ));
}

fn vulcan_orbital() {
    let (a, e, x) = (opaque(7.0e6), opaque(0.1), opaque(1.2));
    let gm = opaque(3.986e14);
    keep(anomaly::eccentric_to_mean(x, e));
    keep(anomaly::mean_to_eccentric(x, e));
    keep(anomaly::eccentric_to_true(x, e));
    keep(anomaly::true_to_eccentric(x, e));
    keep(anomaly::true_to_mean(x, e));
    keep(anomaly::mean_to_true(x, e));
    let state = opaque(InertialState {
        r_m: Vector3::new(a, x, x),
        v_mps: Vector3::new(x, a, x),
    });
    let oe = OrbitalElements::from_state(&state, gm);
    keep(oe);
    keep(oe.to_state(gm));
    let mee = ModifiedEquinoctial::from_state(&state, gm);
    keep(mee.to_state(gm));
    keep(mee.to_classical());
    keep(ModifiedEquinoctial::from_classical(&oe));
    keep(quantities::period_s(a, gm));
    keep(quantities::mean_motion_radps(a, gm));
    keep(quantities::vis_viva_speed_mps(a, a, gm));
    keep(quantities::specific_energy_jpkg(a, gm));
    keep(quantities::escape_speed_mps(a, gm));
    keep(quantities::circular_speed_mps(a, gm));
    keep(quantities::semi_latus_rectum_m(a, e));
    keep(quantities::radius_at_true_anomaly_m(a, e, x));
    keep(transfer::hohmann_delta_v_mps(a, a, gm));
    keep(transfer::hohmann_transfer_time_s(a, a, gm));
    keep(transfer::bielliptic_delta_v_mps(a, a, a, gm));
    keep(transfer::plane_change_delta_v_mps(a, x));
    keep(transfer::combined_maneuver_delta_v_mps(a, a, x));
    keep(propagation::stumpff(x));
    keep(propagation::propagate(&state, x, gm));
    let r2 = opaque(Vector3::new(x, a, x));
    keep(lambert::lambert(
        &state.r_m,
        &r2,
        a,
        gm,
        Direction::Prograde,
        opaque(1),
        Some(Branch::Left),
    ));
}

fn vulcan_oscillators_slosh_rail() {
    let (a, b, c) = (opaque(0.3), opaque(1.5), opaque(0.1));
    let v = opaque(Vector3::new(a, b, c));
    keep(oscillators::oscillator_acceleration(a, b, b, c, a, b));
    keep(oscillators::spring_damper_acceleration(a, b, b, c, a, b));
    keep(oscillators::natural_frequency_radps(b, a));
    keep(oscillators::damping_ratio(b, c, a));
    keep(oscillators::stiffness_npm(b, a));
    keep(oscillators::damping_nspm(c, b, a));
    keep(oscillators::oscillator_period_s(b));
    keep(oscillators::kinetic_energy_j(a, b));
    keep(oscillators::potential_energy_j(a, b, b));
    keep(oscillators::oscillator_energy_j(a, b, b, b));
    keep(oscillators::planar_acceleration_mps2(
        &opaque(atlas::linalg::Vector2::new(a, b)),
        b,
        &opaque(atlas::linalg::Vector2::new(c, a)),
    ));
    keep(oscillators::pendulum_frequency_radps(b, a));
    keep(oscillators::simple_pendulum_acceleration(a, b, b, a, c));
    keep(oscillators::simple_pendulum_period_s(b, a));
    keep(oscillators::pendulum_period_s(b, a, c));
    keep(oscillators::spherical_pendulum_acceleration(
        &v, &v, b, &v, c,
    ));
    keep(oscillators::spherical_pendulum_position_m(a, b, c));
    keep(oscillators::spherical_pendulum_energy_j(a, b, c, a, b, c));
    keep(slosh::pendulum_slosh_acceleration(a, b, b, c, &v));
    keep(slosh::pendulum_slosh_position_m(a, b));
    keep(slosh::pendulum_slosh_force_n(a, b, c, a, b, &v));
    keep(slosh::spring_slosh_acceleration_mps2(&v, &v, &v, &v, b, &v));
    keep(slosh::spring_slosh_force_n(&v, &v, &v, &v));
    keep(slosh::cylinder_slosh_frequency_radps(b, a, c));
    keep(slosh::cylinder_slosh_mass_fraction(b, a));
    keep(slosh::slosh_pendulum_length_m(b, a));
    keep(rail_launch::rail_direction_ned(a, b));
    keep(rail_launch::rail_q_ned_from_body(a, b));
    keep(rail_launch::rail_acceleration_mps2(a, &v, b, c, a, c));
    keep(rail_launch::rail_reaction_force_body_n(&v, b, c, a));
    keep(rail_launch::on_rail(a, b));
    keep(rail_launch::rail_position_m(a, &v, &v));
    keep(rail_launch::rail_velocity_mps(a, &v));
}

#[unsafe(no_mangle)]
extern "C" fn _start() -> ! {
    square::<1>();
    square::<2>();
    square::<3>();
    square::<4>();
    square::<5>();
    square::<6>();
    square::<7>();
    square::<8>();
    square::<9>();
    square::<12>();
    rectangular::<3, 2>();
    rectangular::<2, 3>();
    rectangular::<6, 3>();
    attitude();
    sampling_and_logic();
    tables();
    time();
    vulcan_base();
    vulcan_atmosphere();
    vulcan_coordinates();
    vulcan_frames();
    vulcan_geodesic();
    vulcan_line_of_sight();
    vulcan_gravity();
    vulcan_sensors();
    vulcan_mass();
    vulcan_wind();
    vulcan_rigid_body();
    vulcan_point_mass();
    vulcan_systems();
    vulcan_propulsion();
    vulcan_time();
    vulcan_magnetic();
    vulcan_earth_orientation();
    vulcan_solar_system();
    vulcan_orbital();
    vulcan_oscillators_slosh_rail();
    loop {}
}
