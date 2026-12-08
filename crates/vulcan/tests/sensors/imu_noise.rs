use atlas::random::{Key, gaussian};
use mercury::model;
use mercury::testing::{Options, assert_differentiable};
use vulcan::imu_noise::{
    AllanParams, AxisNoise, AxisState, CONSUMER, FLICKER_ALLAN_FLOOR, INDUSTRIAL, ImuDraws,
    ImuNoise, ImuNoiseState, ImuParams, NAVIGATION, TACTICAL,
    deg_per_hr_per_rthr_to_rad_per_s_per_rts, deg_per_hr_to_rad_per_s, deg_per_rthr_to_rad_per_rts,
    mps_per_rthr_to_mps_per_rts, ug_per_rthz_to_mps2_per_rthz, ug_to_mps2,
};
use vulcan::noise::{GAUSS_MARKOV_ALLAN_PEAK, white_sigma};

use crate::allan::overlapping_adev;

const GRADES: [ImuParams<f64>; 4] = [CONSUMER, INDUSTRIAL, TACTICAL, NAVIGATION];

#[test]
fn the_flicker_floor_is_root_two_ln_two_over_pi() {
    let floor = (2.0 * core::f64::consts::LN_2 / core::f64::consts::PI).sqrt();
    assert!((FLICKER_ALLAN_FLOOR - floor).abs() < 1e-16);
}

#[test]
fn grades_improve_in_order_on_every_coefficient() {
    for pair in GRADES.windows(2) {
        let (worse, better) = (&pair[0], &pair[1]);
        for (w, b) in [(worse.gyro, better.gyro), (worse.accel, better.accel)] {
            assert!(b.white_density < w.white_density);
            assert!(b.bias_instability < w.bias_instability);
            assert!(b.rate_random_walk < w.rate_random_walk);
            assert!(b.bias_correlation_s > w.bias_correlation_s);
        }
    }
}

#[test]
fn presets_match_their_datasheet_figures() {
    // Each preset's rustdoc quotes it in datasheet units; within 3 %.
    let close = |si: f64, datasheet: f64| {
        assert!((si / datasheet - 1.0).abs() < 0.03, "{si} vs {datasheet}");
    };
    let cases = [
        (CONSUMER, 0.3, 10.0, 0.18, 50.0),
        (INDUSTRIAL, 0.1, 1.0, 0.06, 10.0),
        (TACTICAL, 0.01, 0.1, 0.018, 3.0),
        (NAVIGATION, 0.001, 0.01, 0.003, 1.0),
    ];
    for (grade, arw, gyro_bias, vrw, accel_bias_ug) in cases {
        close(grade.gyro.white_density, deg_per_rthr_to_rad_per_rts(arw));
        close(
            grade.gyro.bias_instability,
            deg_per_hr_to_rad_per_s(gyro_bias),
        );
        close(grade.accel.white_density, mps_per_rthr_to_mps_per_rts(vrw));
        close(grade.accel.bias_instability, ug_to_mps2(accel_bias_ug));
    }
}

#[test]
fn converts_datasheet_units() {
    let deg = core::f64::consts::PI / 180.0;
    assert!((deg_per_rthr_to_rad_per_rts(60.0) - deg).abs() < 1e-17);
    assert!((deg_per_hr_to_rad_per_s(3_600.0) - deg).abs() < 1e-17);
    assert!((deg_per_hr_per_rthr_to_rad_per_s_per_rts(216_000.0) - deg).abs() < 1e-17);
    assert!((mps_per_rthr_to_mps_per_rts(60.0) - 1.0).abs() < 1e-16);
    assert!((ug_to_mps2(1e6) - 9.806_65).abs() < 1e-14);
    assert_eq!(
        ug_per_rthz_to_mps2_per_rthz(25.0).to_bits(),
        ug_to_mps2(25.0).to_bits()
    );
}

#[test]
fn ports_the_cpp_vulcan_axis_cases() {
    let params = CONSUMER.gyro;
    let dt = 0.01;
    let axis = AxisNoise::new(&params, dt);
    assert!((axis.white_sigma - params.white_density / dt.sqrt()).abs() < 1e-15);
    assert!(axis.bias.phi > 0.0 && axis.bias.phi < 1.0 && axis.bias.gain > 0.0);
    assert!(axis.rate_walk.gain > 0.0);
    // A zero state with zero draws stays at zero.
    let (state, error) = axis.step(&AxisState::default(), [0.0; 3]);
    assert_eq!((state, error), (AxisState::default(), 0.0));
    // Each draw reaches its own term.
    let (state, error) = axis.step(&AxisState::default(), [1.0, 0.0, 0.0]);
    assert_eq!((state, error), (AxisState::default(), axis.white_sigma));
    let (state, _) = axis.step(&AxisState::default(), [0.0, 1.0, 0.0]);
    assert_eq!(state.bias.to_bits(), axis.bias.gain.to_bits());
    let (state, _) = axis.step(&AxisState::default(), [0.0, 0.0, 1.0]);
    assert_eq!(state.rate_walk.to_bits(), axis.rate_walk.gain.to_bits());
}

#[test]
fn bias_instability_has_its_allan_floor_at_0_664_b() {
    // Bias instability alone: the Allan deviation peaks at 0.664 B, near
    // 1.89 times the correlation time.
    let params = AllanParams {
        white_density: 0.0,
        bias_instability: 1.0,
        rate_random_walk: 0.0,
        bias_correlation_s: 1.0,
    };
    let dt = 0.01;
    let axis = AxisNoise::new(&params, dt);
    let key = Key::from_ids(&[4, Key::id("bias instability")]);
    // A stationary start.
    let sigma = axis.bias_sigma;
    assert!((sigma - FLICKER_ALLAN_FLOOR / GAUSS_MARKOV_ALLAN_PEAK).abs() < 1e-15);
    let mut state = AxisState {
        bias: sigma * gaussian::<1>(&key, u64::MAX)[0],
        rate_walk: 0.0,
    };
    let rate: Vec<f64> = (0..400_000)
        .map(|k| {
            let w = gaussian::<3>(&key, k);
            let (next, error) = axis.step(&state, [w[0], w[1], w[2]]);
            state = next;
            error
        })
        .collect();
    let peak = overlapping_adev(&rate, dt, 189);
    assert!((peak / FLICKER_ALLAN_FLOOR - 1.0).abs() < 0.05, "{peak}");
}

#[test]
fn imu_axes_draw_independently_and_add_their_terms() {
    let dt = 0.005;
    let imu = ImuNoise::new(&TACTICAL, dt);
    let key = Key::from_ids(&[5, Key::id("imu")]);
    let draws = ImuDraws::from_key(&key, 7);
    let z = gaussian::<18>(&key, 7);
    assert_eq!(
        draws.gyro[1].map(f64::to_bits),
        [z[3], z[4], z[5]].map(f64::to_bits)
    );
    assert_eq!(
        draws.accel[2].map(f64::to_bits),
        [z[15], z[16], z[17]].map(f64::to_bits)
    );
    let (state, sample) = imu.step(&ImuNoiseState::default(), &draws);
    for i in 0..3 {
        let (gyro, g) = imu.gyro.step(&AxisState::default(), draws.gyro[i]);
        let (accel, a) = imu.accel.step(&AxisState::default(), draws.accel[i]);
        assert_eq!((state.gyro[i], sample.gyro_radps[i]), (gyro, g));
        assert_eq!((state.accel[i], sample.accel_mps2[i]), (accel, a));
    }
    // Unlike the C++ step_simple, the three axes are not one draw.
    assert!((sample.gyro_radps[0] - sample.gyro_radps[1]).abs() > 1e-9);
    assert!((sample.gyro_radps[1] - sample.gyro_radps[2]).abs() > 1e-9);
}

#[test]
fn imu_white_noise_has_the_preset_sample_sigma() {
    let dt = 0.01;
    let imu = ImuNoise::new(&INDUSTRIAL, dt);
    let key = Key::from_ids(&[6, Key::id("imu")]);
    let mut state = ImuNoiseState::default();
    let n: u32 = 20_000;
    let mut sum2 = [0.0; 2];
    for k in 0..n {
        let (next, sample) = imu.step(&state, &ImuDraws::from_key(&key, u64::from(k)));
        state = next;
        sum2[0] += sample.gyro_radps[0].powi(2);
        sum2[1] += sample.accel_mps2[0].powi(2);
    }
    // Over 200 s the slow terms are well below the white noise.
    let gyro = (sum2[0] / f64::from(n)).sqrt();
    let accel = (sum2[1] / f64::from(n)).sqrt();
    let expected_gyro = white_sigma(INDUSTRIAL.gyro.white_density, dt);
    let expected_accel = white_sigma(INDUSTRIAL.accel.white_density, dt);
    assert!(
        (gyro / expected_gyro - 1.0).abs() < 0.03,
        "{gyro} vs {expected_gyro}"
    );
    assert!(
        (accel / expected_accel - 1.0).abs() < 0.03,
        "{accel} vs {expected_accel}"
    );
}

#[test]
fn traces_with_derivatives() {
    let m = model!(|x| {
        let params = AllanParams {
            white_density: x[0],
            bias_instability: x[1],
            rate_random_walk: x[2],
            bias_correlation_s: x[3],
        };
        let imu = ImuNoise::new(
            &ImuParams {
                gyro: params,
                accel: params,
            },
            x[4],
        );
        let state = ImuNoiseState {
            gyro: [AxisState {
                bias: x[5],
                rate_walk: x[6],
            }; 3],
            accel: [AxisState {
                bias: x[6],
                rate_walk: x[5],
            }; 3],
        };
        let draws = ImuDraws {
            gyro: [[x[7], x[8], x[9]], [x[8], x[9], x[7]], [x[9], x[7], x[8]]],
            accel: [[x[9], x[8], x[7]]; 3],
        };
        let (next, sample) = imu.step(&state, &draws);
        vec![
            sample.gyro_radps[0],
            sample.gyro_radps[2],
            sample.accel_mps2[1],
            next.gyro[1].bias,
            next.accel[0].rate_walk,
            deg_per_rthr_to_rad_per_rts(x[0]),
            deg_per_hr_to_rad_per_s(x[0]),
            deg_per_hr_per_rthr_to_rad_per_s_per_rts(x[0]),
            mps_per_rthr_to_mps_per_rts(x[0]),
            ug_to_mps2(x[0]),
            ug_per_rthz_to_mps2_per_rthz(x[0]),
        ]
    });
    let points: [&[f64]; 2] = [
        &[0.1, 0.2, 0.01, 100.0, 0.01, 0.05, -0.02, 0.3, -1.1, 2.0],
        &[2.0, 0.5, 0.3, 5.0, 0.1, -0.4, 0.2, -0.7, 0.9, 0.1],
    ];
    assert_differentiable(&m, &points, &Options::default());
}

#[test]
fn casts_presets_to_any_float() {
    let cast: ImuParams<f64> = NAVIGATION.cast();
    assert_eq!(cast, NAVIGATION);
    assert_eq!(CONSUMER.gyro.cast::<f64>(), CONSUMER.gyro);
}
