//! Counter-based random numbers: the generator against published
//! known-answer vectors and `NumPy`, the key derivation pinned, and the
//! samplers' distributions by chi-square and moment tests on a fixed key,
//! so the tests are deterministic.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::suspicious_operation_groupings,
    reason = "statistics over draw counts and bins"
)]

use atlas::linalg::{Matrix3, SMatrix, Vector3};
use atlas::random::{
    Key, correlated_gaussian, gaussian, normal, normal_with, philox4x64, random_u64, uniform,
    uniform_in, uniform_int,
};

/// Random123's `kat_vectors` for `philox4x64_10`.
#[test]
fn philox_matches_random123() {
    let cases: [([u64; 4], [u64; 2], [u64; 4]); 3] = [
        (
            [0; 4],
            [0; 2],
            [
                0x1655_4d9e_ca36_314c,
                0xdb20_fe9d_672d_0fdc,
                0xd7e7_72ce_e186_176b,
                0x7e68_b68a_ec7b_a23b,
            ],
        ),
        (
            [u64::MAX; 4],
            [u64::MAX; 2],
            [
                0x87b0_92c3_013f_e90b,
                0x438c_3c67_be8d_0224,
                0x9cc7_d7c6_9cd7_77b6,
                0xa09c_aebf_594f_0ba0,
            ],
        ),
        (
            [
                0x243f_6a88_85a3_08d3,
                0x1319_8a2e_0370_7344,
                0xa409_3822_299f_31d0,
                0x082e_fa98_ec4e_6c89,
            ],
            [0x4528_21e6_38d0_1377, 0xbe54_66cf_34e9_0c6c],
            [
                0xa528_f454_03e6_1d95,
                0x38c7_2dbd_566e_9788,
                0xa5a1_610e_72fd_18b5,
                0x57bd_43b5_e52b_7fe6,
            ],
        ),
    ];
    for (counter, key, expected) in cases {
        assert_eq!(philox4x64(counter, key), expected);
    }
}

/// `NumPy` 2.5's `np.random.Philox(key=..., counter=...).random_raw(4)`,
/// which increments the counter before its first block.
#[test]
fn philox_matches_numpy() {
    assert_eq!(
        philox4x64([1, 0, 0, 0], [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]),
        [
            0x2d2e_7c09_c193_c5fa,
            0xd56c_6aa2_d11f_06aa,
            0x184f_cdf7_f547_4a23,
            0x3678_32d0_8700_8054
        ]
    );
    assert_eq!(
        philox4x64([1001, 5, 0, 0], [42, 7]),
        [
            0xfb35_626f_7a7b_140c,
            0xdf50_1639_d5f3_71b9,
            0xdaf5_52bb_c4f5_b1c4,
            0x9bc4_d393_4a2f_9215
        ]
    );
}

/// 64-bit FNV-1a's published test vectors.
#[test]
fn names_hash_by_fnv_1a() {
    assert_eq!(Key::id(""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(Key::id("a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(Key::id("foobar"), 0x8594_4171_f739_67e8);
}

#[test]
fn keys_depend_on_every_id_and_their_order() {
    let keys = [
        Key::from_ids(&[]),
        Key::from_ids(&[0]),
        Key::from_ids(&[1, 2]),
        Key::from_ids(&[2, 1]),
        Key::from_ids(&[1, 2, 0]),
        Key::from_ids(&[1, 3]),
    ];
    for (i, a) in keys.iter().enumerate() {
        for b in &keys[i + 1..] {
            assert_ne!(a, b);
        }
    }
    assert_eq!(Key::from_ids(&[]), Key([0, 0]));
    // Pinned, and the same from a Python transcription of the documented
    // derivation, so a change to it cannot pass unnoticed.
    assert_eq!(
        Key::from_ids(&[2026, 7, Key::id("imu"), Key::id("gyro_bias")]),
        Key(PINNED_KEY)
    );
}

const PINNED_KEY: [u64; 2] = [15_010_583_395_697_845_200, 11_997_865_243_939_535_971];

fn key() -> Key {
    Key::from_ids(&[1, 2, 3])
}

/// The words of a block come out in order, four draws per block.
#[test]
fn draws_walk_the_blocks() {
    let k = key();
    let block = philox4x64([1, 0, 0, 0], k.0);
    for lane in 0..4 {
        assert_eq!(random_u64(&k, 4 + lane), block[lane as usize]);
    }
}

/// Chi-square over 100 equal bins of a million draws, against the 0.1%
/// critical value for 99 degrees of freedom, 148.23.
#[test]
fn uniform_is_uniform() {
    let k = key();
    let n = 1_000_000_u64;
    let mut bins = [0_u32; 100];
    let (mut sum, mut sum2) = (0.0, 0.0);
    for i in 0..n {
        let u = uniform(&k, i);
        assert!((0.0..1.0).contains(&u));
        bins[(u * 100.0) as usize] += 1;
        sum += u;
        sum2 += u * u;
    }
    let expected = n as f64 / 100.0;
    let chi2: f64 = bins
        .iter()
        .map(|&b| (f64::from(b) - expected).powi(2) / expected)
        .sum();
    assert!(chi2 < 148.23, "chi-square {chi2}");
    let mean = sum / n as f64;
    assert!(
        (mean - 0.5).abs() < 5.0 * (1.0 / 12.0_f64 / n as f64).sqrt(),
        "mean {mean}"
    );
    assert!((sum2 / n as f64 - mean * mean - 1.0 / 12.0).abs() < 1e-3);
    // The extremes of the scale are reachable in principle: 0 exactly, and
    // 1 - 2⁻⁵³ at most.
    assert!(uniform_in(&k, 0, -3.0, 5.0) >= -3.0);
}

/// Moments to the fourth and tail probabilities of a million normal draws,
/// each within five standard errors.
#[test]
fn normal_is_standard_normal() {
    let k = key();
    let n = 1_000_000_u64;
    let nf = n as f64;
    let (mut m1, mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0, 0.0);
    let mut tails = [0_u32; 3];
    for i in 0..n {
        let z = normal(&k, i);
        m1 += z;
        m2 += z * z;
        m3 += z * z * z;
        m4 += z * z * z * z;
        for (t, count) in tails.iter_mut().enumerate() {
            if z.abs() > (t + 1) as f64 {
                *count += 1;
            }
        }
    }
    let se = |variance: f64| 5.0 * (variance / nf).sqrt();
    assert!((m1 / nf).abs() < se(1.0), "mean");
    assert!((m2 / nf - 1.0).abs() < se(2.0), "variance");
    assert!((m3 / nf).abs() < se(15.0), "skew");
    assert!((m4 / nf - 3.0).abs() < se(96.0), "kurtosis");
    // P(|z| > 1, 2, 3) for the standard normal.
    for (count, p) in tails
        .iter()
        .zip([0.317_310_507_9, 0.045_500_263_9, 0.002_699_796_1])
    {
        let observed = f64::from(*count) / nf;
        assert!(
            (observed - p).abs() < se(p * (1.0 - p)),
            "tail {observed} vs {p}"
        );
    }
    assert_eq!(
        normal_with(&k, 9, 2.0, 0.5).to_bits(),
        (2.0 + 0.5 * normal(&k, 9)).to_bits()
    );
}

/// Uniform and normal draws of one key, and draws of different keys, are
/// uncorrelated.
#[test]
fn streams_are_independent() {
    let n = 200_000_u64;
    let correlation = |a: &dyn Fn(u64) -> f64, b: &dyn Fn(u64) -> f64| {
        let (mut sa, mut sb, mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let (x, y) = (a(i), b(i));
            sa += x;
            sb += y;
            sab += x * y;
            saa += x * x;
            sbb += y * y;
        }
        let nf = n as f64;
        let cov = sab / nf - sa * sb / (nf * nf);
        cov / ((saa / nf - (sa / nf).powi(2)) * (sbb / nf - (sb / nf).powi(2))).sqrt()
    };
    let (k1, k2) = (key(), Key::from_ids(&[1, 2, 4]));
    let bound = 5.0 / (n as f64).sqrt();
    assert!(correlation(&|i| uniform(&k1, i), &|i| normal(&k1, i)).abs() < bound);
    assert!(correlation(&|i| normal(&k1, i), &|i| normal(&k2, i)).abs() < bound);
    // The two halves of a Box–Muller pair.
    assert!(correlation(&|i| normal(&k1, 2 * i), &|i| normal(&k1, 2 * i + 1)).abs() < bound);
}

#[test]
fn integers_cover_their_range() {
    let k = key();
    let mut seen = [0_u32; 7];
    for i in 0..70_000 {
        let v = uniform_int(&k, i, -3, 3);
        assert!((-3..=3).contains(&v));
        seen[(v + 3) as usize] += 1;
    }
    assert!(
        seen.iter().all(|&c| (9_500..10_500).contains(&c)),
        "{seen:?}"
    );
    // The whole i64 range, and a single value.
    let _ = uniform_int(&k, 1, i64::MIN, i64::MAX);
    assert_eq!(uniform_int(&k, 2, 5, 5), 5);
    // Swapped bounds draw from the same range as ordered ones.
    for i in 0..1_000 {
        assert_eq!(uniform_int(&k, i, 3, -3), uniform_int(&k, i, -3, 3));
    }
}

/// The sample covariance of correlated draws approaches `L Lᵀ`.
#[test]
fn correlated_draws_have_the_covariance() {
    let k = key();
    #[rustfmt::skip]
    let l = Matrix3::new(
        2.0, 0.0, 0.0,
        0.6, 1.0, 0.0,
        -0.4, 0.3, 0.5,
    );
    let n = 200_000_u64;
    let mut cov = SMatrix::<f64, 3, 3>::zeros();
    let mut mean = Vector3::zeros();
    for i in 0..n {
        let x = correlated_gaussian(&k, i, &l);
        mean += x;
        cov += x * x.transpose();
    }
    let nf = n as f64;
    mean /= nf;
    cov = cov / nf - mean * mean.transpose();
    assert!(mean.amax() < 0.02, "{mean}");
    assert!((cov - l * l.transpose()).amax() < 0.03, "{cov}");
    // Element j of draw i is the scalar normal at 3i + j.
    assert_eq!(gaussian::<3>(&k, 5)[2].to_bits(), normal(&k, 17).to_bits());
}
