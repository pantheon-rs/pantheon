//! Counter-based random numbers: every draw is a pure function of a key
//! and an index, so a run replays bit for bit on any target.
//!
//! The generator is Philox4x64-10 (J. K. Salmon, M. A. Moraes, R. O. Dror
//! and D. E. Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC11,
//! 2011): ten rounds of a keyed bijection on a 256-bit counter. There is no
//! state to carry or advance. A [`Key`] names the stream, derived from
//! the ids of whatever owns it (campaign, run, component, parameter), and
//! the index names the draw within it; adding a stream or skipping draws
//! changes no other draw.
//!
//! Floating-point draws use only `libm` operations (`ln`, `sqrt`, `sin`,
//! `cos`), so host and flight target give the same bits; the `arm-golden`
//! check holds them on a Cortex-M4F. That bit-exactness is why the draws
//! are `f64` rather than generic over [`Float`]: a dispersion is a number
//! chosen before a run, never a traced expression.
//!
//! ```
//! use atlas::random::{Key, normal, uniform};
//!
//! // The stream for one parameter of one component in run 7.
//! let key = Key::from_ids(&[2026, 7, Key::id("imu"), Key::id("gyro_bias")]);
//! let u = uniform(&key, 0);
//! assert!((0.0..1.0).contains(&u));
//! // The same key and index give the same draw, every time, everywhere.
//! assert_eq!(normal(&key, 41).to_bits(), normal(&key, 41).to_bits());
//! ```

use crate::Float;
use crate::linalg::{SMatrix, SVector};

/// Philox4x64's round multipliers.
const MULTIPLIERS: [u64; 2] = [0xD2E7_470E_E14C_6C93, 0xCA5A_8263_9512_1157];
/// Philox4x64's key schedule increments (the golden ratio and `√3 - 1`).
const WEYL: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xBB67_AE85_84CA_A73B];

/// The Philox4x64-10 block function: `counter` encrypted under `key`.
///
/// Each round multiplies two words by the multipliers into 128-bit
/// products and mixes their halves with the other two words and the key;
/// the key is bumped by the Weyl increments between rounds. Bit-exact with
/// Random123's `philox4x64_10` and `NumPy`'s `Philox`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "splitting a 128-bit product into its halves"
)]
pub fn philox4x64(counter: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    let mut c = counter;
    let mut k = key;
    for round in 0..10 {
        let p0 = u128::from(MULTIPLIERS[0]) * u128::from(c[0]);
        let p1 = u128::from(MULTIPLIERS[1]) * u128::from(c[2]);
        let (hi0, lo0) = ((p0 >> 64) as u64, p0 as u64);
        let (hi1, lo1) = ((p1 >> 64) as u64, p1 as u64);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
        if round < 9 {
            k = [k[0].wrapping_add(WEYL[0]), k[1].wrapping_add(WEYL[1])];
        }
    }
    c
}

/// The key of a random stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key(pub [u64; 2]);

impl Key {
    /// The key for a tuple of ids, such as campaign, run index, component
    /// and parameter.
    ///
    /// The ids are absorbed one at a time through the generator itself:
    /// starting from the zero key, each id `i` at position `n` of `len`
    /// replaces the key with the first two words of
    /// `philox4x64([i, n, len, 0x6b6579], key)`. So order matters,
    /// `[1, 2]` and `[1, 2, 0]` differ, and the result depends on nothing
    /// but the ids.
    pub fn from_ids(ids: &[u64]) -> Self {
        let mut key = [0, 0];
        let len = ids.len() as u64;
        for (n, &id) in (0_u64..).zip(ids) {
            let [a, b, _, _] = philox4x64([id, n, len, 0x6b_6579], key);
            key = [a, b];
        }
        Self(key)
    }

    /// A 64-bit id for a name, by 64-bit FNV-1a over its UTF-8 bytes: a
    /// fixed, documented hash, unlike `std::hash`.
    pub fn id(name: &str) -> u64 {
        name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
    }
}

/// Which family of draws a counter belongs to, so the uniform and normal
/// draws of one key never share bits.
const UNIFORM_DOMAIN: u64 = 0;
const NORMAL_DOMAIN: u64 = 1;

/// Word `index mod 4` of the block `index / 4` in `domain`.
fn word(key: &Key, domain: u64, index: u64) -> u64 {
    let block = philox4x64([index / 4, domain, 0, 0], key.0);
    let lane = (index % 4) as usize;
    // `lane < 4` always; `get` keeps the path free of an index panic.
    block.get(lane).copied().unwrap_or(0)
}

/// Draw `index` of stream `key` as 64 random bits.
pub fn random_u64(key: &Key, index: u64) -> u64 {
    word(key, UNIFORM_DOMAIN, index)
}

/// `2⁻⁵³`, the spacing of [`uniform`]'s values.
const UNIT_STEP: f64 = 1.0 / 9_007_199_254_740_992.0;

/// `bits`' top 53 bits as a float in `[0, 1)`, a multiple of `2⁻⁵³`.
#[allow(clippy::cast_precision_loss, reason = "53 bits convert to f64 exactly")]
fn unit(bits: u64) -> f64 {
    (bits >> 11) as f64 * UNIT_STEP
}

/// Draw `index` of stream `key`, uniform on `[0, 1)`: the top 53 bits of
/// [`random_u64`] over `2⁵³`, so every value is a multiple of `2⁻⁵³`.
pub fn uniform(key: &Key, index: u64) -> f64 {
    unit(random_u64(key, index))
}

/// Draw `index` of stream `key`, uniform between `low` and `high`:
/// `low + (high - low) · u` for `u` from [`uniform`].
///
/// For `low < high` the exact value lies in `[low, high)`, but the rounded
/// one can equal `high` when the interval is narrow next to the size of its
/// bounds. Swapped bounds draw from `(high, low]`, and a NaN bound gives
/// NaN, as the formula does.
pub fn uniform_in(key: &Key, index: u64, low: f64, high: f64) -> f64 {
    low + (high - low) * uniform(key, index)
}

/// Draw `index` of stream `key`, an integer uniform on the closed range
/// between `low` and `high`; the order of the bounds does not matter.
///
/// It is the smaller bound plus the high word of
/// `random_u64 · (|high - low| + 1)`, Lemire's multiply-shift without the
/// rejection step, so it stays one draw per index; its bias is below
/// `(|high - low| + 1) / 2⁶⁴`.
pub fn uniform_int(key: &Key, index: u64, low: i64, high: i64) -> i64 {
    let start = low.min(high);
    let span = u128::from(high.abs_diff(low)) + 1;
    let offset = (u128::from(random_u64(key, index)) * span) >> 64;
    start.wrapping_add(offset as i64)
}

/// Draw `index` of stream `key`, standard normal.
///
/// Box–Muller on the uniform pair of draw pair `index / 2` (in a domain
/// apart from [`uniform`]'s): `sqrt(-2 ln(1 - u₁)) cos(2π u₂)` for even
/// `index` and `sin` for odd, so both halves of each pair are used. Only
/// `libm` operations, so every target gives the same bits.
pub fn normal(key: &Key, index: u64) -> f64 {
    let pair = index / 2;
    let u1 = unit(word(key, NORMAL_DOMAIN, 2 * pair));
    let u2 = unit(word(key, NORMAL_DOMAIN, 2 * pair + 1));
    // 1 - u₁ is in (0, 1], so the logarithm is finite.
    let radius = Float::sqrt(-2.0 * Float::ln(1.0 - u1));
    let angle = core::f64::consts::TAU * u2;
    if index.is_multiple_of(2) {
        radius * Float::cos(angle)
    } else {
        radius * Float::sin(angle)
    }
}

/// Draw `index` of stream `key`, normal with mean `mean` and standard
/// deviation `std_dev`.
pub fn normal_with(key: &Key, index: u64, mean: f64, std_dev: f64) -> f64 {
    mean + std_dev * normal(key, index)
}

/// Draw `index` of stream `key`, a vector of `N` independent standard
/// normals: element `j` is [`normal`] at `N · index + j`.
///
/// The normal index wraps modulo `2⁶⁴`, so indices up to `2⁶⁴ / N` give
/// disjoint draws; past that, vectors reuse earlier normals.
pub fn gaussian<const N: usize>(key: &Key, index: u64) -> SVector<f64, N> {
    let base = index.wrapping_mul(N as u64);
    SVector::<f64, N>::from_fn(|j, _| normal(key, base.wrapping_add(j as u64)))
}

/// Draw `index` of stream `key`, a zero-mean normal vector with covariance
/// `L Lᵀ`, for the lower Cholesky factor `cholesky_lower`: `L z` with `z`
/// from [`gaussian`].
pub fn correlated_gaussian<const N: usize>(
    key: &Key,
    index: u64,
    cholesky_lower: &SMatrix<f64, N, N>,
) -> SVector<f64, N> {
    cholesky_lower * gaussian::<N>(key, index)
}
