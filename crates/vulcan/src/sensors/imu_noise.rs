//! IMU noise from Allan-variance parameters: white noise, bias instability
//! and rate random walk on each axis of a gyro triad and an accelerometer
//! triad.
//!
//! A datasheet gives each sensor's three Allan-plot coefficients
//! ([`AllanParams`]); [`ImuNoise::new`] discretizes them for a step, and
//! [`ImuNoise::step`] advances the state by one step from 18 unit normal
//! draws ([`ImuDraws`]), returning the error to add to the true rates and
//! specific forces. The draws come from the caller, so a run is a function
//! of its seed; [`ImuDraws::from_key`] takes them from an
//! [`atlas::random`] stream.
//!
//! ```
//! use atlas::random::Key;
//! use vulcan::imu_noise::{ImuDraws, ImuNoise, ImuNoiseState, TACTICAL};
//!
//! // A tactical-grade IMU sampled at 100 Hz.
//! let imu = ImuNoise::new(&TACTICAL, 0.01);
//! let key = Key::from_ids(&[42, Key::id("imu")]);
//! let mut state = ImuNoiseState::default();
//! for k in 0..100 {
//!     let (next, sample) = imu.step(&state, &ImuDraws::from_key(&key, k));
//!     state = next;
//!     // White noise of 2.9e-6 rad/√s is 2.9e-5 rad/s per sample at 100 Hz.
//!     assert!(sample.gyro_radps.norm() < 1e-3);
//! }
//! ```
//!
//! Bias instability `B` is the flat floor of the Allan deviation, which
//! IEEE Std 952-1997, C.2, puts at `√(2 ln 2 / π) B ≈ 0.664 B` for flicker
//! noise. Flicker noise has no finite-state model, so each axis carries a
//! first-order Gauss-Markov process whose Allan peak matches that floor:
//! its standard deviation is `B · 0.664 / 0.617`
//! ([`FLICKER_ALLAN_FLOOR`] over [`GAUSS_MARKOV_ALLAN_PEAK`]) with the
//! correlation time from the parameters.

use atlas::Float;
use atlas::linalg::Vector3;
use atlas::random::{Key, gaussian};

use crate::constants::physics::G0_MPS2;
use crate::noise::{GAUSS_MARKOV_ALLAN_PEAK, GaussMarkov, RandomWalk, white_sigma};

/// The Allan-variance floor of flicker (bias-instability) noise of
/// coefficient `B`, as a fraction of `B`: `√(2 ln 2 / π)` (IEEE Std
/// 952-1997, C.2).
pub const FLICKER_ALLAN_FLOOR: f64 = 0.664_282_470_267_960_1;

/// The noise of one sensor axis, as the three coefficients of its Allan
/// deviation plot (IEEE Std 952-1997, Annex C), in SI units.
///
/// For a gyro the measured quantity is a rate in rad/s; for an
/// accelerometer, a specific force in m/s².
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllanParams<T> {
    /// White noise density `N`: angle random walk in rad/√s, or velocity
    /// random walk in m/s/√s. The Allan deviation at `τ = 1 s`.
    pub white_density: T,
    /// Bias instability `B`, in rad/s or m/s²: the floor of the Allan
    /// deviation is about `0.664 B`.
    pub bias_instability: T,
    /// Rate random walk `K`, in rad/s/√s or m/s²/√s. The Allan deviation
    /// at `τ = 3 s` of the `+1/2` slope.
    pub rate_random_walk: T,
    /// Correlation time of the Gauss-Markov process that stands in for the
    /// bias instability, in seconds: about where the Allan deviation
    /// flattens.
    pub bias_correlation_s: T,
}

impl AllanParams<f64> {
    /// The same parameters in another [`Float`], for example a traced
    /// scalar.
    pub fn cast<T: Float>(&self) -> AllanParams<T> {
        AllanParams {
            white_density: T::from(self.white_density),
            bias_instability: T::from(self.bias_instability),
            rate_random_walk: T::from(self.rate_random_walk),
            bias_correlation_s: T::from(self.bias_correlation_s),
        }
    }
}

/// The noise of an IMU: one set of [`AllanParams`] shared by the three
/// gyro axes and one by the three accelerometer axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImuParams<T> {
    /// The gyros, in rad/s.
    pub gyro: AllanParams<T>,
    /// The accelerometers, in m/s².
    pub accel: AllanParams<T>,
}

impl ImuParams<f64> {
    /// The same parameters in another [`Float`].
    pub fn cast<T: Float>(&self) -> ImuParams<T> {
        ImuParams {
            gyro: self.gyro.cast(),
            accel: self.accel.cast(),
        }
    }
}

/// A consumer-grade MEMS IMU (phones, hobby drones): gyro ARW 0.3°/√hr,
/// bias instability 10°/hr; accelerometer VRW 0.18 m/s/√hr, bias
/// instability 50 µg.
pub const CONSUMER: ImuParams<f64> = ImuParams {
    gyro: AllanParams {
        white_density: 8.7e-5,
        bias_instability: 4.8e-5,
        rate_random_walk: 4.0e-8,
        bias_correlation_s: 100.0,
    },
    accel: AllanParams {
        white_density: 3.0e-3,
        bias_instability: 5.0e-4,
        rate_random_walk: 1.0e-5,
        bias_correlation_s: 100.0,
    },
};

/// An industrial-grade MEMS IMU: gyro ARW 0.1°/√hr, bias instability
/// 1°/hr; accelerometer VRW 0.06 m/s/√hr, bias instability 10 µg.
pub const INDUSTRIAL: ImuParams<f64> = ImuParams {
    gyro: AllanParams {
        white_density: 2.9e-5,
        bias_instability: 4.8e-6,
        rate_random_walk: 1.0e-8,
        bias_correlation_s: 300.0,
    },
    accel: AllanParams {
        white_density: 1.0e-3,
        bias_instability: 1.0e-4,
        rate_random_walk: 3.0e-6,
        bias_correlation_s: 300.0,
    },
};

/// A tactical-grade IMU (FOG or high-end MEMS): gyro ARW 0.01°/√hr, bias
/// instability 0.1°/hr; accelerometer VRW 0.018 m/s/√hr, bias instability
/// 3 µg.
pub const TACTICAL: ImuParams<f64> = ImuParams {
    gyro: AllanParams {
        white_density: 2.9e-6,
        bias_instability: 4.8e-7,
        rate_random_walk: 1.0e-9,
        bias_correlation_s: 1_000.0,
    },
    accel: AllanParams {
        white_density: 3.0e-4,
        bias_instability: 3.0e-5,
        rate_random_walk: 1.0e-6,
        bias_correlation_s: 1_000.0,
    },
};

/// A navigation-grade IMU (RLG or FOG): gyro ARW 0.001°/√hr, bias
/// instability 0.01°/hr; accelerometer VRW 0.003 m/s/√hr, bias
/// instability 1 µg.
pub const NAVIGATION: ImuParams<f64> = ImuParams {
    gyro: AllanParams {
        white_density: 2.9e-7,
        bias_instability: 4.8e-8,
        rate_random_walk: 1.0e-10,
        bias_correlation_s: 3_600.0,
    },
    accel: AllanParams {
        white_density: 5.0e-5,
        bias_instability: 1.0e-5,
        rate_random_walk: 1.0e-7,
        bias_correlation_s: 3_600.0,
    },
};

/// The slowly varying error of one axis: its bias-instability and rate
/// random walk terms.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AxisState<T> {
    /// The Gauss-Markov bias-instability term.
    pub bias: T,
    /// The rate random walk term.
    pub rate_walk: T,
}

/// The noise of one axis, discretized for a fixed step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisNoise<T> {
    /// Standard deviation of each white noise sample, `N / √Δt`.
    pub white_sigma: T,
    /// Steady-state standard deviation of the bias-instability term,
    /// `B · FLICKER_ALLAN_FLOOR / GAUSS_MARKOV_ALLAN_PEAK`.
    pub bias_sigma: T,
    /// The bias instability's Gauss-Markov process.
    pub bias: GaussMarkov<T>,
    /// The rate random walk.
    pub rate_walk: RandomWalk<T>,
}

impl<T: Float> AxisNoise<T> {
    /// The axis noise of `params` at step `dt_s`. The bias instability
    /// becomes a Gauss-Markov process of standard deviation
    /// `B · FLICKER_ALLAN_FLOOR / GAUSS_MARKOV_ALLAN_PEAK`, so that its
    /// Allan peak is the flicker floor `0.664 B`.
    pub fn new(params: &AllanParams<T>, dt_s: T) -> Self {
        let bias_sigma = params.bias_instability * (FLICKER_ALLAN_FLOOR / GAUSS_MARKOV_ALLAN_PEAK);
        Self {
            white_sigma: white_sigma(params.white_density, dt_s),
            bias_sigma,
            bias: GaussMarkov::new(bias_sigma, params.bias_correlation_s, dt_s),
            rate_walk: RandomWalk::new(params.rate_random_walk, dt_s),
        }
    }

    /// One step from `state` with the unit normal draws `w`, in the order
    /// white noise, bias instability, rate random walk. Returns the next
    /// state and this step's error, the sum of the white sample and the
    /// two updated slow terms.
    pub fn step(&self, state: &AxisState<T>, w: [T; 3]) -> (AxisState<T>, T) {
        let next = AxisState {
            bias: self.bias.step(state.bias, w[1]),
            rate_walk: self.rate_walk.step(state.rate_walk, w[2]),
        };
        let error = self.white_sigma * w[0] + next.bias + next.rate_walk;
        (next, error)
    }
}

/// The slowly varying errors of an IMU's six axes.
///
/// The default is zero, a sensor with no accumulated drift. The
/// bias-instability term then takes about its correlation time to reach
/// its stationary spread; to start there, set each `bias` to
/// [`AxisNoise::bias_sigma`] times a unit normal. A turn-on bias is a
/// separate, constant offset the caller draws once per run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImuNoiseState<T> {
    /// The gyro axes x, y, z.
    pub gyro: [AxisState<T>; 3],
    /// The accelerometer axes x, y, z.
    pub accel: [AxisState<T>; 3],
}

/// One step's unit normal draws for an IMU: three per axis, in the order
/// of [`AxisNoise::step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImuDraws<T> {
    /// The gyro axes x, y, z.
    pub gyro: [[T; 3]; 3],
    /// The accelerometer axes x, y, z.
    pub accel: [[T; 3]; 3],
}

impl ImuDraws<f64> {
    /// The draws of step `step` of stream `key`: the 18 standard normals
    /// of [`gaussian`] with `N = 18` at index `step`, gyro axes first, then
    /// accelerometer axes, three per axis.
    pub fn from_key(key: &Key, step: u64) -> Self {
        let z = gaussian::<18>(key, step);
        let axis = |first: usize| [z[first], z[first + 1], z[first + 2]];
        Self {
            gyro: [axis(0), axis(3), axis(6)],
            accel: [axis(9), axis(12), axis(15)],
        }
    }
}

/// One step's IMU error, to add to the true body rates and specific
/// forces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImuNoiseSample<T: Float> {
    /// Gyro error, rad/s.
    pub gyro_radps: Vector3<T>,
    /// Accelerometer error, m/s².
    pub accel_mps2: Vector3<T>,
}

/// The noise of an IMU, discretized for a fixed step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImuNoise<T> {
    /// Each gyro axis.
    pub gyro: AxisNoise<T>,
    /// Each accelerometer axis.
    pub accel: AxisNoise<T>,
}

impl<T: Float> ImuNoise<T> {
    /// The IMU noise of `params` at step `dt_s`.
    pub fn new(params: &ImuParams<T>, dt_s: T) -> Self {
        Self {
            gyro: AxisNoise::new(&params.gyro, dt_s),
            accel: AxisNoise::new(&params.accel, dt_s),
        }
    }

    /// One step from `state` with `draws`: the next state and this step's
    /// error on each axis.
    pub fn step(
        &self,
        state: &ImuNoiseState<T>,
        draws: &ImuDraws<T>,
    ) -> (ImuNoiseState<T>, ImuNoiseSample<T>) {
        let (gx, ex) = self.gyro.step(&state.gyro[0], draws.gyro[0]);
        let (gy, ey) = self.gyro.step(&state.gyro[1], draws.gyro[1]);
        let (gz, ez) = self.gyro.step(&state.gyro[2], draws.gyro[2]);
        let (ax, fx) = self.accel.step(&state.accel[0], draws.accel[0]);
        let (ay, fy) = self.accel.step(&state.accel[1], draws.accel[1]);
        let (az, fz) = self.accel.step(&state.accel[2], draws.accel[2]);
        (
            ImuNoiseState {
                gyro: [gx, gy, gz],
                accel: [ax, ay, az],
            },
            ImuNoiseSample {
                gyro_radps: Vector3::new(ex, ey, ez),
                accel_mps2: Vector3::new(fx, fy, fz),
            },
        )
    }
}

/// Angle random walk from a datasheet's °/√hr to rad/√s:
/// `× (π/180) / 60`.
pub fn deg_per_rthr_to_rad_per_rts<T: Float>(arw: T) -> T {
    arw * (core::f64::consts::PI / 180.0 / 60.0)
}

/// Gyro bias from °/hr to rad/s: `× (π/180) / 3600`.
pub fn deg_per_hr_to_rad_per_s<T: Float>(bias: T) -> T {
    bias * (core::f64::consts::PI / 180.0 / 3_600.0)
}

/// Gyro rate random walk from °/hr/√hr to rad/s/√s:
/// `× (π/180) / 3600 / 60`.
pub fn deg_per_hr_per_rthr_to_rad_per_s_per_rts<T: Float>(rrw: T) -> T {
    rrw * (core::f64::consts::PI / 180.0 / 216_000.0)
}

/// Velocity random walk from m/s/√hr to m/s/√s: `/ 60`.
pub fn mps_per_rthr_to_mps_per_rts<T: Float>(vrw: T) -> T {
    vrw / 60.0
}

/// Accelerometer bias from µg to m/s², with standard gravity
/// `g₀ = 9.806 65 m/s²`: `× g₀ · 10⁻⁶`.
pub fn ug_to_mps2<T: Float>(bias: T) -> T {
    bias * (G0_MPS2 * 1e-6)
}

/// Accelerometer noise density from µg/√Hz to m/s²/√Hz (equal to
/// m/s/√s): `× g₀ · 10⁻⁶`.
pub fn ug_per_rthz_to_mps2_per_rthz<T: Float>(density: T) -> T {
    density * (G0_MPS2 * 1e-6)
}
