//! Choosing between forward and adjoint sensitivities, after Metis
//! `select_sensitivity_regime` and `sensitivity_jacobian`.

use crate::error::{Error, Result};
use crate::function::{AdMode, Function, to_usize};
use crate::lock::casadi_lock;

/// How a Jacobian-shaped derivative is computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensitivityRegime {
    /// Forward (tangent) sweeps, one per parameter.
    Forward,
    /// Adjoint (reverse) sweeps, one per output.
    Adjoint,
    /// Adjoint sweeps over a long horizon, with the forward trajectory
    /// stored at checkpoints rather than at every step.
    CheckpointedAdjoint,
}

/// How an adjoint integrator rebuilds the forward state between
/// checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointInterpolation {
    /// Cubic Hermite interpolation; cheap, suits non-stiff problems.
    Hermite,
    /// Variable-degree polynomial interpolation; follows the integrator's
    /// order, which stiff problems need.
    Polynomial,
}

impl CheckpointInterpolation {
    pub(crate) const fn casadi_name(self) -> &'static str {
        match self {
            Self::Hermite => "hermite",
            Self::Polynomial => "polynomial",
        }
    }
}

/// Checkpointing of an adjoint ODE solve: SUNDIALS' `steps_per_checkpoint`
/// and `interpolation_type`, set through
/// [`OdeOptions::checkpointing`](crate::OdeOptions::checkpointing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkpointing {
    /// Integration steps between stored checkpoints.
    pub steps: usize,
    /// How the forward state is rebuilt between checkpoints.
    pub interpolation: CheckpointInterpolation,
}

/// Thresholds for [`select_sensitivity_regime`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensitivitySwitchOptions {
    /// Blocks with at most this many parameters, and at least as many
    /// outputs, go forward.
    pub forward_parameter_threshold: usize,
    /// Blocks with at least this many parameters go adjoint.
    pub adjoint_parameter_threshold: usize,
    /// Horizons of at least this many steps checkpoint their adjoint.
    pub checkpoint_horizon_threshold: usize,
    /// Horizons of at least this many steps use
    /// [`checkpoint_steps_very_long`](Self::checkpoint_steps_very_long).
    pub very_long_horizon_threshold: usize,
    /// Steps per checkpoint on a long horizon.
    pub checkpoint_steps: usize,
    /// Steps per checkpoint on a very long horizon.
    pub checkpoint_steps_very_long: usize,
}

impl Default for SensitivitySwitchOptions {
    /// Metis' defaults: forward up to 20 parameters, adjoint from 100,
    /// checkpoints every 20 steps from a horizon of 200 and every 50 from
    /// 1000.
    fn default() -> Self {
        Self {
            forward_parameter_threshold: 20,
            adjoint_parameter_threshold: 100,
            checkpoint_horizon_threshold: 200,
            very_long_horizon_threshold: 1000,
            checkpoint_steps: 20,
            checkpoint_steps_very_long: 50,
        }
    }
}

impl SensitivitySwitchOptions {
    fn validate(&self) -> Result<()> {
        let invalid = |what: &str| Err(Error::Invalid(format!("sensitivity regime: {what}")));
        if [
            self.forward_parameter_threshold,
            self.adjoint_parameter_threshold,
            self.checkpoint_horizon_threshold,
            self.very_long_horizon_threshold,
            self.checkpoint_steps,
            self.checkpoint_steps_very_long,
        ]
        .contains(&0)
        {
            return invalid("thresholds must be positive");
        }
        if self.forward_parameter_threshold > self.adjoint_parameter_threshold {
            return invalid("forward_parameter_threshold exceeds adjoint_parameter_threshold");
        }
        if self.checkpoint_horizon_threshold > self.very_long_horizon_threshold {
            return invalid("checkpoint_horizon_threshold exceeds very_long_horizon_threshold");
        }
        Ok(())
    }
}

/// The regime [`select_sensitivity_regime`] picked, with the workload it
/// was picked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensitivityRecommendation {
    /// The chosen regime.
    pub regime: SensitivityRegime,
    /// Parameters (input elements) of the block.
    pub parameter_count: usize,
    /// Outputs (output elements) of the block.
    pub output_count: usize,
    /// Steps of the horizon the derivative runs over; 1 for a static map.
    pub horizon: usize,
    /// Whether the dynamics are stiff.
    pub stiff: bool,
    /// Checkpointing of the adjoint solve, set exactly when `regime` is
    /// [`CheckpointedAdjoint`](SensitivityRegime::CheckpointedAdjoint).
    pub checkpointing: Option<Checkpointing>,
}

impl SensitivityRecommendation {
    /// The sweep direction the regime uses.
    pub const fn ad_mode(&self) -> AdMode {
        match self.regime {
            SensitivityRegime::Forward => AdMode::Forward,
            SensitivityRegime::Adjoint | SensitivityRegime::CheckpointedAdjoint => AdMode::Reverse,
        }
    }

    /// Sweeps needed for the full Jacobian: one per parameter going
    /// forward, one per output going adjoint.
    pub const fn directions(&self) -> usize {
        match self.ad_mode() {
            AdMode::Forward => self.parameter_count,
            AdMode::Reverse => self.output_count,
        }
    }
}

/// Recommends a [`SensitivityRegime`] for a derivative of `output_count`
/// outputs with respect to `parameter_count` parameters, over a horizon of
/// `horizon` steps (1 for a static map).
///
/// The rules, with thresholds from `opts`:
/// 1. **Forward** when parameters are at most `forward_parameter_threshold`
///    and outputs are at least as many as parameters.
/// 2. Otherwise **checkpointed adjoint** when the horizon is at least
///    `checkpoint_horizon_threshold` and parameters outnumber outputs:
///    polynomial interpolation if `stiff`, else Hermite, every
///    `checkpoint_steps` steps (`checkpoint_steps_very_long` from
///    `very_long_horizon_threshold`).
/// 3. Otherwise **adjoint** when parameters outnumber outputs or reach
///    `adjoint_parameter_threshold`, else **forward**.
///
/// ```
/// use mercury::{SensitivityRegime, SensitivitySwitchOptions, select_sensitivity_regime};
///
/// let opts = SensitivitySwitchOptions::default();
/// let few_params = select_sensitivity_regime(4, 12, 1, false, &opts)?;
/// assert_eq!(few_params.regime, SensitivityRegime::Forward);
/// let few_outputs = select_sensitivity_regime(150, 2, 1, false, &opts)?;
/// assert_eq!(few_outputs.regime, SensitivityRegime::Adjoint);
/// # Ok::<(), mercury::Error>(())
/// ```
///
/// # Errors
/// [`Error::Invalid`] for a zero count or horizon, a zero threshold, or
/// thresholds out of order (forward above adjoint, checkpoint above very
/// long).
pub fn select_sensitivity_regime(
    parameter_count: usize,
    output_count: usize,
    horizon: usize,
    stiff: bool,
    opts: &SensitivitySwitchOptions,
) -> Result<SensitivityRecommendation> {
    if parameter_count == 0 || output_count == 0 || horizon == 0 {
        return Err(Error::Invalid(
            "sensitivity regime: parameter_count, output_count and horizon must be positive".into(),
        ));
    }
    opts.validate()?;
    let forward_friendly =
        parameter_count <= opts.forward_parameter_threshold && output_count >= parameter_count;
    let output_limited = parameter_count > output_count;
    let parameter_heavy = parameter_count >= opts.adjoint_parameter_threshold;
    let long_horizon = horizon >= opts.checkpoint_horizon_threshold;

    let (regime, checkpointing) = if forward_friendly {
        (SensitivityRegime::Forward, None)
    } else if long_horizon && output_limited {
        let checkpoint = Checkpointing {
            steps: if horizon >= opts.very_long_horizon_threshold {
                opts.checkpoint_steps_very_long
            } else {
                opts.checkpoint_steps
            },
            interpolation: if stiff {
                CheckpointInterpolation::Polynomial
            } else {
                CheckpointInterpolation::Hermite
            },
        };
        (SensitivityRegime::CheckpointedAdjoint, Some(checkpoint))
    } else if parameter_heavy || output_limited {
        (SensitivityRegime::Adjoint, None)
    } else {
        (SensitivityRegime::Forward, None)
    };
    Ok(SensitivityRecommendation {
        regime,
        parameter_count,
        output_count,
        horizon,
        stiff,
        checkpointing,
    })
}

impl Function {
    /// [`select_sensitivity_regime`] for the Jacobian of output `output`
    /// with respect to input `input`, counting their elements.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices, an empty input or
    /// output, or as [`select_sensitivity_regime`].
    pub fn sensitivity_regime(
        &self,
        output: usize,
        input: usize,
        horizon: usize,
        stiff: bool,
        opts: &SensitivitySwitchOptions,
    ) -> Result<SensitivityRecommendation> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        select_sensitivity_regime(
            to_usize(x.numel()),
            to_usize(y.numel()),
            horizon,
            stiff,
            opts,
        )
    }

    /// Jacobian of output `output` with respect to input `input`, built in
    /// the sweep direction of `recommendation` (from
    /// [`sensitivity_regime`](Self::sensitivity_regime)) by
    /// [`jacobian_with`](Self::jacobian_with). A function that calls an
    /// ODE solve differentiates it with the solver's own forward or adjoint
    /// sensitivities; checkpointing is an option of the solve, so build it
    /// with [`OdeOptions::checkpointing`](crate::OdeOptions::checkpointing)
    /// set to the recommendation's.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or a recommendation
    /// made for other element counts.
    pub fn sensitivity_jacobian(
        &self,
        output: usize,
        input: usize,
        recommendation: &SensitivityRecommendation,
    ) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        if (to_usize(x.numel()), to_usize(y.numel()))
            != (recommendation.parameter_count, recommendation.output_count)
        {
            return Err(Error::Invalid(format!(
                "sensitivity_jacobian: recommendation is for {} parameters and {} outputs, \
                 the block has {} and {}",
                recommendation.parameter_count,
                recommendation.output_count,
                to_usize(x.numel()),
                to_usize(y.numel())
            )));
        }
        self.jacobian_with(output, input, recommendation.ad_mode())
    }
}
