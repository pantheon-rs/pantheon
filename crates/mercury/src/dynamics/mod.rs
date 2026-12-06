//! Dynamics: fixed-step integrator steps, adaptive IVP solves, differentiable ODE solves, definite integrals and sensitivity selection.

pub mod integrator;
pub mod ivp;
pub(crate) mod ode;
pub mod quad;
pub(crate) mod sensitivity;
