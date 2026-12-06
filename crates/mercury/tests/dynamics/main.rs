//! Integration tests: Integrator steps, IVP solves, differentiable ODE solves,
//! definite integrals and sensitivities.
//!
//! One test binary per source category, so CasADi is linked once per
//! category instead of once per file.

mod integrator;
mod ivp;
mod ivp_forms;
mod ode;
mod quad;
mod sensitivity;
