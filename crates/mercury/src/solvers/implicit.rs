//! Implicit functions: `x(p)` defined by `G(x, p) = 0`, solved by CasADi's
//! Newton rootfinder.
//!
//! Like the integrators in [`ode`](crate::ode), the rootfinder enters the
//! SX graph as a single call node, so the result evaluates on the VM,
//! composes inside traces through [`Function::call`], and differentiates
//! by the implicit function theorem, `dx/dp = -G_x⁻¹ G_p`, at the solution.
//! Code generation does not cover the rootfinder, so [`Function::compile`]
//! on it fails with [`Error::Compile`](crate::Error::Compile).

use casadi as ca;

use crate::function::{check_identifier, to_i64};
use crate::lock::casadi_lock;
use crate::root::{RootOptions, RootStrategy};
use crate::{Error, Function, Result, Scalar, Sym};

/// How [`Function::implicit`] picks the equation and solves it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ImplicitOptions {
    /// The residual function's input holding the unknown `x`. Default 0.
    pub unknown_input: usize,
    /// The residual function's output holding `G`. Default 0.
    pub residual_output: usize,
    /// Solver settings. CasADi's full Newton method converges when
    /// `max |G|` is at most `abstol` and takes at most `max_iter`
    /// iterations. The strategy must be [`RootStrategy::Auto`]. The step
    /// test (`step_tol`), backtracking (`line_search`) and the other
    /// globalization settings do not apply: CasADi's step test drops NaN
    /// and would accept a non-finite step as converged, and its
    /// backtracking never ends on an infinite one.
    pub root: RootOptions,
}

impl Function {
    /// The solution `x` of `residual(…, x, …) = 0` as a function of the
    /// residual's other inputs, in their order, names and shapes; its one
    /// output is named after the unknown input.
    ///
    /// Each evaluation runs Newton's method from `x_guess`. Derivatives
    /// come from the implicit function theorem at the converged solution.
    ///
    /// ```
    /// use mercury::{Function, ImplicitOptions};
    ///
    /// // x² - p = 0 from x = 1: x = √p, dx/dp = 1 / (2√p).
    /// let g = Function::trace("g", &[("x", 1), ("p", 1)], &["r"], |a| {
    ///     vec![vec![a[0][0] * a[0][0] - a[1][0]]]
    /// })?;
    /// let sqrt = Function::implicit("sqrt", &g, &[1.0], &ImplicitOptions::default())?;
    /// assert!((sqrt.eval(&[&[16.0]])?[0][0] - 4.0).abs() < 1e-10);
    /// let dx = sqrt.jacobian(0, 0)?.eval(&[&[4.0]])?[0][0];
    /// assert!((dx - 0.25).abs() < 1e-10);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for a bad name, an out-of-range input or output
    /// index, an unknown that is not a non-empty column vector, a residual
    /// of a different shape, a guess of the wrong length or not finite, or
    /// invalid or unsupported options; [`Error::Casadi`] if CasADi rejects
    /// the problem. Evaluating the result fails with [`Error::Casadi`] when
    /// Newton's method does not converge, never with a partial solution.
    pub fn implicit(
        name: &str,
        residual: &Self,
        x_guess: &[f64],
        options: &ImplicitOptions,
    ) -> Result<Self> {
        let _lock = casadi_lock();
        check_identifier("function name", name)?;
        let invalid = |what: String| Err(Error::Invalid(format!("implicit '{name}': {what}")));
        let root = &options.root;
        root.validate()?;
        if root.strategy != RootStrategy::Auto {
            return invalid(format!(
                "CasADi's Newton method solves implicit functions; strategy {:?} is not available",
                root.strategy
            ));
        }
        let (unknown, output) = (options.unknown_input, options.residual_output);
        if unknown >= residual.n_in() || output >= residual.n_out() {
            return invalid(format!(
                "residual '{}' has {} inputs and {} outputs; asked for input {unknown} and output {output}",
                residual.name(),
                residual.n_in(),
                residual.n_out()
            ));
        }
        let (n, cols) = residual.input_shape(unknown);
        if cols != 1 || n == 0 {
            return invalid(format!(
                "the unknown must be a non-empty column vector, input {unknown} is {n}x{cols}"
            ));
        }
        if residual.output_shape(output) != (n, 1) {
            let (r, c) = residual.output_shape(output);
            return invalid(format!(
                "the residual must be {n}x1 like the unknown, output {output} is {r}x{c}"
            ));
        }
        if x_guess.len() != n || !x_guess.iter().all(|v| v.is_finite()) {
            return invalid(format!("x_guess needs {n} finite values, got {x_guess:?}"));
        }

        let mut opts = ca::Dict::new();
        opts.insert("implicit_input", to_i64(unknown));
        opts.insert("implicit_output", to_i64(output));
        opts.insert("abstol", root.abstol);
        let Ok(max_iter) = i64::try_from(root.max_iter) else {
            return invalid(format!("max_iter {} exceeds i64::MAX", root.max_iter));
        };
        opts.insert("max_iter", max_iter);
        // An infinite step tolerance skips CasADi's step test, so only a
        // small residual converges. A non-finite step makes the next
        // iterate non-finite, the guarded residual +∞ with a zero Jacobian,
        // and the factorization then fails.
        opts.insert("abstolStep", f64::INFINITY);
        opts.insert("line_search", false);
        // Sparse LU reports a singular Jacobian; QR returns a NaN step that
        // CasADi then accepts as converged.
        opts.insert("linear_solver", "csparse".to_owned());
        opts.insert("error_on_fail", true);
        let guarded = guard(name, residual, unknown, output)?;
        let solver = ca::catch(|| {
            ca::rootfinder_with(&format!("{name}_newton"), "newton", guarded.casadi(), opts)
        })?;

        let names = residual.input_names();
        let guess = ca::vertcat(x_guess.iter().map(|&v| ca::SX::from(v)).collect::<Vec<_>>());
        let mut args = Vec::with_capacity(residual.n_in());
        let mut inputs = Vec::with_capacity(residual.n_in() - 1);
        let mut input_names = Vec::with_capacity(residual.n_in() - 1);
        for (i, input_name) in names.iter().enumerate() {
            if i == unknown {
                args.push(guess.clone());
                continue;
            }
            let (r, c) = residual.input_shape(i);
            let symbol = ca::SX::sym_with(input_name.as_str(), to_i64(r), to_i64(c));
            args.push(symbol.clone());
            inputs.push(symbol);
            input_names.push(input_name.as_str());
        }
        let outputs: Vec<ca::SX> = ca::catch(|| solver.eval(args))?;
        Self::from_parts(
            name,
            inputs,
            vec![outputs[output].clone()],
            &input_names,
            &[names[unknown].as_str()],
        )
    }
}

/// The residual with every output, and the solved-for output replaced by
/// `+∞` wherever it or its Jacobian in the unknown is not finite.
///
/// CasADi's Newton method takes the largest `|G|` and step with
/// `std::max`, which drops NaN, so a NaN residual or a NaN step from a NaN
/// Jacobian would count as converged. An infinite residual never
/// converges, and its zero Jacobian makes the linear solve fail, so the
/// evaluation errors instead.
fn guard(name: &str, residual: &Function, unknown: usize, output: usize) -> Result<Function> {
    let jacobian = residual.jacobian(output, unknown)?;
    let names = residual.input_names();
    let inputs: Vec<(&str, (usize, usize))> = names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), residual.input_shape(i)))
        .collect();
    let outputs: Vec<(&str, (usize, usize))> = residual
        .output_names()
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), residual.output_shape(i)))
        .collect();
    let mut failure = None;
    let guarded = Function::trace_shaped(&format!("{name}_residual"), &inputs, &outputs, |x| {
        let args: Vec<&[Sym]> = x.iter().map(Vec::as_slice).collect();
        let traced = || -> Result<Vec<Vec<Sym>>> {
            let mut out = residual.call(&args)?;
            let jac = jacobian.call(&args)?.remove(0);
            let inf = Sym::from(f64::INFINITY);
            let finite = out[output]
                .iter()
                .chain(&jac)
                .fold(Sym::from(1.0), |all, &v| all * v.abs().less(inf));
            for v in &mut out[output] {
                *v = finite.select(*v, inf);
            }
            Ok(out)
        };
        traced().unwrap_or_else(|error| {
            failure = Some(error);
            outputs
                .iter()
                .map(|(_, (r, c))| vec![Sym::from(0.0); r * c])
                .collect()
        })
    })?;
    failure.map_or(Ok(guarded), Err)
}
