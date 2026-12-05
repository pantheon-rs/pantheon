//! Rosenbrock problems solved with `Opti`: unconstrained, constrained,
//! N-dimensional, and a badly scaled variant fixed by explicit scales.

use mercury::opti::{Constraint, Opti, SolveOptions, Var};
use mercury::{Scalar, Sym};

fn rosenbrock<T: Scalar>(x: T, y: T) -> T {
    (T::from(1.0) - x).powi(2) + (y - x * x).powi(2) * 100.0
}

fn main() -> mercury::Result<()> {
    let options = SolveOptions::default();

    // Unconstrained, starting far from the optimum at (1, 1).
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(-1.0))?;
    let y = opti.variable(Var::new(-1.0))?;
    opti.minimize(rosenbrock(x, y));
    let sol = opti.solve(&options)?;
    println!(
        "unconstrained: x = {:.6}, y = {:.6}, f = {:.3e}, {} iterations",
        sol.value(x)?,
        sol.value(y)?,
        sol.objective(),
        sol.iterations().unwrap_or_default()
    );
    drop(opti);

    // With x + y >= 2 (the unconstrained optimum is on the boundary).
    let mut opti = Opti::new();
    let x = opti.variable(Var::new(0.5))?;
    let y = opti.variable(Var::new(0.5))?;
    opti.minimize(rosenbrock(x, y));
    opti.subject_to_ge(x + y, 2.0)?;
    let sol = opti.solve(&options)?;
    println!(
        "x + y >= 2:    x = {:.6}, y = {:.6}",
        sol.value(x)?,
        sol.value(y)?
    );
    drop(opti);

    // N-dimensional chained Rosenbrock.
    let n = 10;
    let mut opti = Opti::new();
    let x = opti.variables(Var::vector(n, 0.0))?;
    let objective = (0..n - 1).fold(Sym::from(0.0), |f, i| f + rosenbrock(x[i], x[i + 1]));
    opti.minimize(objective);
    let sol = opti.solve(&options)?;
    println!("{n}-D:           x = {:.6?}", sol.values(&x)?);
    drop(opti);

    // The same problem with x and y near 1e6 and an O(1e12) objective,
    // first as written, then with explicit variable, constraint and
    // objective scales.
    for scaled in [false, true] {
        let mut opti = Opti::new();
        let mut var = |init: f64| {
            let v = Var::new(init);
            opti.variable(if scaled { v.scale(1e6) } else { v })
        };
        let (x, y) = (var(-5e5)?, var(2e6)?);
        let objective = rosenbrock(x / 1e6, y / 1e6) * 1e12;
        let sum = Constraint::ge(x + y, 2e6);
        if scaled {
            opti.subject_to(sum.scaled(2e6))?;
            opti.minimize_scaled(objective, 1e12)?;
        } else {
            opti.subject_to(sum)?;
            opti.minimize(objective);
        }
        let label = if scaled { "scaled" } else { "unscaled" };
        match opti.solve(&options) {
            Ok(sol) => println!(
                "{label:<14} x = {:.1}, y = {:.1}, {} iterations",
                sol.value(x)?,
                sol.value(y)?,
                sol.iterations().unwrap_or_default()
            ),
            Err(e) => println!("{label:<14} {e}"),
        }
    }
    Ok(())
}
