//! Policy-driven linear solves: every backend on the same SPD and
//! non-symmetric systems, least squares, and the failure modes.

use mercury::linsolve::{
    DenseSolver, IterativeOptions, IterativeSolver, LinearSolvePolicy, Preconditioner,
    SparseDirectSolver, SparseMatrix, solve_dense, solve_sparse,
};
use mercury::{Error, Function, Matrix};

/// The 5-point Laplacian on a `k × k` grid (SPD), plus `convection` times
/// an upwind first difference in x (non-symmetric when nonzero).
fn grid(k: usize, convection: f64) -> SparseMatrix {
    let n = k * k;
    let mut entries = Vec::new();
    for i in 0..k {
        for j in 0..k {
            let p = i * k + j;
            entries.push((p, p, 4.0 + convection));
            if i > 0 {
                entries.push((p, p - k, -1.0 - convection));
            }
            if i + 1 < k {
                entries.push((p, p + k, -1.0));
            }
            if j > 0 {
                entries.push((p, p - 1, -1.0));
            }
            if j + 1 < k {
                entries.push((p, p + 1, -1.0));
            }
        }
    }
    SparseMatrix::from_triplets(n, n, &entries).unwrap()
}

fn rhs(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (f64::from(u32::try_from(i).unwrap()) * 0.37).sin() + 0.5)
        .collect()
}

fn relative_residual(a: &SparseMatrix, x: &[f64], b: &[f64]) -> f64 {
    let ax = a.mul_vec(x).unwrap();
    let r: f64 = ax
        .iter()
        .zip(b)
        .map(|(p, q)| (p - q).powi(2))
        .sum::<f64>()
        .sqrt();
    r / b.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn dense_of(a: &SparseMatrix) -> Matrix {
    a.sparsity().to_dense(a.values()).unwrap()
}

fn iterative(solver: IterativeSolver, preconditioner: Preconditioner) -> LinearSolvePolicy {
    LinearSolvePolicy::Iterative(IterativeOptions {
        solver,
        preconditioner,
        tolerance: 1e-12,
        max_iterations: 2000,
        ..IterativeOptions::default()
    })
}

fn general_policies() -> Vec<LinearSolvePolicy> {
    let mut policies = vec![
        LinearSolvePolicy::Dense(DenseSolver::Lu),
        LinearSolvePolicy::Dense(DenseSolver::Qr),
        LinearSolvePolicy::SparseDirect(SparseDirectSolver::Lu),
        LinearSolvePolicy::SparseDirect(SparseDirectSolver::Qr),
    ];
    for solver in [IterativeSolver::BiCgStab, IterativeSolver::Gmres] {
        for preconditioner in [Preconditioner::None, Preconditioner::Jacobi] {
            policies.push(iterative(solver, preconditioner));
        }
    }
    policies
}

#[test]
fn every_backend_solves_the_spd_system() {
    let a = grid(12, 0.0);
    let b = rhs(144);
    let mut policies = general_policies();
    policies.extend([
        LinearSolvePolicy::Dense(DenseSolver::Llt),
        LinearSolvePolicy::Dense(DenseSolver::Ldlt),
        LinearSolvePolicy::SparseDirect(SparseDirectSolver::Cholesky),
    ]);
    let reference = solve_sparse(
        &a,
        &b,
        &LinearSolvePolicy::SparseDirect(SparseDirectSolver::Lu),
    )
    .unwrap();
    for policy in policies {
        for x in [
            solve_sparse(&a, &b, &policy).unwrap(),
            solve_dense(&dense_of(&a), &b, &policy).unwrap(),
        ] {
            assert!(relative_residual(&a, &x, &b) < 1e-11, "{policy:?}");
            let diff = x
                .iter()
                .zip(&reference)
                .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()));
            assert!(diff < 1e-9, "{policy:?}: {diff}");
        }
    }
}

#[test]
fn every_general_backend_solves_the_non_symmetric_system() {
    let a = grid(12, 3.0);
    let b = rhs(144);
    for policy in general_policies() {
        let x = solve_sparse(&a, &b, &policy).unwrap();
        assert!(relative_residual(&a, &x, &b) < 1e-11, "{policy:?}");
        let x = solve_dense(&dense_of(&a), &b, &policy).unwrap();
        assert!(relative_residual(&a, &x, &b) < 1e-11, "{policy:?}");
    }
}

#[test]
fn qr_solves_tall_systems_in_the_least_squares_sense() {
    // Fit y = 1 + 2 t exactly through five points.
    let t = [0.0, 1.0, 2.0, 3.0, 4.0];
    let entries: Vec<(usize, usize, f64)> = t
        .iter()
        .enumerate()
        .flat_map(|(i, &ti)| [(i, 0, 1.0), (i, 1, ti)])
        .collect();
    let a = SparseMatrix::from_triplets(5, 2, &entries).unwrap();
    let b: Vec<f64> = t.iter().map(|ti| 1.0 + 2.0 * ti).collect();
    for x in [
        solve_sparse(
            &a,
            &b,
            &LinearSolvePolicy::SparseDirect(SparseDirectSolver::Qr),
        )
        .unwrap(),
        solve_dense(
            &dense_of(&a),
            &b,
            &LinearSolvePolicy::Dense(DenseSolver::Qr),
        )
        .unwrap(),
    ] {
        assert!((x[0] - 1.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);
    }
    // LU needs a square matrix; QR cannot solve a wide one.
    assert!(matches!(
        solve_sparse(&a, &b, &LinearSolvePolicy::SparseDirect(SparseDirectSolver::Lu)),
        Err(Error::Invalid(m)) if m.contains("square")
    ));
    let wide = SparseMatrix::from_triplets(1, 2, &[(0, 0, 1.0), (0, 1, 1.0)]).unwrap();
    assert!(matches!(
        solve_sparse(&wide, &[1.0], &LinearSolvePolicy::default()),
        Err(Error::Invalid(m)) if m.contains("rows")
    ));
}

#[test]
fn iterative_non_convergence_reports_the_residual() {
    let a = grid(12, 3.0);
    let b = rhs(144);
    for solver in [IterativeSolver::BiCgStab, IterativeSolver::Gmres] {
        let policy = LinearSolvePolicy::Iterative(IterativeOptions {
            solver,
            preconditioner: Preconditioner::None,
            max_iterations: 3,
            restart: 2,
            ..IterativeOptions::default()
        });
        match solve_sparse(&a, &b, &policy) {
            Err(Error::NotConverged {
                iterations,
                residual,
                ..
            }) => {
                assert!(iterations <= 3 && residual > 1e-10 && residual.is_finite());
            }
            other => panic!("{solver:?}: {other:?}"),
        }
    }
}

#[test]
fn factorization_failures_are_errors() {
    let indefinite = SparseMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (1, 1, -1.0)]).unwrap();
    let singular =
        SparseMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 4.0)])
            .unwrap();
    let b = [1.0, 1.0];
    let fails = |a: &SparseMatrix, policy: LinearSolvePolicy| {
        assert!(
            matches!(solve_sparse(a, &b, &policy), Err(Error::Invalid(_))),
            "{policy:?}"
        );
    };
    fails(&indefinite, LinearSolvePolicy::Dense(DenseSolver::Llt));
    fails(
        &indefinite,
        LinearSolvePolicy::SparseDirect(SparseDirectSolver::Cholesky),
    );
    fails(&singular, LinearSolvePolicy::Dense(DenseSolver::Lu));
    fails(
        &singular,
        LinearSolvePolicy::SparseDirect(SparseDirectSolver::Lu),
    );
    // Jacobi needs a nonzero diagonal.
    let off_diagonal = SparseMatrix::from_triplets(2, 2, &[(0, 1, 1.0), (1, 0, 1.0)]).unwrap();
    fails(
        &off_diagonal,
        iterative(IterativeSolver::Gmres, Preconditioner::Jacobi),
    );
    // Without a preconditioner GMRES solves it.
    let x = solve_sparse(
        &off_diagonal,
        &[2.0, 3.0],
        &iterative(IterativeSolver::Gmres, Preconditioner::None),
    )
    .unwrap();
    assert!((x[0] - 3.0).abs() < 1e-12 && (x[1] - 2.0).abs() < 1e-12);
    assert!(matches!(
        solve_sparse(&indefinite, &[1.0], &LinearSolvePolicy::default()),
        Err(Error::Shape { .. })
    ));
}

#[test]
fn non_finite_inputs_and_bad_options_are_named() {
    let a = grid(3, 1.0);
    let mut b = rhs(9);
    b[4] = f64::NAN;
    let policies = [
        vec![LinearSolvePolicy::Dense(DenseSolver::Lu)],
        general_policies(),
    ]
    .concat();
    for policy in &policies {
        for result in [
            solve_sparse(&a, &b, policy),
            solve_dense(&dense_of(&a), &b, policy),
        ] {
            match result {
                Err(Error::Invalid(m)) => assert!(m.contains("element 4"), "{policy:?}: {m}"),
                other => panic!("{policy:?}: {other:?}"),
            }
        }
    }
    let mut values = dense_of(&a).as_slice().to_vec();
    values[10] = f64::INFINITY;
    let infinite = Matrix::from_column_major(9, 9, values).unwrap();
    match solve_dense(&infinite, &rhs(9), &LinearSolvePolicy::default()) {
        Err(Error::Invalid(m)) => assert!(m.contains("matrix"), "{m}"),
        other => panic!("{other:?}"),
    }
    let zero_restart = LinearSolvePolicy::Iterative(IterativeOptions {
        solver: IterativeSolver::Gmres,
        restart: 0,
        ..IterativeOptions::default()
    });
    assert!(matches!(
        solve_sparse(&a, &rhs(9), &zero_restart),
        Err(Error::Invalid(m)) if m.contains("restart")
    ));
}

/// GMRES ends with an error, not a panic or a spent iteration budget, when
/// a breakdown or an overflow makes its iterate non-finite.
#[test]
fn gmres_stops_when_its_iterate_turns_non_finite() {
    // A = [[0, 1], [0, 0]], b = (1, 0): A b = 0, so Arnoldi stops at once
    // with a zero Hessenberg pivot, and the solution (c, 1) is not in the
    // Krylov space span{b}.
    let a = SparseMatrix::from_triplets(2, 2, &[(0, 1, 1.0)]).unwrap();
    let policy = LinearSolvePolicy::Iterative(IterativeOptions {
        solver: IterativeSolver::Gmres,
        preconditioner: Preconditioner::None,
        max_iterations: 1000,
        ..IterativeOptions::default()
    });
    match solve_sparse(&a, &[1.0, 0.0], &policy) {
        Err(Error::NotConverged { iterations, .. }) => assert_eq!(iterations, 1),
        other => panic!("{other:?}"),
    }
    // Arnoldi overflows on a finite matrix this large: A v is infinite and
    // Gram-Schmidt turns it into NaN, which ends the solve as an error.
    let big = 1.7e308;
    let a =
        SparseMatrix::from_triplets(2, 2, &[(0, 0, big), (0, 1, big), (1, 0, big), (1, 1, -big)])
            .unwrap();
    assert!(matches!(
        solve_sparse(&a, &[1.0, 1.0], &policy),
        Err(Error::NotConverged { .. })
    ));
}

/// A Newton step on a sparse traced residual: the Jacobian's CCS values
/// go to the sparse solvers without densifying.
#[test]
fn sparse_jacobian_values_solve_directly() {
    let n = 40;
    let f = Function::trace("chain", &[("x", n)], &["r"], |a| {
        let x = &a[0];
        vec![
            (0..n)
                .map(|i| {
                    let left = if i > 0 { x[i - 1] } else { x[i] * 0.0 };
                    let right = if i + 1 < n { x[i + 1] } else { x[i] * 0.0 };
                    x[i] * x[i] * x[i] + x[i] * 3.0 - left - right - 1.0
                })
                .collect(),
        ]
    })
    .unwrap();
    let jac = f.sparse_jacobian(0, 0).unwrap();
    assert!(jac.nnz() < n * n / 4);
    let x0 = vec![0.5; n];
    let values = jac.values().eval(&[&x0]).unwrap().remove(0).into_vec();
    let a = SparseMatrix::new(jac.sparsity().clone(), values).unwrap();
    let r = f.eval(&[&x0]).unwrap().remove(0).into_vec();
    let minus_r: Vec<f64> = r.iter().map(|v| -v).collect();
    let dense_jac = f.jacobian(0, 0).unwrap().eval(&[&x0]).unwrap().remove(0);
    let reference = solve_dense(&dense_jac, &minus_r, &LinearSolvePolicy::default()).unwrap();
    for policy in [
        LinearSolvePolicy::SparseDirect(SparseDirectSolver::Lu),
        LinearSolvePolicy::SparseDirect(SparseDirectSolver::Cholesky),
        iterative(IterativeSolver::Gmres, Preconditioner::Jacobi),
    ] {
        let step = solve_sparse(&a, &minus_r, &policy).unwrap();
        let diff = step
            .iter()
            .zip(&reference)
            .fold(0.0_f64, |m, (p, q)| m.max((p - q).abs()));
        assert!(diff < 1e-10, "{policy:?}: {diff}");
    }
}
