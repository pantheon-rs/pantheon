//! Sparsity patterns, colorings, sparse Jacobian/Hessian values, sparse
//! compilation and the NaN-propagation probe.

#![allow(clippy::float_cmp)] // Densities of small patterns are exact.
#![allow(clippy::many_single_char_names)] // a, b, c, d, x as in the math.

use mercury::{AdMode, Error, Function, Scalar, Sparsity, nan_sparsity};

fn pattern(rows: usize, cols: usize, entries: &[(usize, usize)]) -> Sparsity {
    Sparsity::from_triplets(rows, cols, entries).unwrap()
}

fn close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x - y).abs() <= 1e-12 * x.abs().max(y.abs()).max(1.0))
}

// --- The pattern type -------------------------------------------------------

#[test]
fn empty_and_dense_patterns() {
    let empty = Sparsity::dense(0, 0);
    assert_eq!((empty.rows(), empty.cols(), empty.nnz()), (0, 0, 0));
    assert_eq!(empty.density(), 0.0);

    let dense = Sparsity::dense(3, 4);
    assert_eq!(dense.nnz(), 12);
    assert_eq!(dense.density(), 1.0);
    assert!(dense.has_nz(2, 3));
}

#[test]
fn triplets_are_sorted_column_major_and_deduplicated() {
    let sp = pattern(3, 3, &[(2, 2), (0, 0), (1, 1), (0, 0)]);
    assert_eq!(sp.nnz(), 3);
    assert_eq!(sp.triplets().collect::<Vec<_>>(), [(0, 0), (1, 1), (2, 2)]);
    assert_eq!(sp.colind(), [0, 1, 2, 3]);
    assert_eq!(sp.row_indices(), [0, 1, 2]);
    assert!(sp.has_nz(1, 1) && !sp.has_nz(0, 1) && !sp.has_nz(1, 0));
}

#[test]
fn compressed_row_form() {
    // [* . *]
    // [. * .]
    let sp = pattern(2, 3, &[(0, 0), (1, 1), (0, 2)]);
    assert_eq!(sp.colind(), [0, 1, 2, 3]);
    assert_eq!(sp.row_indices(), [0, 1, 0]);
    assert_eq!(sp.crs(), (vec![0, 2, 3], vec![0, 2, 1]));
}

#[test]
fn out_of_range_triplet_is_invalid() {
    assert!(matches!(
        Sparsity::from_triplets(2, 2, &[(2, 0)]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn to_dense_scatters_values_and_checks_count() {
    let sp = pattern(2, 2, &[(1, 0), (0, 1)]);
    let m = sp.to_dense(&[5.0, 7.0]).unwrap();
    assert_eq!(m.as_slice(), &[0.0, 5.0, 7.0, 0.0]);
    assert!(matches!(sp.to_dense(&[1.0]), Err(Error::Shape { .. })));
}

#[test]
fn equality_compares_shape_and_positions() {
    let diag = pattern(3, 3, &[(0, 0), (1, 1), (2, 2)]);
    assert_eq!(diag, pattern(3, 3, &[(2, 2), (1, 1), (0, 0)]));
    assert_ne!(diag, Sparsity::dense(3, 3));
    assert_ne!(diag, pattern(3, 4, &[(0, 0), (1, 1), (2, 2)]));
}

#[test]
fn spy_plot() {
    let diag = pattern(3, 3, &[(0, 0), (1, 1), (2, 2)]);
    assert_eq!(
        diag.to_string(),
        "3x3, nnz=3 (density 33.3%)\n┌───┐\n│*..│\n│.*.│\n│..*│\n└───┘\n"
    );

    let big = Sparsity::dense(100, 100).spy(2, 3);
    assert!(big.starts_with("100x100, nnz=10000"));
    assert_eq!(big.lines().count(), 6, "{big}");
    assert!(big.contains("│***…│") && big.contains("│⋮⋮⋮…│"));
}

// --- Patterns of traced functions -------------------------------------------

#[test]
fn jacobian_sparsity_of_linear_elementwise_and_scalar_maps() {
    let linear = Function::trace("lin", &[("x", 3)], &["y"], |x| {
        let x = &x[0];
        vec![vec![x[0] + x[1] * 2.0 + x[2], x[0] - x[1] + x[2] * 3.0]]
    })
    .unwrap();
    assert_eq!(
        linear.jacobian_sparsity(0, 0).unwrap(),
        Sparsity::dense(2, 3)
    );

    let square = Function::trace("sq", &[("x", 3)], &["y"], |x| {
        vec![x[0].iter().map(|&v| v * v).collect()]
    })
    .unwrap();
    assert_eq!(
        square.jacobian_sparsity(0, 0).unwrap(),
        pattern(3, 3, &[(0, 0), (1, 1), (2, 2)])
    );

    let scalar = Function::trace("s", &[("x", 1), ("y", 1)], &["f"], |x| {
        vec![vec![x[0][0] * x[1][0]]]
    })
    .unwrap();
    assert_eq!(
        scalar.jacobian_sparsity(0, 0).unwrap(),
        Sparsity::dense(1, 1)
    );
}

#[test]
fn jacobian_sparsity_of_selected_output_and_input() {
    // y0 = x + p, y1 = [x0 p0, x1 + p1^2]: d y1 / d p is diagonal.
    let f = mixed();
    assert_eq!(
        f.jacobian_sparsity(1, 1).unwrap(),
        pattern(2, 2, &[(0, 0), (1, 1)])
    );
    assert!(matches!(f.jacobian_sparsity(2, 0), Err(Error::Invalid(_))));
    assert!(matches!(f.jacobian_sparsity(0, 2), Err(Error::Invalid(_))));
}

#[test]
fn hessian_sparsity_diagonal_and_cross_terms() {
    let quad = Function::trace("q", &[("x", 3)], &["f"], |x| {
        vec![vec![
            x[0].iter().fold(mercury::Sym::from(0.0), |a, &v| a + v * v),
        ]]
    })
    .unwrap();
    assert_eq!(
        quad.hessian_sparsity(0, 0).unwrap(),
        pattern(3, 3, &[(0, 0), (1, 1), (2, 2)])
    );

    let cross =
        Function::trace("c", &[("x", 2)], &["f"], |x| vec![vec![x[0][0] * x[0][1]]]).unwrap();
    assert_eq!(
        cross.hessian_sparsity(0, 0).unwrap(),
        pattern(2, 2, &[(0, 1), (1, 0)])
    );

    let vector = mixed();
    assert!(matches!(
        vector.hessian_sparsity(0, 0),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn matrix_inputs_vectorize_column_major() {
    // y = m ∘ m for a 2x2 m: the Jacobian over vec(m) is diagonal.
    let f = Function::trace_shaped("sq", &[("m", (2, 2))], &[("y", (2, 2))], |x| {
        vec![x[0].iter().map(|&v| v * v).collect()]
    })
    .unwrap();
    assert_eq!(f.sparsity_in(0), Sparsity::dense(2, 2));
    assert_eq!(f.sparsity_out(0), Sparsity::dense(2, 2));
    assert_eq!(
        f.jacobian_sparsity(0, 0).unwrap(),
        pattern(4, 4, &[(0, 0), (1, 1), (2, 2), (3, 3)])
    );
}

fn mixed() -> Function {
    Function::trace("mixed", &[("x", 2), ("p", 2)], &["y0", "y1"], |a| {
        let (x, p) = (&a[0], &a[1]);
        vec![
            vec![x[0] + p[0], x[1] + p[1]],
            vec![x[0] * p[0], x[1] + p[1] * p[1]],
        ]
    })
    .unwrap()
}

// --- Banded and block models -------------------------------------------------

const N: usize = 6;
const DT: f64 = 0.2;

/// Collocation defects of `x' = sin x + u / 4` on `N` nodes, and a
/// least-squares objective. Defect `k` couples `x[k]`, `x[k + 1]` and `u[k]`.
fn trajectory<T: Scalar>(x: &[T], u: &[T]) -> (Vec<T>, T) {
    let mut objective = T::from(0.0);
    let defects = (0..N - 1)
        .map(|k| {
            let d = x[k + 1] - x[k] - (x[k].sin() + u[k] * 0.25) * DT;
            objective = objective + d * d + u[k] * u[k] * 0.05;
            d
        })
        .collect();
    (defects, objective)
}

fn trajectory_fn() -> Function {
    Function::trace(
        "trajectory",
        &[("x", N), ("u", N - 1)],
        &["defects", "objective"],
        |a| {
            let (d, j) = trajectory(&a[0], &a[1]);
            vec![d, vec![j]]
        },
    )
    .unwrap()
}

fn trajectory_point() -> (Vec<f64>, Vec<f64>) {
    let x = vec![-0.5, -0.2, 0.1, 0.4, 0.7, 1.0];
    let u = vec![1.0, 0.6, 0.2, -0.2, -0.6];
    (x, u)
}

#[test]
fn banded_model_patterns_match_hand_derived() {
    let f = trajectory_fn();
    // d defects / dx: diagonal and superdiagonal.
    let bidiagonal: Vec<_> = (0..N - 1).flat_map(|k| [(k, k), (k, k + 1)]).collect();
    assert_eq!(
        f.jacobian_sparsity(0, 0).unwrap(),
        pattern(N - 1, N, &bidiagonal)
    );
    // d defects / du: diagonal.
    let diagonal: Vec<_> = (0..N - 1).map(|k| (k, k)).collect();
    assert_eq!(
        f.jacobian_sparsity(0, 1).unwrap(),
        pattern(N - 1, N - 1, &diagonal)
    );
    // d² objective / dx²: tridiagonal.
    let tridiagonal: Vec<_> = (0..N)
        .flat_map(|i| [i.wrapping_sub(1), i, i + 1].map(|j| (i, j)))
        .filter(|&(_, j)| j < N)
        .collect();
    assert_eq!(
        f.hessian_sparsity(1, 0).unwrap(),
        pattern(N, N, &tridiagonal)
    );
}

#[test]
fn banded_model_colorings_are_optimal() {
    let f = trajectory_fn();
    let jac = f.sparse_jacobian(0, 0).unwrap();
    // Columns k and k + 2 never share a row, and rows never share more than
    // one column, so two colors suffice either way, and fewer cannot.
    let fwd = jac.coloring(AdMode::Forward);
    let rev = jac.coloring(AdMode::Reverse);
    assert_eq!((fwd.n_entries(), fwd.n_colors()), (N, 2));
    assert_eq!((rev.n_entries(), rev.n_colors()), (N - 1, 2));
    assert_eq!(jac.preferred_mode(), AdMode::Forward);
    assert_color_classes_disjoint(jac.sparsity(), fwd.colors());

    // A path graph's star chromatic number is 3.
    let hess = f.sparse_hessian(1, 0).unwrap();
    assert_eq!(hess.coloring().n_entries(), N);
    assert!(hess.coloring().n_colors() <= 3);
    assert!(hess.coloring().compression() >= 2.0);
}

/// Columns of one forward color must not share a row.
fn assert_color_classes_disjoint(sp: &Sparsity, colors: &[usize]) {
    for (r, c1) in sp.triplets() {
        for (r2, c2) in sp.triplets() {
            if r == r2 && c1 != c2 {
                assert_ne!(
                    colors[c1], colors[c2],
                    "columns {c1} and {c2} share row {r}"
                );
            }
        }
    }
}

#[test]
fn colorings_color_columns_forward_and_rows_reverse() {
    // A 1x3 gradient row: forward needs one direction per column, reverse one.
    let f = Function::trace("g", &[("x", 3)], &["f"], |x| {
        vec![vec![x[0][0] * x[0][1] + x[0][2]]]
    })
    .unwrap();
    let jac = f.sparse_jacobian(0, 0).unwrap();
    let (fwd, rev) = (jac.coloring(AdMode::Forward), jac.coloring(AdMode::Reverse));
    assert_eq!((fwd.n_entries(), fwd.n_colors()), (3, 3));
    assert_eq!((rev.n_entries(), rev.n_colors()), (1, 1));
    assert_eq!(jac.preferred_mode(), AdMode::Reverse);
}

/// Two independent subsystems: a block-diagonal Jacobian.
fn blocks<T: Scalar>(x: &[T]) -> Vec<T> {
    vec![
        x[0] * x[1],
        x[0] + x[1].exp(),
        x[2] / x[3],
        x[2].sin() * x[3],
    ]
}

#[test]
fn block_model_pattern_values_and_coloring() {
    let f = Function::trace("blocks", &[("x", 4)], &["y"], |x| vec![blocks(&x[0])]).unwrap();
    let expected = pattern(
        4,
        4,
        &[
            (0, 0),
            (1, 0),
            (0, 1),
            (1, 1),
            (2, 2),
            (3, 2),
            (2, 3),
            (3, 3),
        ],
    );
    let jac = f.sparse_jacobian(0, 0).unwrap();
    assert_eq!(jac.sparsity(), &expected);
    assert_eq!(f.jacobian_sparsity(0, 0).unwrap(), expected);
    // Each block is dense 2x2, so two colors in either mode.
    assert_eq!(jac.coloring(AdMode::Forward).n_colors(), 2);
    assert_eq!(jac.coloring(AdMode::Reverse).n_colors(), 2);

    let x = [0.7, -1.2, 2.0, 0.5];
    let nz = jac.values().eval(&[&x]).unwrap();
    let [a, b, c, d] = x;
    let analytic = [
        b,
        1.0,
        a,
        b.exp(),
        1.0 / d,
        c.cos() * d,
        -c / (d * d),
        c.sin(),
    ];
    assert!(close(nz[0].as_slice(), &analytic), "{:?}", nz[0]);
}

// --- Sparse values against dense derivatives --------------------------------

#[test]
fn sparse_jacobian_values_equal_dense_jacobian_nonzeros() {
    let f = trajectory_fn();
    let (x, u) = trajectory_point();
    for input in 0..2 {
        let sparse = f.sparse_jacobian(0, input).unwrap();
        let dense = f.jacobian(0, input).unwrap().eval(&[&x, &u]).unwrap();
        let nz = sparse.values().eval(&[&x, &u]).unwrap();
        assert_eq!(nz[0].rows(), sparse.nnz());
        assert_eq!(nz[0].cols(), 1);
        let rebuilt = sparse.sparsity().to_dense(nz[0].as_slice()).unwrap();
        assert!(close(rebuilt.as_slice(), dense[0].as_slice()));
        assert_eq!(sparse.values().input_names(), ["x", "u"]);
    }

    let mixed = mixed();
    let sparse = mixed.sparse_jacobian(1, 1).unwrap();
    let nz = sparse.values().eval(&[&[3.0, -2.0], &[4.0, 5.0]]).unwrap();
    assert_eq!(nz[0].as_slice(), &[3.0, 10.0]);
}

#[test]
fn sparse_hessian_values_equal_dense_hessian_nonzeros() {
    let f = Function::trace("h", &[("x", 3)], &["f"], |x| {
        let x = &x[0];
        vec![vec![x[0] * x[1] + x[1] * x[1] + x[2] * x[2] * 0.5]]
    })
    .unwrap();
    let sparse = f.sparse_hessian(0, 0).unwrap();
    assert_eq!(sparse.nnz(), 4);
    assert!(sparse.coloring().n_colors() < sparse.coloring().n_entries());
    let nz = sparse.values().eval(&[&[1.0, -2.0, 3.0]]).unwrap();
    // Both triangles, column by column: H = [[0 1 0] [1 2 0] [0 0 1]].
    assert_eq!(nz[0].as_slice(), &[1.0, 1.0, 2.0, 1.0]);

    let traj = trajectory_fn();
    let (x, u) = trajectory_point();
    let sparse = traj.sparse_hessian(1, 0).unwrap();
    let dense = traj.hessian(1, 0).unwrap().eval(&[&x, &u]).unwrap();
    let nz = sparse.values().eval(&[&x, &u]).unwrap();
    let rebuilt = sparse.sparsity().to_dense(nz[0].as_slice()).unwrap();
    assert!(close(rebuilt.as_slice(), dense[0].as_slice()));

    assert!(matches!(
        mixed().sparse_hessian(0, 0),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn sparse_derivatives_of_a_constant_have_no_nonzeros() {
    let f = Function::trace("c", &[("x", 2)], &["y"], |x| {
        vec![vec![x[0][0] * 0.0 + 1.0]]
    })
    .unwrap();
    let jac = f.sparse_jacobian(0, 0).unwrap();
    assert_eq!(
        jac.values().eval(&[&[1.0, 2.0]]).unwrap()[0].rows(),
        jac.nnz()
    );
}

// --- Compilation ------------------------------------------------------------

#[test]
fn compile_sparse_writes_nonzeros_only() {
    let f = trajectory_fn();
    let (x, u) = trajectory_point();
    let jac = f.jacobian(0, 0).unwrap();
    let mut sparse = jac.compile_sparse().unwrap();
    let mut dense = jac.compile().unwrap();
    assert_eq!(sparse.output_sparsity(0), &jac.sparsity_out(0));
    assert_eq!(sparse.output_sparsity(0).nnz(), 2 * (N - 1));
    assert_eq!(dense.output_sparsity(0), &Sparsity::dense(N - 1, N));

    let mut nz = vec![f64::NAN; 2 * (N - 1)];
    for _ in 0..2 {
        sparse.eval_into(&[&x, &u], &mut [&mut nz]).unwrap();
        let expected = f
            .sparse_jacobian(0, 0)
            .unwrap()
            .values()
            .eval(&[&x, &u])
            .unwrap();
        assert!(close(&nz, expected[0].as_slice()));
    }
    // `eval` scatters back to dense, matching the dense compile and the VM.
    let vm = jac.eval(&[&x, &u]).unwrap();
    assert!(close(
        sparse.eval(&[&x, &u]).unwrap()[0].as_slice(),
        vm[0].as_slice()
    ));
    assert!(close(
        dense.eval(&[&x, &u]).unwrap()[0].as_slice(),
        vm[0].as_slice()
    ));

    // A dense-length buffer is the wrong size for the sparse compile.
    let mut wrong = vec![0.0; (N - 1) * N];
    assert!(matches!(
        sparse.eval_into(&[&x, &u], &mut [&mut wrong]),
        Err(Error::Shape { .. })
    ));
}

#[test]
fn compiled_sparse_jacobian_values() {
    let f = trajectory_fn();
    let (x, u) = trajectory_point();
    let sparse = f.sparse_jacobian(0, 1).unwrap();
    let mut c = sparse.values().compile().unwrap();
    let mut out = vec![0.0; sparse.nnz()];
    c.eval_into(&[&x, &u], &mut [&mut out]).unwrap();
    // d defect_k / d u_k = -DT / 4.
    assert!(close(&out, &[-DT * 0.25; N - 1]));
}

// --- NaN propagation --------------------------------------------------------

#[test]
fn nan_sparsity_diagonal_dense_and_sparse() {
    let diag = nan_sparsity(&[0.0; 3], 3, |x| x.iter().map(|v| v * v).collect()).unwrap();
    assert_eq!(diag, pattern(3, 3, &[(0, 0), (1, 1), (2, 2)]));

    let dense = nan_sparsity(&[0.0; 3], 2, |x| {
        vec![x[0] + x[1] + x[2], x[0] * x[1] * x[2]]
    })
    .unwrap();
    assert_eq!(dense, Sparsity::dense(2, 3));

    let sparse = nan_sparsity(&[0.0; 3], 2, |x| vec![x[0] + x[1], x[2] * 2.0]).unwrap();
    assert_eq!(sparse, pattern(2, 3, &[(0, 0), (0, 1), (1, 2)]));
}

#[test]
fn nan_sparsity_at_reference_point() {
    let sp = nan_sparsity(&[1.0, 2.0, 3.0], 2, |x| vec![x[0] + x[1], x[1] + x[2]]).unwrap();
    assert_eq!(sp, pattern(2, 3, &[(0, 0), (0, 1), (1, 1), (1, 2)]));
}

#[test]
fn nan_sparsity_of_native_model_matches_traced_pattern() {
    let f = Function::trace("blocks", &[("x", 4)], &["y"], |x| vec![blocks(&x[0])]).unwrap();
    let x0 = [0.7, -1.2, 2.0, 0.5];
    assert_eq!(
        nan_sparsity(&x0, 4, blocks).unwrap(),
        f.jacobian_sparsity(0, 0).unwrap()
    );

    let traj = trajectory_fn();
    let (x, u) = trajectory_point();
    let native = nan_sparsity(&x, N - 1, |x| trajectory(x, &u).0).unwrap();
    assert_eq!(native, traj.jacobian_sparsity(0, 0).unwrap());

    // Through the VM too.
    let probed = nan_sparsity(&x0, 4, |x| f.eval(&[x]).unwrap()[0].as_slice().to_vec()).unwrap();
    assert_eq!(probed, f.jacobian_sparsity(0, 0).unwrap());
}

#[test]
fn nan_sparsity_rejects_bad_probes() {
    let id = |x: &[f64]| x.to_vec();
    assert!(matches!(
        nan_sparsity(&[f64::NAN], 1, id),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        nan_sparsity(&[f64::INFINITY], 1, id),
        Err(Error::Invalid(_))
    ));
    // NaN at the reference point would mark every input as a dependency.
    assert!(matches!(
        nan_sparsity(&[0.0], 1, |x| vec![(x[0] / x[0])]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        nan_sparsity(&[0.0, 1.0], 1, id),
        Err(Error::Shape { .. })
    ));
}

#[test]
fn nan_sparsity_misses_dependencies_that_discard_nan() {
    // f64::max ignores a NaN argument, so the probe sees no dependence at
    // all, although y = x[0] here and changes with it.
    let sp = nan_sparsity(&[1.0, 0.0], 1, |x| vec![x[0].max(x[1])]).unwrap();
    assert_eq!(sp.nnz(), 0);
}
