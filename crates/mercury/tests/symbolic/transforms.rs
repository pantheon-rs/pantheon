//! Alias elimination, BLT decomposition and tearing of residual systems.

#![allow(clippy::many_single_char_names)] // f, p, z, r, d as in the math.

use mercury::{Alias, Block, Blt, Error, Function, Real, Scalar, Sparsity, nan_sparsity};

fn pattern(rows: usize, cols: usize, entries: &[(usize, usize)]) -> Sparsity {
    Sparsity::from_triplets(rows, cols, entries).unwrap()
}

/// x1 = x0, x2 = p, sin(x0) + x2 = 2.
fn alias_residual<T: Scalar>(x: &[T], p: T) -> Vec<T> {
    vec![x[0] - x[1], x[2] - p, x[0].sin() + x[2] - 2.0]
}

fn alias_system() -> Function {
    Function::trace("alias_system", &[("x", 3), ("p", 1)], &["r"], |a| {
        vec![alias_residual(&a[0], a[1][0])]
    })
    .unwrap()
}

// --- Ported from Metis test_structural_transforms.cpp ------------------------

#[test]
fn alias_elimination_builds_reduced_residual_and_reconstruction() {
    let alias = alias_system().alias_eliminate(0, 0, 2).unwrap();
    assert_eq!(alias.kept_variables, [0]);
    assert_eq!(alias.eliminated_variables, [1, 2]);
    assert_eq!(alias.kept_residuals, [2]);
    assert_eq!(alias.eliminated_residuals, [0, 1]);
    assert_eq!(
        alias.aliases,
        [
            Alias {
                residual: 0,
                variable: 1
            },
            Alias {
                residual: 1,
                variable: 2
            },
        ]
    );
    assert_eq!(alias.reduced.input_names(), ["x", "p"]);
    assert_eq!(alias.reduced.input_shape(0), (1, 1));

    let x = alias.reconstruct.eval(&[&[1.25], &[0.5]]).unwrap();
    assert_eq!(x[0].as_slice(), &[1.25, 1.25, 0.5]);
    let r = alias.reduced.eval(&[&[1.25], &[0.5]]).unwrap();
    assert_eq!((r[0].rows(), r[0].cols()), (1, 1));
    assert!((r[0][0] - (1.25_f64.sin() - 1.5)).abs() < 1e-12);
}

#[test]
fn blt_finds_independent_and_coupled_blocks() {
    let f = Function::trace("blt_blocks", &[("x", 4)], &["r"], |x| {
        let x = &x[0];
        vec![vec![x[0] - 1.0, x[1] + x[2], x[1] - x[2], x[3] - 3.0]]
    })
    .unwrap();
    let blt = f.block_triangularize(0, 0).unwrap();
    assert_eq!(blt.blocks.len(), 3);
    let coupled: Vec<&Block> = blt.blocks.iter().filter(|b| b.is_coupled()).collect();
    assert_eq!(coupled.len(), 1);
    assert_eq!(coupled[0].variables, [1, 2]);
    let mut residuals = coupled[0].residuals.clone();
    residuals.sort_unstable();
    assert_eq!(residuals, [1, 2]);
    assert_eq!(coupled[0].tears.len(), 1);
    for (v, r) in [(0, 0), (3, 3)] {
        assert!(
            blt.blocks
                .iter()
                .any(|b| b.variables == [v] && b.residuals == [r])
        );
    }
}

#[test]
fn tearing_breaks_a_simple_cycle_with_one_variable() {
    let f = Function::trace("cycle", &[("x", 3)], &["r"], |x| {
        let x = &x[0];
        vec![vec![x[0] + x[1], x[1] + x[2], x[2] + x[0]]]
    })
    .unwrap();
    let blt = f.block_triangularize(0, 0).unwrap();
    assert_eq!(blt.blocks.len(), 1);
    assert!(blt.blocks[0].is_coupled());
    assert_eq!(blt.blocks[0].tears.len(), 1);
    assert!(blt.blocks[0].tears[0] < 3);
}

#[test]
fn structural_analysis_eliminates_aliases_before_blt() {
    let analysis = alias_system().structural_analysis(0, 0, 2).unwrap();
    assert_eq!(analysis.aliases.kept_variables, [0]);
    assert_eq!(analysis.aliases.kept_residuals, [2]);
    assert_eq!(
        analysis.blt.blocks,
        [Block {
            residuals: vec![0],
            variables: vec![0],
            tears: vec![],
        }]
    );
    let r = analysis.aliases.reduced.eval(&[&[1.4], &[0.45]]).unwrap();
    assert!((r[0][0] - (1.4_f64.sin() - 1.55)).abs() < 1e-12);
}

// --- Equivalence after elimination ------------------------------------------

/// A chain with aliases and one nonlinear coupled pair:
/// x0 = 2 - x3, x1 = -x0 + 1, x2³ + x3 = 4, x3 + x2 = p.
fn chain<T: Scalar>(x: &[T], p: T) -> Vec<T> {
    vec![
        x[0] + x[3] - 2.0,
        x[1] + x[0] - 1.0,
        x[2] * x[2] * x[2] + x[3] - 4.0,
        x[3] + x[2] - p,
    ]
}

#[test]
fn reduced_solution_reconstructs_a_solution_of_the_original_system() {
    let f = Function::trace("chain", &[("x", 4), ("p", 1)], &["r"], |a| {
        vec![chain(&a[0], a[1][0])]
    })
    .unwrap();
    let alias = f.alias_eliminate(0, 0, 2).unwrap();
    // Rows 0, 1 and 3 are aliases; only the cubic remains.
    assert_eq!(alias.kept_residuals, [2]);
    assert_eq!(alias.kept_variables.len(), 1);

    // Newton on the one-variable reduced system.
    let p = 3.0;
    let jac = alias.reduced.jacobian(0, 0).unwrap();
    let mut z = 1.0;
    for _ in 0..50 {
        let r = alias.reduced.eval(&[&[z], &[p]]).unwrap()[0][0];
        let d = jac.eval(&[&[z], &[p]]).unwrap()[0][0];
        z -= r / d;
    }
    let x = alias.reconstruct.eval(&[&[z], &[p]]).unwrap();
    let full = f.eval(&[x[0].as_slice(), &[p]]).unwrap();
    assert!(
        full[0].as_slice().iter().all(|r| r.abs() < 1e-10),
        "{full:?}"
    );
    // And natively, with the same model code.
    assert!(chain(x[0].as_slice(), p).iter().all(|r| r.abs() < 1e-10));
}

#[test]
fn nonlinear_and_parameter_coefficient_rows_are_not_aliases() {
    let f = Function::trace("not_alias", &[("x", 2), ("k", 1)], &["r"], |a| {
        let (x, k) = (&a[0], a[1][0]);
        vec![vec![x[0] * x[1] - 1.0, x[0] * k - x[1]]]
    })
    .unwrap();
    let alias = f.alias_eliminate(0, 0, 2).unwrap();
    assert!(alias.aliases.is_empty());
    assert_eq!(alias.kept_variables, [0, 1]);
}

#[test]
fn max_terms_limits_which_rows_count_as_aliases() {
    // x0 + x1 + x2 = 1 has three terms.
    let f = Function::trace("terms", &[("x", 3)], &["r"], |x| {
        let x = &x[0];
        vec![vec![x[0] + x[1] + x[2] - 1.0, x[0] * x[1], x[1] * x[2]]]
    })
    .unwrap();
    assert!(f.alias_eliminate(0, 0, 2).unwrap().aliases.is_empty());
    let wide = f.alias_eliminate(0, 0, 3).unwrap();
    assert_eq!(wide.eliminated_variables, [2]);
    assert!(matches!(f.alias_eliminate(0, 0, 0), Err(Error::Invalid(_))));
}

// --- BLT on hand-checked patterns -------------------------------------------

#[test]
fn blocks_come_in_solve_order() {
    // r0(x2), r1(x0, x2), r2(x0, x1): solve x2, then x0, then x1.
    let blt = pattern(3, 3, &[(0, 2), (1, 0), (1, 2), (2, 0), (2, 1)])
        .block_triangularize()
        .unwrap();
    let order: Vec<_> = blt
        .blocks
        .iter()
        .map(|b| (b.residuals[0], b.variables[0]))
        .collect();
    assert_eq!(order, [(0, 2), (1, 0), (2, 1)]);
    assert_eq!(blt.row_permutation(), [0, 1, 2]);
    assert_eq!(blt.column_permutation(), [2, 0, 1]);
    assert_block_lower_triangular(&blt);
}

/// Every residual involves only variables of its own block or earlier ones.
fn assert_block_lower_triangular(blt: &Blt) {
    let n = blt.incidence.cols();
    let (mut block_of_row, mut block_of_col) = (vec![0; n], vec![0; n]);
    for (k, b) in blt.blocks.iter().enumerate() {
        for &r in &b.residuals {
            block_of_row[r] = k;
        }
        for &v in &b.variables {
            block_of_col[v] = k;
        }
    }
    for (r, c) in blt.incidence.triplets() {
        assert!(block_of_col[c] <= block_of_row[r], "({r}, {c})");
    }
}

#[test]
fn block_structure_of_a_two_stage_system() {
    // Stage A: x0, x1 coupled. Stage B: x2, x3 coupled, and reading x1.
    let f = Function::trace("stages", &[("x", 4)], &["r"], |x| {
        let x = &x[0];
        vec![vec![
            x[2] * x[3] - x[1],
            x[0] + x[1].exp(),
            x[0] - x[1] * 2.0,
            x[3] - x[2].sin(),
        ]]
    })
    .unwrap();
    let blt = f.block_triangularize(0, 0).unwrap();
    assert_block_lower_triangular(&blt);
    assert_eq!(blt.blocks.len(), 2);
    assert_eq!(blt.blocks[0].variables, [0, 1]);
    assert_eq!(blt.blocks[1].variables, [2, 3]);
    let mut stage_b = blt.blocks[1].residuals.clone();
    stage_b.sort_unstable();
    assert_eq!(stage_b, [0, 3]);
    // Each residual is matched to a variable it contains.
    for b in &blt.blocks {
        for (&r, &v) in b.residuals.iter().zip(&b.variables) {
            assert!(blt.incidence.has_nz(r, v));
        }
        assert_eq!(b.tears.len(), 1);
    }
}

#[test]
fn tearing_leaves_an_acyclic_remainder() {
    // A 5-cycle with a chord: one tear on the chord's endpoint breaks both.
    let mut entries: Vec<_> = (0..5).flat_map(|i| [(i, i), (i, (i + 1) % 5)]).collect();
    entries.push((2, 0));
    let blt = pattern(5, 5, &entries).block_triangularize().unwrap();
    assert_eq!(blt.blocks.len(), 1);
    let tears = &blt.blocks[0].tears;
    assert!(!tears.is_empty() && tears.len() <= 2, "{tears:?}");
}

#[test]
fn blt_rejects_rectangular_and_singular_systems() {
    assert!(matches!(
        Sparsity::dense(2, 3).block_triangularize(),
        Err(Error::Invalid(_))
    ));
    // Two residuals that only see x0.
    assert!(matches!(
        pattern(2, 2, &[(0, 0), (1, 0)]).block_triangularize(),
        Err(Error::Invalid(_))
    ));
    let f = Function::trace("rect", &[("x", 2)], &["r"], |x| {
        vec![vec![x[0][0] + x[0][1]]]
    })
    .unwrap();
    assert!(matches!(
        f.block_triangularize(0, 0),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.block_triangularize(1, 0),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn blt_of_a_long_chain_does_not_recurse() {
    // r_k = x_k - x_{k-1}: 50,000 single blocks in order.
    let n: usize = 50_000;
    let entries: Vec<_> = (0..n)
        .flat_map(|k| [(k, k), (k, k.saturating_sub(1))])
        .collect();
    let blt = pattern(n, n, &entries).block_triangularize().unwrap();
    assert_eq!(blt.blocks.len(), n);
    assert!(
        blt.blocks
            .iter()
            .enumerate()
            .all(|(k, b)| b.variables == [k])
    );
}

// --- Native vs traced -------------------------------------------------------

#[test]
fn blt_from_native_probe_matches_traced() {
    let traced = Function::trace("chain", &[("x", 4), ("p", 1)], &["r"], |a| {
        vec![chain(&a[0], a[1][0])]
    })
    .unwrap()
    .block_triangularize(0, 0)
    .unwrap();
    let x0 = [0.4, 0.3, 1.2, -0.7];
    let native = nan_sparsity(&x0, 4, |x| chain(x, 3.0))
        .unwrap()
        .block_triangularize()
        .unwrap();
    assert_eq!(native, traced);
}
