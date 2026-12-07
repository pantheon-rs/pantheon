//! Quadrature on probability measures, after Metis `test_quadrature.cpp`:
//! rules reproduce distribution moments up to their exact degree, nested
//! rules keep their coarse nodes, and sparse grids match published point
//! counts and integrate total-degree polynomials exactly.

#![allow(clippy::float_cmp)] // Closed-form moments are exact in f64.

use mercury::Error;
use mercury::quadrature::{
    Distribution, QuadratureGrid, QuadratureRule, RuleFamily, SmolyakOptions,
    gauss_from_jacobi_matrix, gauss_kronrod_15, smolyak_sparse_grid, stochastic_quadrature_level,
    stochastic_quadrature_rule, tensor_product_quadrature,
};

const BETA: Distribution = Distribution::Beta {
    alpha: 1.0,
    beta: 2.0,
};
const GAMMA: Distribution = Distribution::Gamma { alpha: 0.0 };

fn expect_moments(rule: &QuadratureRule, dist: Distribution, max_degree: usize, tol: f64) {
    assert_eq!(rule.nodes.len(), rule.weights.len());
    assert!(
        rule.nodes.windows(2).all(|w| w[0] < w[1]),
        "{:?}",
        rule.nodes
    );
    for degree in 0..=max_degree {
        let terms = rule
            .nodes
            .iter()
            .zip(&rule.weights)
            .map(|(x, w)| w * x.powi(i32::try_from(degree).unwrap()));
        let got: f64 = terms.clone().sum();
        // Odd moments vanish; measure their error against the terms' size.
        let scale: f64 = terms.map(f64::abs).sum();
        let want = dist.moment(degree).unwrap();
        assert!(
            (got - want).abs() <= tol * scale.max(1.0),
            "{dist:?} degree {degree}: {got} vs {want}"
        );
    }
}

#[test]
fn moments_match_closed_forms() {
    // Normal: (n-1)!!; uniform on [-1, 1]: 1/(n+1); Gamma(1): n!.
    assert_eq!(Distribution::Normal.moment(6).unwrap(), 15.0);
    assert_eq!(Distribution::Normal.moment(5).unwrap(), 0.0);
    assert_eq!(Distribution::Uniform.moment(4).unwrap(), 0.2);
    assert_eq!(GAMMA.moment(5).unwrap(), 120.0);
    // Beta(1, 1) on [-1, 1] is uniform.
    let flat = Distribution::Beta {
        alpha: 0.0,
        beta: 0.0,
    };
    for n in 0..8 {
        let (a, b) = (
            flat.moment(n).unwrap(),
            Distribution::Uniform.moment(n).unwrap(),
        );
        assert!((a - b).abs() < 1e-14, "{n}: {a} vs {b}");
    }
    // Density ∝ (1-x)(1+x)² on [-1, 1]: mean 1/5.
    assert!((BETA.moment(1).unwrap() - 0.2).abs() < 1e-15);
}

#[test]
fn gauss_rules_are_exact_to_degree_2n_minus_1() {
    for (dist, tol) in [
        (Distribution::Uniform, 1e-13),
        (Distribution::Normal, 1e-11),
        (BETA, 1e-12),
        // alpha + beta = -1 (Chebyshev): removable 0/0s in the recurrence.
        (
            Distribution::Beta {
                alpha: -0.5,
                beta: -0.5,
            },
            1e-12,
        ),
        (GAMMA, 1e-11),
        (Distribution::Gamma { alpha: 1.5 }, 1e-11),
    ] {
        for n in [1, 2, 3, 4, 8] {
            let rule = stochastic_quadrature_rule(dist, n, RuleFamily::Gauss).unwrap();
            assert_eq!((rule.nodes.len(), rule.nested, rule.level), (n, false, n));
            expect_moments(&rule, dist, 2 * n - 1, tol);
        }
    }
}

#[test]
fn golub_welsch_reproduces_gauss_legendre() {
    // Legendre recurrence: b_k = k / sqrt(4k² - 1).
    let off: Vec<f64> = (1..6_u32)
        .map(|k| f64::from(k) / f64::from(4 * k * k - 1).sqrt())
        .collect();
    let (x, w) = gauss_from_jacobi_matrix(&[0.0; 6], &off).unwrap();
    let legendre = stochastic_quadrature_rule(Distribution::Uniform, 6, RuleFamily::Gauss).unwrap();
    for i in 0..6 {
        assert!((x[i] - legendre.nodes[i]).abs() < 1e-14);
        assert!((w[i] - legendre.weights[i]).abs() < 1e-14);
    }
    assert!(matches!(
        gauss_from_jacobi_matrix(&[0.0; 3], &[1.0]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        gauss_from_jacobi_matrix(&[f64::NAN], &[]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn clenshaw_curtis_is_exact_to_degree_n_minus_1_and_nested() {
    for dist in [Distribution::Uniform, BETA] {
        for level in 1..=6 {
            let rule =
                stochastic_quadrature_level(dist, level, RuleFamily::ClenshawCurtis).unwrap();
            let n = rule.nodes.len();
            assert_eq!(
                n,
                if level == 1 {
                    1
                } else {
                    (1 << (level - 1)) + 1
                }
            );
            assert!(rule.nested);
            expect_moments(&rule, dist, n - 1, 1e-12);
        }
        let coarse = stochastic_quadrature_level(dist, 2, RuleFamily::ClenshawCurtis).unwrap();
        let fine = stochastic_quadrature_level(dist, 4, RuleFamily::ClenshawCurtis).unwrap();
        for x in &coarse.nodes {
            assert!(fine.nodes.iter().any(|y| (x - y).abs() < 1e-14), "lost {x}");
        }
    }
    assert!(matches!(
        stochastic_quadrature_rule(Distribution::Normal, 5, RuleFamily::ClenshawCurtis),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn gauss_kronrod_embeds_its_gauss_rule() {
    let k7 =
        stochastic_quadrature_level(Distribution::Uniform, 1, RuleFamily::GaussKronrod15).unwrap();
    let k15 =
        stochastic_quadrature_level(Distribution::Uniform, 2, RuleFamily::GaussKronrod15).unwrap();
    assert_eq!((k7.nodes.len(), k15.nodes.len()), (7, 15));
    expect_moments(&k7, Distribution::Uniform, 13, 1e-15);
    expect_moments(&k15, Distribution::Uniform, 23, 1e-15);
    for x in &k7.nodes {
        assert!(k15.nodes.contains(x));
    }
    let (nodes, kronrod, gauss) = gauss_kronrod_15();
    assert_eq!(nodes.len(), 15);
    assert!((kronrod.iter().sum::<f64>() - 2.0).abs() < 1e-15);
    assert!((gauss.iter().sum::<f64>() - 2.0).abs() < 1e-15);
    for bad in [
        stochastic_quadrature_level(Distribution::Uniform, 3, RuleFamily::GaussKronrod15),
        stochastic_quadrature_rule(Distribution::Uniform, 9, RuleFamily::GaussKronrod15),
        stochastic_quadrature_rule(Distribution::Normal, 7, RuleFamily::GaussKronrod15),
    ] {
        assert!(matches!(bad, Err(Error::Invalid(_))));
    }
}

/// `Σ w Π xⱼ^{eⱼ}` against the product of one-dimensional moments.
fn check_monomial(grid: &QuadratureGrid, dims: &[Distribution], exponents: &[usize], tol: f64) {
    let got: f64 = grid
        .points
        .iter()
        .zip(&grid.weights)
        .map(|(p, w)| {
            w * p
                .iter()
                .zip(exponents)
                .map(|(x, &e)| x.powi(i32::try_from(e).unwrap()))
                .product::<f64>()
        })
        .sum();
    let want: f64 = dims
        .iter()
        .zip(exponents)
        .map(|(d, &e)| d.moment(e).unwrap())
        .product();
    assert!(
        (got - want).abs() <= tol * want.abs().max(1.0),
        "{exponents:?}: {got} vs {want}"
    );
}

/// Every exponent tuple of `d` entries with total at most `max`.
fn exponents(d: usize, max: usize) -> Vec<Vec<usize>> {
    if d == 0 {
        return vec![Vec::new()];
    }
    (0..=max)
        .flat_map(|e| {
            exponents(d - 1, max - e).into_iter().map(move |mut rest| {
                rest.insert(0, e);
                rest
            })
        })
        .collect()
}

#[test]
fn tensor_grids_integrate_products() {
    let dims = [Distribution::Uniform, Distribution::Normal];
    let rules: Vec<_> = dims
        .iter()
        .map(|&d| stochastic_quadrature_rule(d, 3, RuleFamily::Gauss).unwrap())
        .collect();
    let grid = tensor_product_quadrature(&rules).unwrap();
    assert_eq!(grid.points.len(), 9);
    assert_eq!(grid.points[1], vec![rules[0].nodes[0], rules[1].nodes[1]]);
    for e0 in 0..=5 {
        for e1 in 0..=5 {
            check_monomial(&grid, &dims, &[e0, e1], 1e-12);
        }
    }
    assert!(matches!(
        tensor_product_quadrature(&[]),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn clenshaw_curtis_sparse_grids_match_published_counts() {
    // Novak-Ritter Clenshaw-Curtis sparse grids (Gerstner-Griebel tables).
    for (d, counts) in [
        (1, &[1, 3, 5, 9, 17][..]),
        (2, &[1, 5, 13, 29, 65, 145]),
        (3, &[1, 7, 25, 69, 177]),
        (10, &[1, 21, 221]),
    ] {
        let dims = vec![Distribution::Uniform; d];
        let keep_all = SmolyakOptions {
            zero_weight_tolerance: None,
            ..SmolyakOptions::default()
        };
        for (level, &want) in (1..).zip(counts) {
            let grid = smolyak_sparse_grid(&dims, level, &keep_all).unwrap();
            assert_eq!(grid.points.len(), want, "d = {d}, level {level}");
            assert!(grid.nested);
            assert!((grid.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
    // The centre of the 3-D level-2 grid has weight 2 · 2/3 - 2 = 0.
    let dropped =
        smolyak_sparse_grid(&[Distribution::Uniform; 3], 2, &SmolyakOptions::default()).unwrap();
    assert_eq!(dropped.points.len(), 6);
}

#[test]
fn sparse_grids_are_exact_to_total_degree_2l_minus_1() {
    let gauss = SmolyakOptions {
        family: RuleFamily::Gauss,
        ..SmolyakOptions::default()
    };
    // Clenshaw-Curtis on the symmetric ones; Gauss on asymmetric ones.
    for (dims, opts) in [
        (
            vec![Distribution::Uniform, Distribution::Normal],
            SmolyakOptions::default(),
        ),
        (vec![Distribution::Uniform; 3], SmolyakOptions::default()),
        (vec![BETA, GAMMA, Distribution::Normal], gauss),
    ] {
        for level in 1..=4 {
            let grid = smolyak_sparse_grid(&dims, level, &opts).unwrap();
            for e in exponents(dims.len(), 2 * level - 1) {
                check_monomial(&grid, &dims, &e, 1e-10);
            }
        }
    }
    // Metis' mixed-family case: fewer points than the 3 × 5 tensor grid.
    let mixed = smolyak_sparse_grid(
        &[Distribution::Uniform, Distribution::Normal],
        3,
        &SmolyakOptions::default(),
    )
    .unwrap();
    assert!(mixed.points.len() < 15);
    assert!(!mixed.nested);
}

#[test]
fn bad_requests_are_rejected() {
    let opts = SmolyakOptions::default();
    for bad in [
        smolyak_sparse_grid(&[], 2, &opts),
        smolyak_sparse_grid(&[Distribution::Uniform], 0, &opts),
        smolyak_sparse_grid(
            &[Distribution::Uniform],
            2,
            &SmolyakOptions {
                merge_tolerance: 0.0,
                ..opts
            },
        ),
        // An infinite merge tolerance would merge every point into one.
        smolyak_sparse_grid(
            &[Distribution::Uniform],
            2,
            &SmolyakOptions {
                merge_tolerance: f64::INFINITY,
                ..opts
            },
        ),
        smolyak_sparse_grid(
            &[Distribution::Normal],
            2,
            &SmolyakOptions {
                family: RuleFamily::ClenshawCurtis,
                ..opts
            },
        ),
    ] {
        assert!(matches!(bad, Err(Error::Invalid(_))));
    }
    assert!(matches!(
        stochastic_quadrature_rule(Distribution::Uniform, 0, RuleFamily::Gauss),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        stochastic_quadrature_rule(Distribution::Gamma { alpha: -1.0 }, 3, RuleFamily::Gauss),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        Distribution::Beta {
            alpha: -2.0,
            beta: 0.0
        }
        .moment(1),
        Err(Error::Invalid(_))
    ));
    for bad in [
        Distribution::Gamma {
            alpha: f64::INFINITY,
        },
        Distribution::Beta {
            alpha: 0.0,
            beta: f64::INFINITY,
        },
    ] {
        assert!(matches!(bad.moment(1), Err(Error::Invalid(_))), "{bad:?}");
    }
}
