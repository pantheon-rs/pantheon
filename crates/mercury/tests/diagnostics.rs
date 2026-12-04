//! Structural rank and structural observability/identifiability diagnostics.

use mercury::{
    DeficiencyGroup, Error, Function, Property, Scalar, Sparsity, StructuralReport, nan_sparsity,
};

fn pattern(rows: usize, cols: usize, entries: &[(usize, usize)]) -> Sparsity {
    Sparsity::from_triplets(rows, cols, entries).unwrap()
}

fn has_message(report: &StructuralReport, needle: &str) -> bool {
    report.issues.iter().any(|i| i.message.contains(needle))
}

// --- Structural rank --------------------------------------------------------

#[test]
fn structural_rank_of_small_patterns() {
    assert_eq!(Sparsity::dense(0, 0).structural_rank(), 0);
    assert_eq!(Sparsity::dense(3, 5).structural_rank(), 3);
    assert_eq!(
        pattern(3, 3, &[(0, 0), (1, 1), (2, 2)]).structural_rank(),
        3
    );
    // Two rows that both only touch column 0.
    assert_eq!(pattern(2, 2, &[(0, 0), (1, 0)]).structural_rank(), 1);
    // A greedy matching (0-0, then 1 stuck) needs an augmenting path.
    assert_eq!(
        pattern(2, 2, &[(0, 0), (1, 0), (0, 1)]).structural_rank(),
        2
    );
}

#[test]
fn structural_rank_of_a_long_chain_needs_long_augmenting_paths() {
    // Column c touches rows c and c + 1, and the last row only touches
    // column 0: matching column 0 last forces one path through every column.
    let n = 20_000;
    let mut entries: Vec<_> = (0..n).flat_map(|c| [(c, c), (c + 1, c)]).collect();
    entries.push((n, 0));
    let sp = pattern(n + 1, n, &entries);
    assert_eq!(sp.structural_rank(), n);
}

// --- Ported from Metis test_diagnostics.cpp ---------------------------------

#[test]
fn observability_detects_zero_sensitivity_state() {
    let f = Function::trace("observe_subset", &[("x", 3)], &["y"], |x| {
        let x = &x[0];
        vec![vec![x[0] + x[1], x[1]]]
    })
    .unwrap();
    let r = f.structural_observability(0, &[]).unwrap();
    assert_eq!((r.n_variables(), r.n_outputs()), (3, 2));
    assert_eq!((r.structural_rank, r.rank_deficiency()), (2, 1));
    assert_eq!(r.zero_sensitivity, [2]);
    assert_eq!(r.deficient, [2]);
    assert!(r.groups.is_empty());
    assert!(!r.full_rank());
    assert_eq!(r.issues.len(), 1);
    assert_eq!(r.issues[0].variables, [2]);
    assert!(has_message(&r, "no structural dependence on x[2]"));
    assert!(has_message(&r, "add sensors"));
}

#[test]
fn identifiability_flags_coupled_parameter_group() {
    let f = Function::trace("identify_group", &[("x", 1), ("p", 3)], &["y"], |a| {
        let (x, p) = (a[0][0], &a[1]);
        vec![vec![p[0] + p[1] + x, p[1] + p[2]]]
    })
    .unwrap();
    let r = f.structural_identifiability(1, &[]).unwrap();
    assert_eq!((r.structural_rank, r.rank_deficiency()), (2, 1));
    assert!(r.zero_sensitivity.is_empty());
    assert_eq!(r.deficient, [0, 1, 2]);
    assert_eq!(
        r.groups,
        [DeficiencyGroup {
            variables: vec![0, 1, 2],
            outputs: vec![0, 1],
        }]
    );
    assert_eq!(r.groups[0].structural_rank(), 2);
    assert_eq!(r.groups[0].rank_deficiency(), 1);
    assert_eq!(r.issues.len(), 1);
    assert_eq!(r.issues[0].variables, [0, 1, 2]);
    assert_eq!(r.issues[0].outputs, [0, 1]);
    assert!(has_message(
        &r,
        "structural rank 2 for 3 parameters in {p[0], p[1], p[2]}"
    ));
    assert!(has_message(&r, "{y[0], y[1]}"));
    assert!(has_message(&r, "constrain/fix"));
}

#[test]
fn observability_respects_selected_outputs() {
    let f = Function::trace("output_subset", &[("x", 2)], &["y0", "y1"], |x| {
        vec![vec![x[0][0]], vec![x[0][1]]]
    })
    .unwrap();
    let r = f.structural_observability(0, &[0]).unwrap();
    assert_eq!(r.output_labels, ["y0"]);
    assert_eq!((r.n_outputs(), r.structural_rank), (1, 1));
    assert_eq!(r.zero_sensitivity, [1]);
    assert_eq!(r.deficient, [1]);

    let both = f.structural_observability(0, &[1, 0]).unwrap();
    assert!(both.full_rank());
    assert_eq!(both.output_labels, ["y1", "y0"]);
}

#[test]
fn combined_diagnostics_report_both_analyses() {
    let f = Function::trace("combined", &[("x", 2), ("p", 2)], &["y"], |a| {
        let (x, p) = (&a[0], &a[1]);
        vec![vec![x[0], x[1] + p[0]]]
    })
    .unwrap();
    let report = f.structural_diagnostics(Some(0), Some(1), &[]).unwrap();
    let obs = report.observability.as_ref().unwrap();
    let id = report.identifiability.as_ref().unwrap();
    assert!(obs.full_rank());
    assert_eq!(obs.structural_rank, 2);
    assert!(!id.full_rank());
    assert_eq!(id.zero_sensitivity, [1]);
    assert!(report.has_deficiency());
    let text = report.to_string();
    assert!(text.contains("structural observability: 2 states from 2 outputs, rank 2 (full)"));
    assert!(text.contains("structural identifiability: 2 parameters from 2 outputs, rank 1"));
    assert!(text.contains("p[1]"));

    let only_states = f.structural_diagnostics(Some(0), None, &[]).unwrap();
    assert!(only_states.identifiability.is_none());
    assert!(!only_states.has_deficiency());
}

#[test]
fn diagnostics_require_an_analysis_and_valid_indices() {
    let f = Function::trace("id", &[("x", 1)], &["y"], |x| vec![x[0].clone()]).unwrap();
    assert!(matches!(
        f.structural_diagnostics(None, None, &[]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.structural_observability(1, &[]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.structural_observability(0, &[1]),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.structural_observability(0, &[0, 0]),
        Err(Error::Invalid(_))
    ));
}

// --- Known systems ----------------------------------------------------------

/// A mass-spring chain `x = [p0, v0, p1, v1]` with sensors.
fn chain_measurements<T: Scalar>(x: &[T], measure_p1: bool) -> Vec<T> {
    let (p0, v0, p1, v1) = (x[0], x[1], x[2], x[3]);
    // One explicit step of the dynamics, so velocities enter the outputs
    // through the positions, plus a direct position sensor.
    let dt = 0.1;
    let pos_next = p0 + v0 * dt;
    let vel_next = v0 + (p1 - p0) * dt;
    let mut y = vec![p0, pos_next, vel_next];
    if measure_p1 {
        y.push(p1 + v1 * dt);
    }
    y
}

#[test]
fn chain_observable_with_second_sensor_and_names_deficient_states_without() {
    let observed = Function::trace("chain", &[("x", 4)], &["y"], |x| {
        vec![chain_measurements(&x[0], true)]
    })
    .unwrap();
    assert!(
        observed
            .structural_observability(0, &[])
            .unwrap()
            .full_rank()
    );

    let blind = Function::trace("chain", &[("x", 4)], &["y"], |x| {
        vec![chain_measurements(&x[0], false)]
    })
    .unwrap();
    let r = blind.structural_observability(0, &[]).unwrap();
    // v1 enters no output at all; p1 enters only through vel_next, which p0
    // and v0 also need, but p0 and v0 are pinned by y0 and pos_next.
    assert_eq!(r.zero_sensitivity, [3]);
    assert_eq!(r.rank_deficiency(), 1);
    assert_eq!(r.deficient, [3]);
    assert!(r.to_string().contains("x[3]"));
}

#[test]
fn only_the_undetermined_part_of_a_component_is_deficient() {
    // y0 = x0 pins x0. y1 = x0 + x1 + x2 cannot separate x1 from x2. All
    // three share one connected component, but x0 is determined.
    let f = Function::trace("partial", &[("x", 3)], &["y"], |x| {
        let x = &x[0];
        vec![vec![x[0], x[0] + x[1] + x[2]]]
    })
    .unwrap();
    let r = f.structural_observability(0, &[]).unwrap();
    assert_eq!(r.deficient, [1, 2]);
    assert_eq!(
        r.groups,
        [DeficiencyGroup {
            variables: vec![1, 2],
            outputs: vec![1],
        }]
    );
}

#[test]
fn independent_deficient_groups_are_reported_separately() {
    let sp = pattern(2, 4, &[(0, 0), (0, 1), (1, 2), (1, 3)]);
    let labels = |p: &str, n: usize| (0..n).map(|i| format!("{p}{i}")).collect();
    let r = StructuralReport::from_sparsity(
        Property::Observability,
        sp,
        labels("x", 4),
        labels("y", 2),
    )
    .unwrap();
    assert_eq!(r.rank_deficiency(), 2);
    assert_eq!(r.groups.len(), 2);
    assert_eq!(r.groups[0].variables, [0, 1]);
    assert_eq!(r.groups[1].variables, [2, 3]);
    assert_eq!(r.issues.len(), 2);
}

#[test]
fn matrix_inputs_and_outputs_get_element_labels() {
    let f = Function::trace_shaped(
        "m",
        &[("a", (2, 2)), ("s", (1, 1))],
        &[("y", (2, 2))],
        |x| vec![x[0].iter().map(|&v| v * x[1][0]).collect()],
    )
    .unwrap();
    let r = f.structural_observability(0, &[]).unwrap();
    assert_eq!(r.variable_labels, ["a(0,0)", "a(1,0)", "a(0,1)", "a(1,1)"]);
    assert_eq!(r.output_labels, ["y(0,0)", "y(1,0)", "y(0,1)", "y(1,1)"]);
    assert!(r.full_rank());
    let s = f.structural_identifiability(1, &[]).unwrap();
    assert_eq!(s.variable_labels, ["s"]);
}

#[test]
fn from_sparsity_checks_label_counts() {
    assert!(matches!(
        StructuralReport::from_sparsity(
            Property::Identifiability,
            Sparsity::dense(1, 2),
            vec!["a".into()],
            vec!["y".into()],
        ),
        Err(Error::Shape { .. })
    ));
}

// --- Native vs traced -------------------------------------------------------

#[test]
fn native_probe_and_traced_model_give_the_same_report() {
    let traced = Function::trace("chain", &[("x", 4)], &["y"], |x| {
        vec![chain_measurements(&x[0], false)]
    })
    .unwrap()
    .structural_observability(0, &[])
    .unwrap();
    let x0 = [0.3, -0.2, 1.1, 0.4];
    let probed = nan_sparsity(&x0, 3, |x| chain_measurements(x, false)).unwrap();
    let native = StructuralReport::from_sparsity(
        Property::Observability,
        probed,
        traced.variable_labels.clone(),
        traced.output_labels.clone(),
    )
    .unwrap();
    assert_eq!(native, traced);
}
