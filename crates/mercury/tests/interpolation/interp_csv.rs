//! Interpolation tables read from and written to CSV.

use mercury::Error;
use mercury::interp::{Interpolator, Method};

fn invalid(result: mercury::Result<Interpolator>) -> String {
    match result {
        Err(Error::Invalid(m)) => m,
        other => panic!("expected Error::Invalid, got {other:?}"),
    }
}

#[test]
fn one_dimensional_with_and_without_header() {
    let with = Interpolator::from_csv(
        "throttle,thrust_kN\n0,0\n# comment\n\n0.5, 25\n1.0 ,100\n",
        Method::Linear,
    )
    .unwrap();
    let without = Interpolator::from_csv("0,0\n0.5,25\n1,100\n", Method::Linear).unwrap();
    assert_eq!(with, without);
    assert_eq!(with.grids(), &[vec![0.0, 0.5, 1.0]]);
    assert_eq!(with.values(), &[0.0, 25.0, 100.0]);
}

#[test]
fn two_dimensional_is_column_major() {
    let t = Interpolator::from_csv(",10,20,30\n1,1,2,3\n2,4,5,6\n", Method::Linear).unwrap();
    assert_eq!(t.grids(), &[vec![1.0, 2.0], vec![10.0, 20.0, 30.0]]);
    assert_eq!(t.values(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn round_trip_is_exact() {
    let x: Vec<f64> = (0..7).map(|i| 0.1 * f64::from(i) + 1e-17).collect();
    let y = vec![-1.0 / 3.0, 0.0, 0.1 + 0.2, 7.0];
    let values: Vec<f64> = (0..x.len() * y.len())
        .map(|k| (f64::from(u32::try_from(k).unwrap()) * 0.37).sin() / 3.0)
        .collect();
    let two = Interpolator::new(vec![x.clone(), y], values, Method::BSpline).unwrap();
    let back = Interpolator::from_csv(&two.to_csv().unwrap(), Method::BSpline).unwrap();
    assert_eq!(back, two);

    let one = Interpolator::new(vec![x], (0..7).map(f64::from).collect(), Method::Hermite).unwrap();
    let path = std::env::temp_dir().join(format!("mercury_interp_csv_{}.csv", std::process::id()));
    one.write_csv(&path).unwrap();
    let back = Interpolator::read_csv(&path, Method::Hermite).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(back, one);
}

#[test]
fn three_dimensions_cannot_be_written() {
    let g = vec![0.0, 1.0];
    let t = Interpolator::new(vec![g.clone(), g.clone(), g], vec![0.0; 8], Method::Linear).unwrap();
    assert!(matches!(t.to_csv(), Err(Error::Invalid(_))));
}

#[test]
fn malformed_input_names_line_and_field() {
    let m = invalid(Interpolator::from_csv("x,y\n0,1\n1,oops\n", Method::Linear));
    assert!(m.contains("line 3, field 2") && m.contains("oops"), "{m}");
    let m = invalid(Interpolator::from_csv("0,1\n1,2,3\n", Method::Linear));
    assert!(
        m.contains("line 2") && m.contains("expected 2 fields, got 3"),
        "{m}"
    );
    let m = invalid(Interpolator::from_csv(",1,2\n0,1,2\n1,3\n", Method::Linear));
    assert!(
        m.contains("line 3") && m.contains("expected 3 fields, got 2"),
        "{m}"
    );
    let m = invalid(Interpolator::from_csv(",1,x\n0,1,2\n", Method::Linear));
    assert!(m.contains("line 1, field 3"), "{m}");
    let m = invalid(Interpolator::from_csv("0,1\n1,inf\n", Method::Linear));
    assert!(
        m.contains("line 2, field 2") && m.contains("not finite"),
        "{m}"
    );
    let m = invalid(Interpolator::from_csv(
        "# only a comment\n\n",
        Method::Linear,
    ));
    assert!(m.contains("no data"), "{m}");
    let m = invalid(Interpolator::from_csv("x,y\n", Method::Linear));
    assert!(m.contains("no data"), "{m}");
    // The grid checks of `Interpolator::new` still apply.
    let m = invalid(Interpolator::from_csv("1,0\n0,1\n", Method::Linear));
    assert!(m.contains("strictly increasing"), "{m}");
}

#[test]
fn file_errors() {
    let missing = std::env::temp_dir().join("mercury_interp_csv_does_not_exist.csv");
    match Interpolator::read_csv(&missing, Method::Linear) {
        Err(Error::Io(m)) => assert!(m.contains("does_not_exist"), "{m}"),
        other => panic!("expected Error::Io, got {other:?}"),
    }
    let path = std::env::temp_dir().join(format!("mercury_interp_bad_{}.csv", std::process::id()));
    std::fs::write(&path, "0,1\n1,?\n").unwrap();
    let m = invalid(Interpolator::read_csv(&path, Method::Linear));
    std::fs::remove_file(&path).unwrap();
    assert!(
        m.starts_with(&path.display().to_string()) && m.contains("line 2, field 2"),
        "{m}"
    );
}
