//! Saving and loading functions: round trips keep values, derivatives,
//! compilation, names and shapes; bad input is an error, never a panic.

#![allow(clippy::float_cmp)] // Bit-for-bit agreement is the property under test.

use std::path::PathBuf;

use mercury::{Error, Function, Parallelization, Real, Scalar};

fn drag<T: Scalar>(v: &[T], rho: T) -> Vec<T> {
    let speed = (v[0] * v[0] + v[1] * v[1]).sqrt();
    vec![-v[0] * speed * rho, -v[1] * speed * rho]
}

fn model() -> Function {
    Function::trace_shaped(
        "drag",
        &[("v", (2, 1)), ("rho", (1, 1))],
        &[("f", (2, 1)), ("q", (1, 1))],
        |x| {
            let rho = x[1][0];
            vec![drag(&x[0], rho), vec![(x[0][0] * x[0][0]).exp() * rho]]
        },
    )
    .unwrap()
}

const V: [f64; 2] = [3.0, -4.0];
const RHO: [f64; 1] = [1.2];

fn values(f: &Function) -> Vec<Vec<f64>> {
    f.eval(&[&V, &RHO])
        .unwrap()
        .into_iter()
        .map(mercury::Matrix::into_vec)
        .collect()
}

/// A fresh path in the temp directory, removed on drop.
struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str) -> Self {
        Self(std::env::temp_dir().join(format!(
            "mercury-save-load-{}-{tag}.casadi",
            std::process::id()
        )))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn assert_same(a: &Function, b: &Function) {
    assert_eq!(a.name(), b.name());
    assert_eq!(a.input_names(), b.input_names());
    assert_eq!(a.output_names(), b.output_names());
    for i in 0..a.n_in() {
        assert_eq!(a.input_shape(i), b.input_shape(i));
    }
    for i in 0..a.n_out() {
        assert_eq!(a.output_shape(i), b.output_shape(i));
    }
    assert_eq!(values(a), values(b));
}

#[test]
fn a_model_and_its_jacobian_round_trip() {
    let f = model();
    let jac = f.jacobian(0, 0).unwrap();
    for original in [&f, &jac] {
        let from_bytes = Function::from_bytes(&original.to_bytes().unwrap()).unwrap();
        assert_same(original, &from_bytes);

        let file = TempFile::new(original.name());
        original.save(&file.0).unwrap();
        let loaded = Function::load(&file.0).unwrap();
        assert_same(original, &loaded);
        // A loaded function differentiates and compiles like a traced one.
        assert_eq!(
            values(&loaded.jacobian(0, 0).unwrap()),
            values(&original.jacobian(0, 0).unwrap())
        );
        assert_eq!(
            loaded.compile().unwrap().eval(&[&V, &RHO]).unwrap()[0].as_slice(),
            values(original)[0].as_slice()
        );
    }
}

#[test]
fn loaded_functions_compose_inside_a_trace() {
    let f = Function::from_bytes(&model().to_bytes().unwrap()).unwrap();
    let g = Function::trace("g", &[("v", 2)], &["y"], |x| {
        let rho = [mercury::Sym::from(1.2)];
        let out = f.call(&[&x[0], &rho]).unwrap();
        vec![vec![out[0][0] + out[1][0]]]
    })
    .unwrap();
    let want = values(&model());
    assert_eq!(g.eval(&[&V]).unwrap()[0][0], want[0][0] + want[1][0]);
}

#[test]
fn a_mapped_function_round_trips() {
    let g = model().map(2, Parallelization::Serial).unwrap();
    let loaded = Function::from_bytes(&g.to_bytes().unwrap()).unwrap();
    let args: [&[f64]; 2] = [&[3.0, -4.0, 1.0, 2.0], &[1.2, 0.5]];
    assert_eq!(
        loaded.eval(&args).unwrap()[0].as_slice(),
        g.eval(&args).unwrap()[0].as_slice()
    );
    assert_eq!(loaded.input_shape(0), (2, 2));
}

#[test]
fn corrupt_or_foreign_input_is_an_error() {
    let bytes = model().to_bytes().unwrap();
    for len in [0, 1, 10, 30, bytes.len() / 2, bytes.len() - 1] {
        let r = Function::from_bytes(&bytes[..len]);
        assert!(r.is_err(), "truncated to {len}: {r:?}");
    }
    // One changed byte anywhere in the payload fails the checksum.
    let header = bytes.iter().position(|&b| b == b'\n').unwrap() + 1;
    for at in [header, header + 100, bytes.len() - 1] {
        let mut altered = bytes.clone();
        altered[at] = if altered[at] == b'a' { b'b' } else { b'a' };
        let r = Function::from_bytes(&altered);
        assert!(matches!(r, Err(Error::Invalid(_))), "byte {at}: {r:?}");
    }
    // Without the header the bytes are a bare CasADi serialization.
    let bare = Function::from_bytes(&bytes[header..]).unwrap();
    assert_eq!(values(&bare), values(&model()));
    assert!(matches!(
        Function::from_bytes(b"not a function"),
        Err(Error::Casadi(_))
    ));
    assert!(matches!(
        Function::from_bytes(&[0xff, 0xfe, 0x00]),
        Err(Error::Casadi(_))
    ));

    let file = TempFile::new("truncated");
    std::fs::write(&file.0, &bytes[..bytes.len() / 3]).unwrap();
    assert!(matches!(Function::load(&file.0), Err(Error::Invalid(_))));
    let missing = TempFile::new("missing");
    assert!(matches!(Function::load(&missing.0), Err(Error::Io(_))));
    assert!(matches!(
        model().save(std::env::temp_dir().join("no-such-dir/f.casadi")),
        Err(Error::Io(_))
    ));
}
