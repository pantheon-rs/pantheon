//! Tracing, evaluating, cloning and dropping functions on many threads at
//! once. CasADi's global state is not thread-safe, so before Mercury
//! serialized its CasADi calls this crashed (SIGSEGV or SIGABRT) in about
//! half of all runs.

use mercury::testing::{Model, Options, assert_dual_mode};
use mercury::{Function, Scalar, if_else, lt};

/// Many constants, comparisons and branches: each allocates sparsity
/// patterns and touches shared SX nodes.
struct Busy;

impl Model for Busy {
    fn eval<T: Scalar>(&self, x: &[T]) -> Vec<T> {
        let mut y = x[0];
        for i in 0..50 {
            y = if_else(lt(y, T::from(f64::from(i))), y * 0.5, y + 1.0);
        }
        vec![y, x[0].sin()]
    }
}

#[test]
fn concurrent_use_is_safe() {
    let threads: Vec<_> = (0..8)
        .map(|_| {
            std::thread::spawn(|| {
                for _ in 0..50 {
                    assert_dual_mode(&Busy, &[&[0.3], &[2.0]], &Options::default());
                    let f =
                        Function::trace("busy", &[("x", 1)], &["y"], |x| vec![Busy.eval(&x[0])])
                            .unwrap();
                    let g = f.clone();
                    drop(f);
                    let y = g.eval(&[&[0.3]]).unwrap();
                    assert_eq!(y[0].as_slice(), Busy.eval(&[0.3]).as_slice());
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
}
