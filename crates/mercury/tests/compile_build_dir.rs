//! Its own test binary: it relies on this process compiling nothing before
//! it, so the first build directory name is known.

use mercury::{Error, Function};

#[test]
fn compile_refuses_a_build_directory_that_already_exists() {
    let planted = std::env::temp_dir().join(format!("mercury-{}-0", std::process::id()));
    std::fs::create_dir_all(&planted).unwrap();
    let f = Function::trace("f", &[("x", 1)], &["y"], |x| vec![vec![x[0][0]]]).unwrap();
    let err = f.compile().unwrap_err();
    std::fs::remove_dir_all(&planted).unwrap();
    assert!(matches!(&err, Error::Compile(_)), "{err}");
}
