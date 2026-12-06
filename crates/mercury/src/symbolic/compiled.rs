//! `CompiledFunction`: generated C, compiled and called through its C ABI.
//!
//! This is the only module with `unsafe` code. The contract it relies on is
//! CasADi's generated-code ABI: `name(arg, res, iw, w, mem)` reads `arg[i]`
//! (dense input `i`), writes `res[i]` (the nonzeros of output `i` in storage
//! order: every element for a densified function) and uses `iw`/`w` as
//! scratch of the sizes `name_work` reports. Mercury owns all of those
//! buffers.
#![allow(unsafe_code)]

use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use libloading::Library;

use crate::error::expect_len;
use crate::function::to_usize;
use crate::{Error, Function, Matrix, Result, Sparsity};

type CasadiInt = i64;
type EvalFn = unsafe extern "C" fn(
    *const *const f64,
    *mut *mut f64,
    *mut CasadiInt,
    *mut f64,
    std::ffi::c_int,
) -> std::ffi::c_int;
type WorkFn = unsafe extern "C" fn(
    *mut CasadiInt,
    *mut CasadiInt,
    *mut CasadiInt,
    *mut CasadiInt,
) -> std::ffi::c_int;
type CheckoutFn = unsafe extern "C" fn() -> std::ffi::c_int;
type ReleaseFn = unsafe extern "C" fn(std::ffi::c_int);

/// A [`Function`] compiled to native code.
///
/// Evaluation calls the generated C directly with buffers this value owns:
/// no CasADi objects are built per call and [`eval_into`](Self::eval_into)
/// does not allocate. Not `Sync`: each thread needs its own (cheap to make
/// with [`Function::compile`], or share the `Function` and compile per thread).
///
/// ```
/// fn send<T: Send>() {}
/// send::<mercury::CompiledFunction>();
/// ```
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<mercury::CompiledFunction>();
/// ```
pub struct CompiledFunction {
    name: String,
    input_shapes: Vec<(usize, usize)>,
    outputs: Vec<Sparsity>,
    eval: EvalFn,
    release: ReleaseFn,
    mem: std::ffi::c_int,
    arg: Vec<*const f64>,
    res: Vec<*mut f64>,
    iw: Vec<CasadiInt>,
    w: Vec<f64>,
    // Declared last: the library must outlive the function pointers above.
    _library: Library,
}

// SAFETY: the raw pointers in `arg`/`res` are scratch rewritten at the start
// of every call and never dereferenced by Rust; nothing ties them to a thread.
unsafe impl Send for CompiledFunction {}

impl std::fmt::Debug for CompiledFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledFunction")
            .field("name", &self.name)
            .field("input_shapes", &self.input_shapes)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}

impl CompiledFunction {
    pub(crate) fn new(f: &Function) -> Result<Self> {
        let source = f.generate()?;
        let dir = BuildDir::new()?;
        let c_file = dir.path().join(format!("{}.c", f.name()));
        let so_file = dir.path().join(format!("lib{}.so", f.name()));
        std::fs::write(&c_file, source).map_err(|e| compile_err(&c_file, &e))?;
        let compiler = std::env::var("CC").unwrap_or_else(|_| "cc".to_owned());
        let output = Command::new(&compiler)
            .args(["-O3", "-ffp-contract=off", "-fPIC", "-shared", "-o"])
            .arg(&so_file)
            .arg(&c_file)
            .arg("-lm")
            .output()
            .map_err(|e| Error::Compile(format!("cannot run '{compiler}': {e}")))?;
        if !output.status.success() {
            return Err(Error::Compile(format!(
                "'{compiler}' failed on {}:\n{}",
                c_file.display(),
                String::from_utf8_lossy(&output.stderr)
            )));
        }
        // SAFETY: the library is the C file generated above, which has no
        // initializers with side effects.
        let library = unsafe { Library::new(&so_file) }.map_err(|e| compile_err(&so_file, &e))?;
        Self::bind(f, library)
    }

    fn bind(f: &Function, library: Library) -> Result<Self> {
        let name = f.name();
        // SAFETY: the symbol types match CasADi's generated-code ABI with
        // casadi_int = long long and casadi_real = double (the defaults).
        let (eval, work, checkout, release) = unsafe {
            (
                *symbol::<EvalFn>(&library, name)?,
                *symbol::<WorkFn>(&library, &format!("{name}_work"))?,
                *symbol::<CheckoutFn>(&library, &format!("{name}_checkout"))?,
                *symbol::<ReleaseFn>(&library, &format!("{name}_release"))?,
            )
        };
        let (mut arg_len, mut res_len, mut iw_len, mut w_len) = (0, 0, 0, 0);
        // SAFETY: `work` writes four integers through valid pointers.
        let status = unsafe {
            work(
                &raw mut arg_len,
                &raw mut res_len,
                &raw mut iw_len,
                &raw mut w_len,
            )
        };
        if status != 0 {
            return Err(Error::Compile(format!("{name}_work returned {status}")));
        }
        // SAFETY: no arguments; returns a memory slot index or -1.
        let mem = unsafe { checkout() };
        if mem < 0 {
            return Err(Error::Compile(format!("{name}_checkout returned {mem}")));
        }
        let input_shapes = (0..f.n_in()).map(|i| f.input_shape(i)).collect();
        let outputs = (0..f.n_out()).map(|i| f.sparsity_out(i)).collect();
        Ok(Self {
            name: name.to_owned(),
            input_shapes,
            outputs,
            eval,
            release,
            mem,
            arg: vec![std::ptr::null(); to_usize(arg_len).max(f.n_in())],
            res: vec![std::ptr::null_mut(); to_usize(res_len).max(f.n_out())],
            iw: vec![0; to_usize(iw_len)],
            w: vec![0.0; to_usize(w_len)],
            _library: library,
        })
    }

    /// Number of inputs.
    pub const fn n_in(&self) -> usize {
        self.input_shapes.len()
    }

    /// `(rows, cols)` of input `i`; it is read column-major.
    ///
    /// # Panics
    /// If `i >= n_in()`.
    pub fn input_shape(&self, i: usize) -> (usize, usize) {
        self.input_shapes[i]
    }

    /// Number of outputs.
    pub const fn n_out(&self) -> usize {
        self.outputs.len()
    }

    /// `(rows, cols)` of output `i`.
    ///
    /// # Panics
    /// If `i >= n_out()`.
    pub fn output_shape(&self, i: usize) -> (usize, usize) {
        (self.outputs[i].rows(), self.outputs[i].cols())
    }

    /// Pattern of output `i`: dense after [`Function::compile`], the
    /// function's own after [`Function::compile_sparse`].
    ///
    /// # Panics
    /// If `i >= n_out()`.
    pub fn output_sparsity(&self, i: usize) -> &Sparsity {
        &self.outputs[i]
    }

    /// Evaluates into caller-owned buffers, one per output, each holding
    /// that output's [`output_sparsity`](Self::output_sparsity) nonzeros in
    /// storage order: all `rows * cols` elements column-major for a dense
    /// output. Each argument holds its input's `rows * cols` elements
    /// column-major. Does not allocate.
    ///
    /// # Errors
    /// [`Error::Shape`] for wrong counts or lengths, [`Error::Invalid`] if the
    /// generated code reports failure (outputs are then unspecified).
    pub fn eval_into(&mut self, args: &[&[f64]], outputs: &mut [&mut [f64]]) -> Result<()> {
        expect_len(
            || format!("arguments of '{}'", self.name),
            self.n_in(),
            args.len(),
        )?;
        expect_len(
            || format!("outputs of '{}'", self.name),
            self.n_out(),
            outputs.len(),
        )?;
        for (i, (a, (r, c))) in args.iter().zip(&self.input_shapes).enumerate() {
            expect_len(
                || format!("elements of {r}x{c} input {i} of '{}'", self.name),
                r * c,
                a.len(),
            )?;
            self.arg[i] = a.as_ptr();
        }
        for (i, (o, sp)) in outputs.iter_mut().zip(&self.outputs).enumerate() {
            expect_len(
                || {
                    format!(
                        "nonzeros of {}x{} output {i} of '{}'",
                        sp.rows(),
                        sp.cols(),
                        self.name
                    )
                },
                sp.nnz(),
                o.len(),
            )?;
            self.res[i] = o.as_mut_ptr();
        }
        // SAFETY: every pointer the generated code reads or writes is set
        // above to a buffer of the length it expects (checked against the
        // function's signature), and iw/w have the sizes `_work` requested.
        let status = unsafe {
            (self.eval)(
                self.arg.as_ptr(),
                self.res.as_mut_ptr(),
                self.iw.as_mut_ptr(),
                self.w.as_mut_ptr(),
                self.mem,
            )
        };
        if status == 0 {
            Ok(())
        } else {
            Err(Error::Invalid(format!(
                "generated code for '{}' returned {status}",
                self.name
            )))
        }
    }

    /// Evaluates and returns freshly allocated dense outputs, with zeros at
    /// the structural zeros of a sparse output.
    ///
    /// # Errors
    /// As [`eval_into`](Self::eval_into).
    pub fn eval(&mut self, args: &[&[f64]]) -> Result<Vec<Matrix>> {
        let mut data: Vec<Vec<f64>> = self.outputs.iter().map(|sp| vec![0.0; sp.nnz()]).collect();
        let mut views: Vec<&mut [f64]> = data.iter_mut().map(Vec::as_mut_slice).collect();
        self.eval_into(args, &mut views)?;
        data.iter()
            .zip(&self.outputs)
            .map(|(d, sp)| sp.to_dense(d))
            .collect()
    }
}

impl Drop for CompiledFunction {
    fn drop(&mut self) {
        // SAFETY: `mem` came from this library's checkout and is released once.
        unsafe { (self.release)(self.mem) };
    }
}

unsafe fn symbol<'l, T>(library: &'l Library, name: &str) -> Result<libloading::Symbol<'l, T>> {
    // SAFETY: forwarded to the caller, who states the symbol's type.
    unsafe { library.get(name.as_bytes()) }
        .map_err(|e| Error::Compile(format!("missing symbol '{name}': {e}")))
}

fn compile_err(path: &Path, e: &dyn std::fmt::Display) -> Error {
    Error::Compile(format!("{}: {e}", path.display()))
}

/// A private temporary directory, removed when dropped. The loaded library
/// stays mapped after its file is deleted. Created exclusively with mode
/// 0700, so a directory another user placed at the same path is an error
/// rather than a place to swap in their own library.
struct BuildDir(PathBuf);

impl BuildDir {
    fn new() -> Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "mercury-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&path)
            .map_err(|e| compile_err(&path, &e))?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for BuildDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
