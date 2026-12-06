//! `Sym`: a `Copy` handle to a CasADi SX node in the active trace.
//!
//! CasADi expressions are reference-counted C++ objects, so using them directly
//! forces `.clone()` on every reuse. Mercury keeps the nodes in a per-thread
//! trace frame and hands out `Copy` indices instead, so generic model code is
//! the same text for `f64` and `Sym`. A frame lives for one
//! [`Function::trace`](crate::Function::trace); a `Sym` used outside the trace
//! that created it panics rather than silently reading another graph.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, Sub, SubAssign};

use casadi as ca;
use casadi::Matrix as _;

use atlas::linalg::{LinalgError, SMatrix, SVector};

use crate::function::to_i64;
use crate::{Function, Real, Result, Scalar, error::expect_len};

/// A symbolic scalar: one node of the CasADi SX graph being traced.
///
/// Only exists inside [`Function::trace`](crate::Function::trace). It is
/// `Copy` and deliberately neither `Send` nor `Sync`: nodes belong to the
/// thread's active trace.
///
/// ```compile_fail
/// fn send<T: Send>() {}
/// send::<mercury::Sym>();
/// ```
///
/// ```compile_fail
/// fn sync<T: Sync>() {}
/// sync::<mercury::Sym>();
/// ```
#[derive(Clone, Copy)]
pub struct Sym {
    frame: u64,
    index: u32,
    _thread_bound: PhantomData<*const ()>,
}

struct Frame {
    id: u64,
    nodes: Vec<ca::SX>,
}

thread_local! {
    static FRAMES: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    static NEXT_FRAME: Cell<u64> = const { Cell::new(1) };
}

/// A frame on this thread's stack, removed when dropped (also when the
/// traced closure panics). Removal is by id, so frames dropped out of order,
/// such as two [`Opti`](crate::Opti) problems, leave the others intact.
pub(crate) struct OwnedFrame {
    id: u64,
    _thread_bound: PhantomData<*const ()>,
}

impl OwnedFrame {
    /// Pushes a new, empty frame; it becomes the active frame.
    pub(crate) fn open() -> Self {
        let id = NEXT_FRAME.with(|n| {
            let id = n.get();
            n.set(id + 1);
            id
        });
        FRAMES.with_borrow_mut(|frames| {
            frames.push(Frame {
                id,
                nodes: Vec::new(),
            });
        });
        Self {
            id,
            _thread_bound: PhantomData,
        }
    }

    /// Adds `node` to this frame, which must be the active one.
    ///
    /// # Panics
    /// If another frame (a trace or a newer `Opti`) is active.
    pub(crate) fn push(&self, node: ca::SX) -> Sym {
        let active = FRAMES.with_borrow(|frames| frames.last().map(|f| f.id));
        assert!(
            active == Some(self.id),
            "mercury::Opti used while another trace or Opti is active on this thread"
        );
        push(node)
    }

    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// Whether `s` was created in this frame.
    pub(crate) const fn owns(&self, s: Sym) -> bool {
        s.frame == self.id
    }
}

impl Drop for OwnedFrame {
    fn drop(&mut self) {
        FRAMES.with_borrow_mut(|frames| frames.retain(|f| f.id != self.id));
    }
}

/// Runs `body` with `inputs` as the leaves of a fresh frame and returns its
/// outputs as SX columns. Frames nest: a trace inside a trace gets its own
/// frame, and the outer frame's symbols are rejected in it.
pub(crate) fn trace(
    inputs: &[ca::SX],
    body: impl FnOnce(&[Vec<Sym>]) -> Vec<Vec<Sym>>,
) -> Vec<ca::SX> {
    let _frame = OwnedFrame::open();
    let leaves: Vec<Vec<Sym>> = inputs
        .iter()
        .map(|x| (0..x.numel()).map(|i| push(x.at(i))).collect())
        .collect();
    body(&leaves).iter().map(|out| Sym::column(out)).collect()
}

fn push(node: ca::SX) -> Sym {
    FRAMES.with_borrow_mut(|frames| {
        let frame = frames
            .last_mut()
            .expect("mercury::Sym created outside Function::trace or Opti");
        let index = u32::try_from(frame.nodes.len()).expect("trace exceeds u32::MAX nodes");
        frame.nodes.push(node);
        Sym {
            frame: frame.id,
            index,
            _thread_bound: PhantomData,
        }
    })
}

impl Sym {
    /// Applies `f` to this symbol's node.
    fn with<R>(self, f: impl FnOnce(&ca::SX) -> R) -> R {
        FRAMES.with_borrow(|frames| {
            let frame = frames
                .last()
                .expect("mercury::Sym used outside Function::trace or Opti");
            assert!(
                frame.id == self.frame,
                "mercury::Sym used outside the trace that created it"
            );
            f(&frame.nodes[self.index as usize])
        })
    }

    /// Id of the frame that created this symbol.
    pub(crate) const fn frame_id(self) -> u64 {
        self.frame
    }

    /// Index of this symbol's node in its frame.
    pub(crate) const fn index(self) -> u32 {
        self.index
    }

    pub(crate) fn node(self) -> ca::SX {
        self.with(Clone::clone)
    }

    fn unary(self, f: impl FnOnce(&ca::SX) -> ca::SX) -> Self {
        push(self.with(f))
    }

    fn binary(self, other: Self, f: impl FnOnce(&ca::SX, &ca::SX) -> ca::SX) -> Self {
        let a = self.node();
        push(other.with(|b| f(&a, b)))
    }

    /// Builds a column from symbols of the active trace.
    pub(crate) fn column(values: &[Self]) -> ca::SX {
        if values.is_empty() {
            return ca::SX::zeros_with(0, 1);
        }
        ca::vertcat(values.iter().map(|s| s.node()).collect::<Vec<_>>())
    }

    /// Splits an expression into symbols of the active trace, column-major.
    pub(crate) fn elements(x: &ca::SX) -> Vec<Self> {
        let dense = ca::densify(x);
        (0..dense.numel()).map(|i| push(dense.at(i))).collect()
    }
}

impl fmt::Debug for Sym {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = FRAMES.with_borrow(|frames| {
            frames
                .last()
                .filter(|frame| frame.id == self.frame)
                .map(|frame| frame.nodes[self.index as usize].to_string())
        });
        match text {
            Some(t) => write!(f, "Sym({t})"),
            None => f.write_str("Sym(<inactive trace>)"),
        }
    }
}

/// CasADi's printed form of the expression, e.g. `(x+sin(y))`. Like every
/// use of a `Sym`, valid only inside the trace that created it.
impl fmt::Display for Sym {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.with(ca::SX::str))
    }
}

impl From<f64> for Sym {
    fn from(value: f64) -> Self {
        push(ca::SX::from(value))
    }
}

macro_rules! sym_binop {
    ($($Trait:ident $method:ident $op:tt),*) => {$(
        impl $Trait for Sym {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                self.binary(rhs, |a, b| a $op b)
            }
        }
        impl $Trait<f64> for Sym {
            type Output = Self;
            fn $method(self, rhs: f64) -> Self {
                self.unary(|a| a $op rhs)
            }
        }
        impl $Trait<Sym> for f64 {
            type Output = Sym;
            fn $method(self, rhs: Sym) -> Sym {
                rhs.unary(|b| self $op b)
            }
        }
    )*};
}

sym_binop!(Add add +, Sub sub -, Mul mul *, Div div /);

macro_rules! sym_assign {
    ($($Trait:ident $method:ident $op:tt),*) => {$(
        impl $Trait for Sym {
            fn $method(&mut self, rhs: Self) {
                *self = *self $op rhs;
            }
        }
        impl $Trait<f64> for Sym {
            fn $method(&mut self, rhs: f64) {
                *self = *self $op rhs;
            }
        }
    )*};
}

sym_assign!(AddAssign add_assign +, SubAssign sub_assign -, MulAssign mul_assign *, DivAssign div_assign /);

/// Exists only because nalgebra's `Scalar` bound requires `PartialEq`;
/// calling it panics.
///
/// A `bool` cannot depend on a value that is unknown while tracing, so
/// `a == b` on `Sym` could only compare graph nodes and would silently mean
/// something else than on `f64`. Compare values with [`eq`](crate::eq) and
/// [`ne`](crate::ne) and branch with [`if_else`](crate::if_else). The
/// operations nalgebra builds from arithmetic never call it.
impl PartialEq for Sym {
    fn eq(&self, _: &Self) -> bool {
        panic!(
            "`==` and `!=` on mercury::Sym compare no values: use mercury::eq or \
             mercury::ne for a 1/0 condition and mercury::if_else to branch"
        )
    }
}

impl num_traits::Zero for Sym {
    fn zero() -> Self {
        Self::from(0.0)
    }
    /// Whether the node is the constant zero. Never true for an expression
    /// that only evaluates to zero, so nalgebra merely skips a
    /// multiplication by a literal zero.
    fn is_zero(&self) -> bool {
        self.with(ca::SX::is_zero)
    }
}

impl num_traits::One for Sym {
    fn one() -> Self {
        Self::from(1.0)
    }
}

impl Rem for Sym {
    type Output = Self;
    fn rem(self, rhs: Self) -> Self {
        self.binary(rhs, |a, b| ca::fmod(a, b))
    }
}
impl Rem<f64> for Sym {
    type Output = Self;
    fn rem(self, rhs: f64) -> Self {
        self.unary(|a| ca::fmod(a, ca::SX::from(rhs)))
    }
}
impl Rem<Sym> for f64 {
    type Output = Sym;
    fn rem(self, rhs: Sym) -> Sym {
        rhs.unary(|b| ca::fmod(ca::SX::from(self), b))
    }
}

impl Neg for Sym {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(|a| -a)
    }
}

impl Real for Sym {
    fn sin(self) -> Self {
        self.unary(ca::SX::sin)
    }
    fn cos(self) -> Self {
        self.unary(ca::SX::cos)
    }
    fn tan(self) -> Self {
        self.unary(ca::SX::tan)
    }
    fn asin(self) -> Self {
        self.unary(ca::SX::asin)
    }
    fn acos(self) -> Self {
        self.unary(ca::SX::acos)
    }
    fn atan(self) -> Self {
        self.unary(ca::SX::atan)
    }
    fn atan2(self, x: Self) -> Self {
        self.binary(x, |a, b| ca::atan2(a, b))
    }
    fn sinh(self) -> Self {
        self.unary(ca::SX::sinh)
    }
    fn cosh(self) -> Self {
        self.unary(ca::SX::cosh)
    }
    fn tanh(self) -> Self {
        self.unary(ca::SX::tanh)
    }
    fn asinh(self) -> Self {
        self.unary(|a| ca::asinh(a))
    }
    fn acosh(self) -> Self {
        self.unary(|a| ca::acosh(a))
    }
    fn atanh(self) -> Self {
        self.unary(|a| ca::atanh(a))
    }
    fn exp(self) -> Self {
        self.unary(ca::SX::exp)
    }
    // CasADi has no exp2, log2 or cbrt node. These compositions keep the C
    // library's NaN, ±0 and ±∞ results and agree with it to a few ulp.
    fn exp2(self) -> Self {
        Self::from(2.0).powf(self)
    }
    fn exp_m1(self) -> Self {
        self.unary(|a| ca::expm1(a))
    }
    fn ln(self) -> Self {
        self.unary(ca::SX::log)
    }
    fn ln_1p(self) -> Self {
        self.unary(|a| ca::log1p(a))
    }
    fn log2(self) -> Self {
        self.ln() / std::f64::consts::LN_2
    }
    fn log10(self) -> Self {
        self.unary(|a| ca::log10(a))
    }
    fn sqrt(self) -> Self {
        self.unary(ca::SX::sqrt)
    }
    // pow(a, 1/3) is off by about |ln a| ulp because 1/3 is inexact; one
    // Newton step brings it back to rounding. The step is 0/0 at a = 0 and
    // ∞/∞ at a = ∞, so those (and NaN) keep the pow result, whose value
    // and sign are already right there.
    fn cbrt(self) -> Self {
        let a = self.abs();
        let r = a.powf(Self::from(1.0 / 3.0));
        let newton = r * (2.0 / 3.0) + a / (r * r * 3.0);
        let regular = crate::and(
            crate::gt(a, Self::from(0.0)),
            crate::lt(a, Self::from(f64::INFINITY)),
        );
        crate::if_else(regular, newton, r).copysign(self)
    }
    fn powf(self, e: Self) -> Self {
        self.binary(e, |a, b| ca::power(a, b))
    }
    fn powi(self, n: i32) -> Self {
        self.unary(|a| ca::constpow(a, f64::from(n)))
    }
    fn hypot(self, y: Self) -> Self {
        self.binary(y, |a, b| ca::hypot(a, b))
    }
    fn abs(self) -> Self {
        self.unary(ca::SX::abs)
    }
    fn sign(self) -> Self {
        self.unary(ca::SX::sign)
    }
    fn floor(self) -> Self {
        self.unary(ca::SX::floor)
    }
    fn ceil(self) -> Self {
        self.unary(ca::SX::ceil)
    }
    // CasADi has no round or trunc node. Both work on |x| and restore the
    // sign with copysign, so -0.4 rounds to -0 as in C. Round adds the
    // carry from the exact fraction |x| - floor(|x|) instead of computing
    // floor(|x| + 0.5), which is wrong for 0.49999999999999994 and for odd
    // integers above 2^52. For ±∞ the fraction is NaN and the carry is 0.
    fn round(self) -> Self {
        let a = self.abs();
        let whole = a.floor();
        (whole + crate::ge(a - whole, Self::from(0.5))).copysign(self)
    }
    fn trunc(self) -> Self {
        self.abs().floor().copysign(self)
    }
    fn copysign(self, sign: Self) -> Self {
        self.binary(sign, |a, b| ca::copysign(a, b))
    }
    fn min(self, other: Self) -> Self {
        self.binary(other, |a, b| ca::fmin(a, b))
    }
    fn max(self, other: Self) -> Self {
        self.binary(other, |a, b| ca::fmax(a, b))
    }
    fn less(self, other: Self) -> Self {
        self.binary(other, |a, b| ca::lt(a, b))
    }
    fn less_eq(self, other: Self) -> Self {
        self.binary(other, |a, b| ca::le(a, b))
    }
    fn equal(self, other: Self) -> Self {
        self.binary(other, |a, b| ca::eq(a, b))
    }
    fn select(self, if_true: Self, if_false: Self) -> Self {
        let c = self.node();
        let t = if_true.node();
        push(if_false.with(|e| ca::if_else(&c, &t, e)))
    }
    fn constant(self) -> Option<f64> {
        self.with(|n| n.is_constant().then(|| n.to_double()))
    }
    /// CasADi's `solve`, one operation on the whole matrix: no pivot is
    /// baked into the graph.
    fn linalg_solve<const N: usize, const M: usize>(
        a: &SMatrix<Self, N, N>,
        b: &SMatrix<Self, N, M>,
    ) -> std::result::Result<SMatrix<Self, N, M>, LinalgError> {
        if N == 0 || M == 0 {
            return Ok(SMatrix::zeros());
        }
        let b = ca::reshape(Self::column(b.as_slice()), order(N), order(M));
        let x = ca::solve(square(a), b);
        Ok(SMatrix::from_column_slice(&Self::elements(&x)))
    }
    /// CasADi's `det`.
    fn linalg_det<const N: usize>(a: &SMatrix<Self, N, N>) -> Self {
        if N == 0 {
            return Self::from(1.0);
        }
        push(ca::det(square(a)))
    }
    /// Branch-free closed forms for `N <= 3`.
    fn linalg_eig_symmetric<const N: usize>(
        a: &SMatrix<Self, N, N>,
    ) -> std::result::Result<(SVector<Self, N>, SMatrix<Self, N, N>), LinalgError> {
        crate::eigen::symmetric_closed_form(a)
    }
}

impl Scalar for Sym {
    fn call_function(f: &Function, args: &[&[Self]]) -> Result<Vec<Vec<Self>>> {
        expect_len(
            || format!("arguments of '{}'", f.name()),
            f.n_in(),
            args.len(),
        )?;
        let mut columns = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            f.check_input(i, arg.len())?;
            let (r, c) = f.input_shape(i);
            columns.push(Self::column(arg).reshape(to_i64(r), to_i64(c)));
        }
        let outputs: Vec<ca::SX> = f.casadi().eval(columns);
        Ok(outputs.iter().map(Self::elements).collect())
    }
    fn interpolate(table: &crate::interp::Interpolator, x: &[Self]) -> Self {
        table.eval_dense(x)
    }
    fn interpolate_values(
        table: &crate::interp::Interpolator,
        values: &[Self],
        x: &[Self],
    ) -> crate::Result<Self> {
        table.eval_dense_with(values, x)
    }
}

/// A matrix dimension as CasADi's integer type.
fn order(n: usize) -> i64 {
    i64::try_from(n).expect("matrix dimension fits in i64")
}

/// `a` as a CasADi matrix.
fn square<const N: usize>(a: &SMatrix<Sym, N, N>) -> ca::SX {
    ca::reshape(Sym::column(a.as_slice()), order(N), order(N))
}
