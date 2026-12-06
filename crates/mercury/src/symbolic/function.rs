//! `Function`: a traced model as a CasADi SX function.

use casadi as ca;
use casadi::Matrix as _;

use crate::error::expect_len;
use crate::lock::casadi_lock;
use crate::scalar::{Lane, recast_all};
use crate::{CompiledFunction, Error, Matrix, Result, Scalar, Sym, sym};

/// A model traced once into a CasADi SX graph.
///
/// Inputs and outputs are named matrices, passed and returned column-major;
/// a column vector is the `rows × 1` case. Evaluating it through CasADi's
/// virtual machine ([`eval`](Self::eval)) needs no setup; for repeated
/// evaluation, [`compile`](Self::compile) it to native code.
pub struct Function {
    name: String,
    inner: ca::Function,
    inputs: Vec<ca::SX>,
    outputs: Vec<ca::SX>,
    input_names: Vec<String>,
    output_names: Vec<String>,
}

impl Clone for Function {
    fn clone(&self) -> Self {
        let _lock = casadi_lock();
        Self {
            name: self.name.clone(),
            inner: self.inner.clone(),
            inputs: self.inputs.clone(),
            outputs: self.outputs.clone(),
            input_names: self.input_names.clone(),
            output_names: self.output_names.clone(),
        }
    }
}

impl Drop for Function {
    /// Releases the CasADi objects under the CasADi lock: dropping SX
    /// decrements reference counts that other threads' graphs may share.
    fn drop(&mut self) {
        let _lock = casadi_lock();
        drop(std::mem::take(&mut self.inputs));
        drop(std::mem::take(&mut self.outputs));
        // An empty function holds no shared nodes, so the placeholder is
        // safe to drop after the lock is released.
        drop(std::mem::take(&mut self.inner));
    }
}

impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Function")
            .field("name", &self.name)
            .field("inputs", &self.input_names)
            .field("outputs", &self.output_names)
            .finish_non_exhaustive()
    }
}

/// CasADi's one-line summary, e.g. `drag:(v[2],rho)->(f[2],q) SXFunction`.
impl std::fmt::Display for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.inner.str())
    }
}

impl Function {
    /// Traces `body` into a function.
    ///
    /// `inputs` names each input and gives its length; `body` receives one
    /// `Vec<Sym>` per input and returns one `Vec<Sym>` per name in `outputs`.
    /// Write `body` by calling model code that is generic over [`Scalar`], so
    /// the same code also runs on `f64`.
    ///
    /// ```
    /// use mercury::{Function, Scalar};
    ///
    /// fn energy<T: Scalar>(m: T, v: T) -> T {
    ///     m * v * v * 0.5
    /// }
    ///
    /// let f = Function::trace("energy", &[("m", 1), ("v", 1)], &["e"], |x| {
    ///     vec![vec![energy(x[0][0], x[1][0])]]
    /// })?;
    /// let e = f.eval(&[&[2.0], &[3.0]])?;
    /// assert_eq!(e[0][0], energy(2.0, 3.0));
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for names that are not C identifiers or are
    /// repeated, [`Error::Shape`] if `body` returns the wrong number of
    /// outputs, [`Error::Casadi`] if CasADi rejects the graph.
    pub fn trace(
        name: &str,
        inputs: &[(&str, usize)],
        outputs: &[&str],
        body: impl FnOnce(&[Vec<Sym>]) -> Vec<Vec<Sym>>,
    ) -> Result<Self> {
        let shapes: Vec<(&str, (usize, usize))> =
            inputs.iter().map(|(n, len)| (*n, (*len, 1))).collect();
        Self::trace_impl(name, &shapes, outputs, None, body)
    }

    /// Traces `body` into a function with matrix-shaped inputs and outputs.
    ///
    /// Each input and output is named with its `(rows, cols)`. `body`
    /// receives each input's elements column-major and returns each output's
    /// elements column-major, `rows * cols` of them. [`trace`](Self::trace) is
    /// the column-vector case with output lengths taken from `body`.
    ///
    /// ```
    /// use mercury::{Function, Scalar};
    ///
    /// // Trace of a 2x2 matrix and its transpose.
    /// let f = Function::trace_shaped(
    ///     "tr",
    ///     &[("m", (2, 2))],
    ///     &[("t", (1, 1)), ("mt", (2, 2))],
    ///     |x| {
    ///         let m = &x[0];
    ///         vec![vec![m[0] + m[3]], vec![m[0], m[2], m[1], m[3]]]
    ///     },
    /// )?;
    /// let out = f.eval(&[&[1.0, 2.0, 3.0, 4.0]])?;
    /// assert_eq!(out[0][0], 5.0);
    /// assert_eq!(out[1][(0, 1)], 2.0);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// As [`trace`](Self::trace), plus [`Error::Shape`] if `body` returns an
    /// output with the wrong number of elements.
    pub fn trace_shaped(
        name: &str,
        inputs: &[(&str, (usize, usize))],
        outputs: &[(&str, (usize, usize))],
        body: impl FnOnce(&[Vec<Sym>]) -> Vec<Vec<Sym>>,
    ) -> Result<Self> {
        let names: Vec<&str> = outputs.iter().map(|(n, _)| *n).collect();
        let shapes: Vec<(usize, usize)> = outputs.iter().map(|(_, s)| *s).collect();
        Self::trace_impl(name, inputs, &names, Some(&shapes), body)
    }

    fn trace_impl(
        name: &str,
        inputs: &[(&str, (usize, usize))],
        outputs: &[&str],
        output_shapes: Option<&[(usize, usize)]>,
        body: impl FnOnce(&[Vec<Sym>]) -> Vec<Vec<Sym>>,
    ) -> Result<Self> {
        let _lock = casadi_lock();
        check_identifier("function name", name)?;
        let input_names: Vec<&str> = inputs.iter().map(|(n, _)| *n).collect();
        check_names(&input_names)?;
        check_names(outputs)?;
        let symbols: Vec<ca::SX> = inputs
            .iter()
            .map(|(n, (r, c))| ca::SX::sym_with(*n, to_i64(*r), to_i64(*c)))
            .collect();
        let mut produced = 0;
        let mut exprs = sym::trace(&symbols, |leaves| {
            let out = body(leaves);
            produced = out.len();
            out
        });
        expect_len(
            || format!("outputs returned by the body of '{name}'"),
            outputs.len(),
            produced,
        )?;
        if let Some(shapes) = output_shapes {
            for ((expr, (r, c)), out) in exprs.iter_mut().zip(shapes).zip(outputs) {
                expect_len(
                    || format!("elements of {r}x{c} output '{out}' of '{name}'"),
                    r * c,
                    to_usize(expr.numel()),
                )?;
                *expr = expr.reshape(to_i64(*r), to_i64(*c));
            }
        }
        Self::from_parts(name, symbols, exprs, &input_names, outputs)
    }

    pub(crate) fn from_parts(
        name: &str,
        inputs: Vec<ca::SX>,
        outputs: Vec<ca::SX>,
        input_names: &[&str],
        output_names: &[&str],
    ) -> Result<Self> {
        let inner = ca::catch(|| {
            ca::Function::named(
                name,
                inputs.iter().collect::<Vec<_>>(),
                outputs.iter().collect::<Vec<_>>(),
                input_names.to_vec(),
                output_names.to_vec(),
            )
        })?;
        Ok(Self {
            name: name.to_owned(),
            inner,
            inputs,
            outputs,
            input_names: input_names.iter().map(|s| (*s).to_owned()).collect(),
            output_names: output_names.iter().map(|s| (*s).to_owned()).collect(),
        })
    }

    /// The function's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Number of inputs.
    pub const fn n_in(&self) -> usize {
        self.inputs.len()
    }

    /// Number of outputs.
    pub const fn n_out(&self) -> usize {
        self.outputs.len()
    }

    /// Number of elements of input `i`, `rows * cols`.
    ///
    /// # Panics
    /// If `i >= n_in()`.
    pub fn input_len(&self, i: usize) -> usize {
        let _lock = casadi_lock();
        to_usize(self.inputs[i].numel())
    }

    /// `(rows, cols)` of input `i`.
    ///
    /// # Panics
    /// If `i >= n_in()`.
    pub fn input_shape(&self, i: usize) -> (usize, usize) {
        let _lock = casadi_lock();
        shape(&self.inputs[i])
    }

    /// `(rows, cols)` of output `i`.
    ///
    /// # Panics
    /// If `i >= n_out()`.
    pub fn output_shape(&self, i: usize) -> (usize, usize) {
        let _lock = casadi_lock();
        shape(&self.outputs[i])
    }

    pub(crate) fn input_expr(&self, i: usize) -> &ca::SX {
        &self.inputs[i]
    }

    pub(crate) fn output_expr(&self, i: usize) -> &ca::SX {
        &self.outputs[i]
    }

    /// Input names, in order.
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Output names, in order.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// CasADi's printed form of output `i` in terms of the input names, e.g.
    /// `[(rho*sq(v_0)), (2*v_1)]`, column-major.
    ///
    /// # Errors
    /// [`Error::Invalid`] if there is no output `i`.
    pub fn expression(&self, i: usize) -> Result<String> {
        let _lock = casadi_lock();
        self.outputs
            .get(i)
            .map(ca::SX::str)
            .ok_or_else(|| Error::Invalid(format!("'{}' has no output {i}", self.name)))
    }

    /// The underlying CasADi function, for capabilities Mercury does not wrap.
    ///
    /// Calls on it bypass Mercury's CasADi lock, so make them while no other
    /// thread uses Mercury; see `docs/architecture.md`.
    pub const fn casadi(&self) -> &ca::Function {
        &self.inner
    }

    /// Evaluates numerically through CasADi's virtual machine. Each argument
    /// holds its input's elements column-major.
    ///
    /// # Errors
    /// [`Error::Shape`] for a wrong argument count, or an argument whose
    /// length is not its input's `rows * cols`; [`Error::Casadi`] if
    /// evaluation fails.
    pub fn eval(&self, args: &[&[f64]]) -> Result<Vec<Matrix>> {
        let _lock = casadi_lock();
        self.check_args(args)?;
        let args: Vec<ca::DM> = args
            .iter()
            .zip(&self.inputs)
            .map(|(a, x)| ca::DM::from(a.to_vec()).reshape(x.size1(), x.size2()))
            .collect();
        let out: Vec<ca::DM> = self.inner.call(args)?;
        out.iter().map(dm_to_matrix).collect()
    }

    /// Evaluates on any [`Scalar`]: numerically for `f64`, or as a call node
    /// in the current trace for [`Sym`], so models can be built from
    /// functions without duplicating code. Arguments and outputs are
    /// flattened column-major.
    ///
    /// # Errors
    /// As [`eval`](Self::eval); [`Error::Invalid`] for a `T` other than
    /// `f64` and `Sym`.
    pub fn call<T: Scalar>(&self, args: &[&[T]]) -> Result<Vec<Vec<T>>> {
        match Lane::of::<T>("Function::call")? {
            Lane::Native => {
                let args: Vec<Vec<f64>> = args.iter().map(|a| recast_all(a)).collect();
                let refs: Vec<&[f64]> = args.iter().map(Vec::as_slice).collect();
                let out = self.eval(&refs)?;
                Ok(out.iter().map(|m| recast_all(m.as_slice())).collect())
            }
            Lane::Traced => {
                let args: Vec<Vec<Sym>> = args.iter().map(|a| recast_all(a)).collect();
                let out = self.call_traced(&args)?;
                Ok(out.iter().map(|o| recast_all(o)).collect())
            }
        }
    }

    /// The traced lane of [`call`](Self::call): one call node on the
    /// current trace.
    fn call_traced(&self, args: &[Vec<Sym>]) -> Result<Vec<Vec<Sym>>> {
        expect_len(
            || format!("arguments of '{}'", self.name()),
            self.n_in(),
            args.len(),
        )?;
        let mut columns = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            self.check_input(i, arg.len())?;
            let (r, c) = self.input_shape(i);
            columns.push(Sym::column(arg).reshape(to_i64(r), to_i64(c)));
        }
        let outputs: Vec<ca::SX> = self.inner.eval(columns);
        Ok(outputs.iter().map(Sym::elements).collect())
    }

    /// Jacobian of output `output` with respect to input `input`, as a
    /// function of the same inputs.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices.
    pub fn jacobian(&self, output: usize, input: usize) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        let j = ca::catch(|| ca::jacobian(y, x))?;
        self.derived("jac", output, input, j)
    }

    /// Gradient of the scalar output `output` with respect to input `input`,
    /// shaped like that input, as a function of the same inputs.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or a non-scalar output.
    pub fn gradient(&self, output: usize, input: usize) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        self.require_scalar(output)?;
        let g = ca::catch(|| ca::gradient(y, x))?;
        self.derived("grad", output, input, g)
    }

    /// Hessian of the scalar output `output` with respect to input `input`,
    /// as a function of the same inputs.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or a non-scalar output.
    pub fn hessian(&self, output: usize, input: usize) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        self.require_scalar(output)?;
        let (h, _gradient) = ca::catch(|| ca::hessian(y, x))?;
        self.derived("hess", output, input, h)
    }

    /// Jacobian of output `output` with respect to input `input`, built
    /// from directional derivatives in the given [`AdMode`]: one forward
    /// sweep per input element, or one reverse sweep per output element.
    /// [`ad_mode`](Self::ad_mode) picks the cheaper one. The result is
    /// dense-shaped like [`jacobian`](Self::jacobian): `numel(output) ×
    /// numel(input)`, both vectorized column-major.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices.
    pub fn jacobian_with(&self, output: usize, input: usize, mode: AdMode) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        let (n_in, n_out) = (x.numel(), y.numel());
        // Seed k is the k-th unit vector shaped like the seeded side; CasADi
        // returns the sensitivities side by side, which vectorize column-major.
        let jac = ca::catch(|| match mode {
            AdMode::Forward => {
                let seeds = ca::SX::eye(n_in).reshape(x.size1(), x.size2() * n_in);
                ca::jtimes(y, x, &seeds).reshape(n_out, n_in)
            }
            AdMode::Reverse => {
                let seeds = ca::SX::eye(n_out).reshape(y.size1(), y.size2() * n_out);
                ca::jtimes_with(y, x, &seeds, true, ca::Dict(Vec::new()))
                    .reshape(n_in, n_out)
                    .T()
            }
        })?;
        let kind = match mode {
            AdMode::Forward => "fwd_jac",
            AdMode::Reverse => "adj_jac",
        };
        self.derived(kind, output, input, jac)
    }

    /// The [`AdMode`] that builds the Jacobian of output `output` with
    /// respect to input `input` in fewer sweeps; see [`AdMode::for_block`].
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices.
    pub fn ad_mode(&self, output: usize, input: usize) -> Result<AdMode> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        Ok(AdMode::for_block(to_usize(x.numel()), to_usize(y.numel())))
    }

    /// Jacobian-vector product (forward mode) of output `output` with
    /// respect to input `input`, without forming the Jacobian.
    ///
    /// The result takes the original inputs followed by a seed `v` shaped
    /// like input `input` (named `seed_<input>`) and returns `J v` shaped
    /// like output `output`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or if `seed_<input>`
    /// collides with an existing input name.
    pub fn jvp(&self, output: usize, input: usize) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        let seed_name = format!("seed_{}", self.input_names[input]);
        let v = ca::SX::sym_with(seed_name.as_str(), x.size1(), x.size2());
        let jv = ca::catch(|| ca::jtimes(y, x, &v))?;
        self.derived_with("jvp", output, input, &[(seed_name, v)], jv)
    }

    /// Vector-Jacobian product (reverse mode) of output `output` with
    /// respect to input `input`, without forming the Jacobian.
    ///
    /// The result takes the original inputs followed by a seed `w` shaped
    /// like output `output` (named `seed_<output>`) and returns `Jᵀ w`
    /// shaped like input `input`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or if `seed_<output>`
    /// collides with an existing input name.
    pub fn vjp(&self, output: usize, input: usize) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        let seed_name = format!("seed_{}", self.output_names[output]);
        let w = ca::SX::sym_with(seed_name.as_str(), y.size1(), y.size2());
        let jtw = ca::catch(|| ca::jtimes_with(y, x, &w, true, ca::Dict(Vec::new())))?;
        self.derived_with("vjp", output, input, &[(seed_name, w)], jtw)
    }

    /// Hessian-vector product of the scalar output `output` with respect to
    /// input `input`, by forward-over-reverse differentiation, without
    /// forming the Hessian.
    ///
    /// The result takes the original inputs followed by a direction `v`
    /// shaped like input `input` (named `dir_<input>`) and returns `∇²y v`
    /// shaped like input `input`.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices, a non-scalar output, or
    /// if `dir_<input>` collides with an existing input name.
    pub fn hessian_vector_product(&self, output: usize, input: usize) -> Result<Self> {
        let _lock = casadi_lock();
        let (y, x) = self.pair(output, input)?;
        self.require_scalar(output)?;
        let dir_name = format!("dir_{}", self.input_names[input]);
        let v = ca::SX::sym_with(dir_name.as_str(), x.size1(), x.size2());
        let hv = ca::catch(|| hvp(y, x, &v))?;
        self.derived_with("hvp", output, input, &[(dir_name, v)], hv)
    }

    /// Hessian of the Lagrangian `L = f + λᵀ g` with respect to input
    /// `input`, where `f` is the scalar output `objective` and `g` the output
    /// `constraints`: the matrix an NLP solver asks for.
    ///
    /// The result takes the original inputs followed by multipliers `λ`
    /// shaped like output `constraints` (named `lam_<constraints>`) and
    /// returns the `numel(input) × numel(input)` Hessian.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices, a non-scalar objective,
    /// or if `lam_<constraints>` collides with an existing input name.
    pub fn hessian_lagrangian(
        &self,
        objective: usize,
        constraints: usize,
        input: usize,
    ) -> Result<Self> {
        let _lock = casadi_lock();
        let (lagrangian, x, lam) = self.lagrangian(objective, constraints, input)?;
        let (h, _gradient) = ca::catch(|| ca::hessian(&lagrangian, x))?;
        let out = format!(
            "hess_lag_{}_{}_{}",
            self.output_names[objective], self.output_names[constraints], self.input_names[input]
        );
        self.extended(&out, &[lam], h)
    }

    /// Hessian-vector product of the Lagrangian `L = f + λᵀ g` (see
    /// [`hessian_lagrangian`](Self::hessian_lagrangian)) without forming the
    /// Hessian.
    ///
    /// The result takes the original inputs, then multipliers `λ` shaped
    /// like output `constraints` (named `lam_<constraints>`), then a
    /// direction `v` shaped like input `input` (named `dir_<input>`), and
    /// returns `∇²L v` shaped like input `input`.
    ///
    /// # Errors
    /// As [`hessian_lagrangian`](Self::hessian_lagrangian), and also if
    /// `dir_<input>` collides with an existing input name.
    pub fn lagrangian_hessian_vector_product(
        &self,
        objective: usize,
        constraints: usize,
        input: usize,
    ) -> Result<Self> {
        let _lock = casadi_lock();
        let (lagrangian, x, lam) = self.lagrangian(objective, constraints, input)?;
        let dir_name = format!("dir_{}", self.input_names[input]);
        let v = ca::SX::sym_with(dir_name.as_str(), x.size1(), x.size2());
        let hv = ca::catch(|| hvp(&lagrangian, x, &v))?;
        let out = format!(
            "lag_hvp_{}_{}_{}",
            self.output_names[objective], self.output_names[constraints], self.input_names[input]
        );
        self.extended(&out, &[lam, (dir_name, v)], hv)
    }

    /// The function evaluated on `n` independent cases at once: each input
    /// of shape `(rows, cols)` becomes `(rows, cols * n)`, case `k` in
    /// columns `k * cols ..`, and each output likewise.
    ///
    /// `mode` chooses how [`eval`](Self::eval) runs the cases on CasADi's
    /// virtual machine. Derivatives, [`call`](Self::call) inside a trace and
    /// [`compile`](Self::compile) use the expanded graph, whose Jacobians are
    /// block diagonal across cases.
    ///
    /// ```
    /// use mercury::{Function, Parallelization};
    ///
    /// let sq = Function::trace("sq", &[("x", 1)], &["y"], |x| vec![vec![x[0][0] * x[0][0]]])?;
    /// let many = sq.map(3, Parallelization::Serial)?;
    /// assert_eq!(many.eval(&[&[1.0, 2.0, 3.0]])?[0].as_slice(), &[1.0, 4.0, 9.0]);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] if `n` is zero, [`Error::Casadi`] if CasADi
    /// rejects the map.
    pub fn map(&self, n: usize, mode: Parallelization) -> Result<Self> {
        let _lock = casadi_lock();
        if n == 0 {
            return Err(Error::Invalid(format!(
                "map of '{}': the number of cases must be positive",
                self.name
            )));
        }
        let mapped = ca::catch(|| self.inner.map_with(to_i64(n), mode.casadi_name()))?;
        let inputs: Vec<ca::SX> = self
            .inputs
            .iter()
            .zip(&self.input_names)
            .map(|(x, name)| ca::SX::sym_with(name.as_str(), x.size1(), x.size2() * to_i64(n)))
            .collect();
        let outputs: Vec<ca::SX> = ca::catch(|| mapped.eval(inputs.clone()))?;
        Ok(Self {
            name: mapped.name(),
            inner: mapped,
            inputs,
            outputs,
            input_names: self.input_names.clone(),
            output_names: self.output_names.clone(),
        })
    }

    /// The function in CasADi's serialized form (graph, shapes and names)
    /// behind a header with its length and checksum, so
    /// [`from_bytes`](Self::from_bytes) rejects truncated or altered data
    /// before CasADi parses it.
    ///
    /// # Errors
    /// [`Error::Casadi`] if CasADi cannot serialize the function.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let _lock = casadi_lock();
        let payload = ca::catch(|| self.inner.serialize())?.into_bytes();
        let mut out = format!("{MAGIC} {} {:016x}\n", payload.len(), fnv1a(&payload)).into_bytes();
        out.extend(payload);
        Ok(out)
    }

    /// Reads a function written by [`to_bytes`](Self::to_bytes). Bytes
    /// without Mercury's header are read as a bare CasADi serialization
    /// (such as Metis or CasADi's own `Function::save` writes), with only
    /// CasADi's own checks. The function must evaluate on SX symbols and
    /// use C-identifier names; the result supports everything a traced
    /// function does.
    ///
    /// # Errors
    /// [`Error::Invalid`] for a header whose length or checksum does not
    /// match, or names that are not C identifiers; [`Error::Casadi`] for
    /// data CasADi cannot read or a function it cannot evaluate on SX.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let _lock = casadi_lock();
        let payload = match bytes.strip_prefix(MAGIC.as_bytes()) {
            Some(rest) => unframe(rest)?,
            None => bytes,
        };
        let text = std::str::from_utf8(payload)
            .map_err(|e| Error::Casadi(format!("not a serialized CasADi function: {e}")))?;
        let inner = ca::catch(|| ca::Function::deserialize(text))?;
        Self::from_casadi(inner)
    }

    /// Writes [`to_bytes`](Self::to_bytes) to `path`.
    ///
    /// # Errors
    /// As [`to_bytes`](Self::to_bytes), plus [`Error::Io`] if the file
    /// cannot be written.
    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_bytes()?)
            .map_err(|e| Error::Io(format!("writing {}: {e}", path.display())))
    }

    /// Reads a function saved by [`save`](Self::save).
    ///
    /// # Errors
    /// As [`from_bytes`](Self::from_bytes), plus [`Error::Io`] if the file
    /// cannot be read.
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Io(format!("reading {}: {e}", path.display())))?;
        Self::from_bytes(&bytes)
    }

    /// Wraps a CasADi function, rebuilding its SX expressions by evaluating
    /// it on fresh input symbols.
    pub(crate) fn from_casadi(inner: ca::Function) -> Result<Self> {
        if inner.is_null() {
            return Err(Error::Casadi("no function in the input".to_owned()));
        }
        let name = ca::catch(|| inner.name())?;
        check_identifier("function name", &name)?;
        let input_names = inner.name_in();
        let output_names = inner.name_out();
        check_names(&input_names.iter().map(String::as_str).collect::<Vec<_>>())?;
        check_names(&output_names.iter().map(String::as_str).collect::<Vec<_>>())?;
        let inputs: Vec<ca::SX> = input_names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let i = to_i64(i);
                ca::SX::sym_with(n.as_str(), inner.size1_in(i), inner.size2_in(i))
            })
            .collect();
        if ca::catch(|| inner.has_free())? {
            return Err(Error::Invalid(format!(
                "'{name}' has free variables and cannot be evaluated"
            )));
        }
        let outputs: Vec<ca::SX> = ca::catch(|| inner.eval(inputs.clone()))?;
        Ok(Self {
            name,
            inner,
            inputs,
            outputs,
            input_names,
            output_names,
        })
    }

    /// Compiles the function to native code with the system C compiler and
    /// loads it. Outputs are dense. Compilation takes tens to hundreds of
    /// milliseconds, so do it once at setup.
    ///
    /// # Errors
    /// [`Error::Compile`] if code generation, compilation or loading fails.
    pub fn compile(&self) -> Result<CompiledFunction> {
        CompiledFunction::new(&self.densified()?)
    }

    /// Compiles like [`compile`](Self::compile), but keeps each output's
    /// [`sparsity_out`](Self::sparsity_out): the compiled function writes
    /// only the structural nonzeros, in storage order. Use it for derivative
    /// functions, whose outputs are mostly structural zeros.
    ///
    /// # Errors
    /// [`Error::Compile`] if code generation, compilation or loading fails.
    pub fn compile_sparse(&self) -> Result<CompiledFunction> {
        CompiledFunction::new(self)
    }

    /// Self-contained C source of this function with dense outputs, for
    /// ahead-of-time builds that must not load CasADi at run time.
    ///
    /// # Errors
    /// [`Error::Casadi`] if code generation fails.
    pub fn c_source(&self) -> Result<String> {
        let _lock = casadi_lock();
        self.densified()?.generate()
    }

    /// C source of this function with its outputs as they are.
    pub(crate) fn generate(&self) -> Result<String> {
        let _lock = casadi_lock();
        let source = ca::catch(|| {
            let cg = ca::CodeGenerator::new(format!("{}.c", self.name));
            cg.add(&self.inner);
            cg.dump()
        })?;
        Ok(source)
    }

    /// The same function with every output stored densely, so generated code
    /// writes plain column-major arrays.
    pub(crate) fn densified(&self) -> Result<Self> {
        let _lock = casadi_lock();
        let outputs = self.outputs.iter().map(ca::densify).collect();
        Self::from_parts(
            &self.name,
            self.inputs.clone(),
            outputs,
            &self
                .input_names
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            &self
                .output_names
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )
    }

    pub(crate) fn check_args(&self, args: &[&[f64]]) -> Result<()> {
        expect_len(
            || format!("arguments of '{}'", self.name),
            self.n_in(),
            args.len(),
        )?;
        for (i, a) in args.iter().enumerate() {
            self.check_input(i, a.len())?;
        }
        Ok(())
    }

    /// Checks that `len` elements fill input `i`.
    pub(crate) fn check_input(&self, i: usize, len: usize) -> Result<()> {
        let (r, c) = self.input_shape(i);
        expect_len(
            || {
                format!(
                    "elements of {r}x{c} input '{}' of '{}'",
                    self.input_names[i], self.name
                )
            },
            r * c,
            len,
        )
    }

    pub(crate) fn pair(&self, output: usize, input: usize) -> Result<(&ca::SX, &ca::SX)> {
        let y = self
            .outputs
            .get(output)
            .ok_or_else(|| Error::Invalid(format!("'{}' has no output {output}", self.name)))?;
        let x = self
            .inputs
            .get(input)
            .ok_or_else(|| Error::Invalid(format!("'{}' has no input {input}", self.name)))?;
        Ok((y, x))
    }

    pub(crate) fn require_scalar(&self, output: usize) -> Result<()> {
        if self.output_shape(output) == (1, 1) {
            Ok(())
        } else {
            let (r, c) = self.output_shape(output);
            Err(Error::Invalid(format!(
                "output '{}' of '{}' is {r}x{c}, not scalar",
                self.output_names[output], self.name
            )))
        }
    }

    /// `f + λᵀ g` for objective `f` and constraints `g`, with `λ` a new
    /// symbol named `lam_<constraints>` shaped like `g`.
    fn lagrangian(
        &self,
        objective: usize,
        constraints: usize,
        input: usize,
    ) -> Result<(ca::SX, &ca::SX, (String, ca::SX))> {
        let (f, x) = self.pair(objective, input)?;
        let (g, _) = self.pair(constraints, input)?;
        self.require_scalar(objective)?;
        let lam_name = format!("lam_{}", self.output_names[constraints]);
        let lam = ca::SX::sym_with(lam_name.as_str(), g.size1(), g.size2());
        let lagrangian = ca::catch(|| f + &lam.dot(g))?;
        Ok((lagrangian, x, (lam_name, lam)))
    }

    pub(crate) fn derived(
        &self,
        kind: &str,
        output: usize,
        input: usize,
        expr: ca::SX,
    ) -> Result<Self> {
        self.derived_with(kind, output, input, &[], expr)
    }

    fn derived_with(
        &self,
        kind: &str,
        output: usize,
        input: usize,
        extra_inputs: &[(String, ca::SX)],
        expr: ca::SX,
    ) -> Result<Self> {
        let out = format!(
            "{kind}_{}_{}",
            self.output_names[output], self.input_names[input]
        );
        self.extended(&out, extra_inputs, expr)
    }

    /// A function of this function's inputs followed by `extra_inputs`, with
    /// the single output `expr` named `out`.
    fn extended(&self, out: &str, extra_inputs: &[(String, ca::SX)], expr: ca::SX) -> Result<Self> {
        let mut inputs = self.inputs.clone();
        let mut names: Vec<&str> = self.input_names.iter().map(String::as_str).collect();
        for (name, symbol) in extra_inputs {
            names.push(name);
            inputs.push(symbol.clone());
        }
        check_names(&names)?;
        Self::from_parts(
            &format!("{}_{out}", self.name),
            inputs,
            vec![expr],
            &names,
            &[out],
        )
    }
}

/// How [`Function::map`] evaluates its cases on CasADi's virtual machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parallelization {
    /// One case after another in a loop.
    Serial,
    /// Cases spread over threads (CasADi's `thread` map, which needs no
    /// OpenMP).
    Parallel,
    /// Every case copied into one flat graph.
    Unroll,
}

impl Parallelization {
    const fn casadi_name(self) -> &'static str {
        match self {
            Self::Serial => "serial",
            Self::Parallel => "thread",
            Self::Unroll => "unroll",
        }
    }
}

/// How a Jacobian is assembled from directional derivatives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdMode {
    /// One forward (tangent) sweep per input element.
    Forward,
    /// One reverse (adjoint) sweep per output element.
    Reverse,
}

impl AdMode {
    /// The mode with fewer sweeps for a block with `inputs` input elements
    /// and `outputs` output elements: forward when `inputs <= outputs`,
    /// reverse otherwise.
    pub const fn for_block(inputs: usize, outputs: usize) -> Self {
        if inputs <= outputs {
            Self::Forward
        } else {
            Self::Reverse
        }
    }
}

/// First token of the header [`Function::to_bytes`] writes.
const MAGIC: &str = "mercury-function-v1";

/// The payload after `MAGIC`, once its length and checksum match the
/// header ` <len> <fnv1a hex>\n`.
fn unframe(rest: &[u8]) -> Result<&[u8]> {
    let corrupt = |why: &str| Error::Invalid(format!("corrupt saved function: {why}"));
    let end = rest
        .iter()
        .position(|&b| b == b'\n')
        .ok_or_else(|| corrupt("no header line"))?;
    let header = std::str::from_utf8(&rest[..end]).map_err(|_| corrupt("header is not text"))?;
    let mut fields = header.split_ascii_whitespace();
    let len: usize = fields
        .next()
        .and_then(|f| f.parse().ok())
        .ok_or_else(|| corrupt("no length"))?;
    let hash = fields
        .next()
        .and_then(|f| u64::from_str_radix(f, 16).ok())
        .ok_or_else(|| corrupt("no checksum"))?;
    let payload = &rest[end + 1..];
    if payload.len() != len {
        return Err(corrupt(&format!(
            "{} bytes after the header, expected {len}",
            payload.len()
        )));
    }
    if fnv1a(payload) != hash {
        return Err(corrupt("checksum mismatch"));
    }
    Ok(payload)
}

/// 64-bit FNV-1a: detects truncation and accidental corruption, not tampering.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// `∇²y v` for scalar `y`, shaped like `x`: forward over reverse.
fn hvp(y: &ca::SX, x: &ca::SX, v: &ca::SX) -> ca::SX {
    ca::jtimes(&ca::gradient(y, x), x, v)
}

fn dm_to_matrix(dm: &ca::DM) -> Result<Matrix> {
    let dense = ca::densify(dm);
    Matrix::from_column_major(
        to_usize(dense.size1()),
        to_usize(dense.size2()),
        dense.nonzeros(),
    )
}

pub(crate) fn check_identifier(what: &str, name: &str) -> Result<()> {
    let mut chars = name.chars();
    let valid = chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if valid {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{what} '{name}' is not a C identifier"
        )))
    }
}

fn check_names(names: &[&str]) -> Result<()> {
    for (i, n) in names.iter().enumerate() {
        check_identifier("argument name", n)?;
        if names[..i].contains(n) {
            return Err(Error::Invalid(format!("argument name '{n}' is repeated")));
        }
    }
    Ok(())
}

fn shape(x: &ca::SX) -> (usize, usize) {
    (to_usize(x.size1()), to_usize(x.size2()))
}

pub(crate) fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("length exceeds i64::MAX")
}

pub(crate) fn to_usize(n: i64) -> usize {
    usize::try_from(n).expect("CasADi returned a negative size")
}
