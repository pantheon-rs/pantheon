//! `Function`: a traced model as a CasADi SX function.

use casadi as ca;

use crate::error::expect_len;
use crate::{CompiledFunction, Error, Matrix, Result, Scalar, Sym, sym};

/// A model traced once into a CasADi SX graph.
///
/// Inputs are named column vectors; outputs are named matrices (vectors for
/// traced functions, matrices for derivatives). Evaluating it through CasADi's
/// virtual machine ([`eval`](Self::eval)) needs no setup; for repeated
/// evaluation, [`compile`](Self::compile) it to native code.
#[derive(Clone)]
pub struct Function {
    name: String,
    inner: ca::Function,
    inputs: Vec<ca::SX>,
    outputs: Vec<ca::SX>,
    input_names: Vec<String>,
    output_names: Vec<String>,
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
        check_identifier("function name", name)?;
        let input_names: Vec<&str> = inputs.iter().map(|(n, _)| *n).collect();
        check_names(&input_names)?;
        check_names(outputs)?;
        let symbols: Vec<ca::SX> = inputs
            .iter()
            .map(|(n, len)| ca::SX::sym_with(*n, to_i64(*len), 1))
            .collect();
        let mut produced = 0;
        let exprs = sym::trace(&symbols, |leaves| {
            let out = body(leaves);
            produced = out.len();
            out
        });
        expect_len(
            || format!("outputs returned by the body of '{name}'"),
            outputs.len(),
            produced,
        )?;
        Self::from_parts(name, symbols, exprs, &input_names, outputs)
    }

    fn from_parts(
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

    /// Length of input `i`.
    ///
    /// # Panics
    /// If `i >= n_in()`.
    pub fn input_len(&self, i: usize) -> usize {
        to_usize(self.inputs[i].numel())
    }

    /// `(rows, cols)` of output `i`.
    ///
    /// # Panics
    /// If `i >= n_out()`.
    pub fn output_shape(&self, i: usize) -> (usize, usize) {
        let o = &self.outputs[i];
        (to_usize(o.size1()), to_usize(o.size2()))
    }

    /// Input names, in order.
    pub fn input_names(&self) -> &[String] {
        &self.input_names
    }

    /// Output names, in order.
    pub fn output_names(&self) -> &[String] {
        &self.output_names
    }

    /// The underlying CasADi function, for capabilities Mercury does not wrap.
    pub const fn casadi(&self) -> &ca::Function {
        &self.inner
    }

    /// Evaluates numerically through CasADi's virtual machine.
    ///
    /// # Errors
    /// [`Error::Shape`] for a wrong argument count or length,
    /// [`Error::Casadi`] if evaluation fails.
    pub fn eval(&self, args: &[&[f64]]) -> Result<Vec<Matrix>> {
        self.check_args(args)?;
        let args: Vec<ca::DM> = args.iter().map(|a| ca::DM::from(a.to_vec())).collect();
        let out: Vec<ca::DM> = self.inner.call(args)?;
        out.iter().map(dm_to_matrix).collect()
    }

    /// Evaluates on any [`Scalar`]: numerically for `f64`, or as a call node
    /// in the current trace for [`Sym`], so models can be built from
    /// functions without duplicating code. Outputs are flattened column-major.
    ///
    /// # Errors
    /// As [`eval`](Self::eval).
    pub fn call<T: Scalar>(&self, args: &[&[T]]) -> Result<Vec<Vec<T>>> {
        T::call_function(self, args)
    }

    /// Jacobian of output `output` with respect to input `input`, as a
    /// function of the same inputs.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices.
    pub fn jacobian(&self, output: usize, input: usize) -> Result<Self> {
        let (y, x) = self.pair(output, input)?;
        let j = ca::catch(|| ca::jacobian(y, x))?;
        self.derived("jac", output, input, j)
    }

    /// Gradient of the scalar output `output` with respect to input `input`,
    /// as a column, as a function of the same inputs.
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or a non-scalar output.
    pub fn gradient(&self, output: usize, input: usize) -> Result<Self> {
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
        let (y, x) = self.pair(output, input)?;
        self.require_scalar(output)?;
        let (h, _gradient) = ca::catch(|| ca::hessian(y, x))?;
        self.derived("hess", output, input, h)
    }

    /// Compiles the function to native code with the system C compiler and
    /// loads it. Outputs are dense. Compilation takes tens to hundreds of
    /// milliseconds, so do it once at setup.
    ///
    /// # Errors
    /// [`Error::Compile`] if code generation, compilation or loading fails.
    pub fn compile(&self) -> Result<CompiledFunction> {
        CompiledFunction::new(self)
    }

    /// Self-contained C source of this function with dense outputs, for
    /// ahead-of-time builds that must not load CasADi at run time.
    ///
    /// # Errors
    /// [`Error::Casadi`] if code generation fails.
    pub fn c_source(&self) -> Result<String> {
        let dense = self.densified()?;
        let source = ca::catch(|| {
            let cg = ca::CodeGenerator::new(format!("{}.c", self.name));
            cg.add(&dense.inner);
            cg.dump()
        })?;
        Ok(source)
    }

    /// The same function with every output stored densely, so generated code
    /// writes plain column-major arrays.
    pub(crate) fn densified(&self) -> Result<Self> {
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
            expect_len(
                || format!("input '{}' of '{}'", self.input_names[i], self.name),
                self.input_len(i),
                a.len(),
            )?;
        }
        Ok(())
    }

    fn pair(&self, output: usize, input: usize) -> Result<(&ca::SX, &ca::SX)> {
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

    fn require_scalar(&self, output: usize) -> Result<()> {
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

    fn derived(&self, kind: &str, output: usize, input: usize, expr: ca::SX) -> Result<Self> {
        let out = format!(
            "{kind}_{}_{}",
            self.output_names[output], self.input_names[input]
        );
        Self::from_parts(
            &format!("{}_{out}", self.name),
            self.inputs.clone(),
            vec![expr],
            &self
                .input_names
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            &[out.as_str()],
        )
    }
}

fn dm_to_matrix(dm: &ca::DM) -> Result<Matrix> {
    let dense = ca::densify(dm);
    Matrix::from_column_major(
        to_usize(dense.size1()),
        to_usize(dense.size2()),
        dense.nonzeros(),
    )
}

fn check_identifier(what: &str, name: &str) -> Result<()> {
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

fn to_i64(n: usize) -> i64 {
    i64::try_from(n).expect("length exceeds i64::MAX")
}

pub(crate) fn to_usize(n: i64) -> usize {
    usize::try_from(n).expect("CasADi returned a negative size")
}
