//! Mercury's error type.

use std::fmt;

/// Result alias used throughout Mercury.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can fail at Mercury's boundaries.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// CasADi rejected an operation; the message is CasADi's own.
    Casadi(String),
    /// An argument had the wrong number of elements or arguments.
    Shape {
        /// What was being checked, e.g. `"input 0 of 'flight'"`.
        what: String,
        /// Expected element or argument count.
        expected: usize,
        /// Count that was supplied.
        got: usize,
    },
    /// A request that is well-formed but not meaningful, e.g. the gradient of
    /// a vector output.
    Invalid(String),
    /// A dense solve or eigen-decomposition from
    /// [`linalg`](crate::linalg) failed.
    Linalg(atlas::linalg::LinalgError),
    /// Generating, compiling or loading native code failed.
    Compile(String),
    /// A solver ran but did not report success; its statistics say why.
    Solve(Box<crate::opti::SolveStats>),
    /// Reading or writing a file failed; the message names the file.
    Io(String),
    /// A numerical integration stopped before it was done.
    Integration {
        /// Where it stopped: the time the last accepted step reached, or
        /// for a definite integral the abscissa concerned.
        t: f64,
        /// Why it stopped.
        reason: String,
    },
    /// A root solve ran out of budget or every stage gave up; the report
    /// holds the best iterate and each stage's outcome.
    NoConvergence(Box<crate::root::RootReport>),
    /// An iterative solver stopped before reaching its tolerance.
    NotConverged {
        /// The solver, e.g. `"GMRES"`.
        what: String,
        /// Iterations run.
        iterations: usize,
        /// The relative residual `|b - A x| / |b|` reached.
        residual: f64,
    },
}

// `Integration::t` is always a time a step reached, a `RootReport` holds
// only finite iterates and norms, and `NotConverged::residual` is a finite
// norm ratio, so none is NaN and the derived
// equality is reflexive.
impl Eq for Error {}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Casadi(m) => write!(f, "CasADi: {m}"),
            Self::Shape {
                what,
                expected,
                got,
            } => write!(f, "{what}: expected {expected}, got {got}"),
            Self::Invalid(m) => f.write_str(m),
            Self::Linalg(e) => write!(f, "linear algebra: {e}"),
            Self::Compile(m) => write!(f, "compile: {m}"),
            Self::Solve(stats) => {
                write!(f, "solver failed: {}", stats.return_status)?;
                if let Some(n) = stats.iterations {
                    write!(f, " after {n} iterations")?;
                }
                Ok(())
            }
            Self::Io(m) => write!(f, "io: {m}"),
            Self::Integration { t, reason } => {
                write!(f, "integration stopped at t = {t}: {reason}")
            }
            Self::NoConvergence(report) => write!(f, "root solve did not converge: {report}"),
            Self::NotConverged {
                what,
                iterations,
                residual,
            } => write!(
                f,
                "{what} did not converge in {iterations} iterations (relative residual {residual:e})"
            ),
        }
    }
}

impl std::error::Error for Error {}

impl From<atlas::linalg::LinalgError> for Error {
    fn from(e: atlas::linalg::LinalgError) -> Self {
        Self::Linalg(e)
    }
}

impl From<casadi::Error> for Error {
    fn from(e: casadi::Error) -> Self {
        Self::Casadi(e.message)
    }
}

/// Checks a count at a boundary.
pub(crate) fn expect_len(what: impl FnOnce() -> String, expected: usize, got: usize) -> Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(Error::Shape {
            what: what(),
            expected,
            got,
        })
    }
}
