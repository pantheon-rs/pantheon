//! Mercury's error type.

use std::fmt;

/// Result alias used throughout Mercury.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can fail at Mercury's boundaries.
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// Generating, compiling or loading native code failed.
    Compile(String),
    /// A solver ran but did not report success; its statistics say why.
    Solve(Box<crate::opti::SolveStats>),
    /// Reading or writing a file failed; the message names the file.
    Io(String),
}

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
            Self::Compile(m) => write!(f, "compile: {m}"),
            Self::Solve(stats) => {
                write!(f, "solver failed: {}", stats.return_status)?;
                if let Some(n) = stats.iterations {
                    write!(f, " after {n} iterations")?;
                }
                Ok(())
            }
            Self::Io(m) => write!(f, "io: {m}"),
        }
    }
}

impl std::error::Error for Error {}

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
