//! Reading and writing [`Interpolator`] tables as CSV, in the two layouts of
//! Metis' `table_from_file_demo`.

use std::fmt::Write as _;
use std::path::Path;

use crate::interp::{Interpolator, Method};
use crate::{Error, Result};

/// One non-blank, non-comment line: its 1-based number and its fields.
struct Row<'a> {
    line: usize,
    fields: Vec<&'a str>,
}

impl Row<'_> {
    /// Parses field `k` (0-based) as a finite number.
    fn number(&self, k: usize) -> Result<f64> {
        let text = self.fields[k];
        match text.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            Ok(_) => Err(self.error(k, &format!("{text:?} is not finite"))),
            Err(_) => Err(self.error(k, &format!("{text:?} is not a number"))),
        }
    }

    fn error(&self, k: usize, what: &str) -> Error {
        Error::Invalid(format!(
            "table CSV line {}, field {}: {what}",
            self.line,
            k + 1
        ))
    }

    fn expect_fields(&self, n: usize) -> Result<()> {
        if self.fields.len() == n {
            Ok(())
        } else {
            Err(Error::Invalid(format!(
                "table CSV line {}: expected {n} fields, got {}",
                self.line,
                self.fields.len()
            )))
        }
    }
}

/// The data lines of `text`: blank lines and lines starting with `#` are
/// skipped, fields are split on `,` and trimmed.
fn rows(text: &str) -> Vec<Row<'_>> {
    text.lines()
        .enumerate()
        .filter_map(|(i, line)| {
            let line = line.trim();
            (!line.is_empty() && !line.starts_with('#')).then(|| Row {
                line: i + 1,
                fields: line.split(',').map(str::trim).collect(),
            })
        })
        .collect()
}

fn parse_1d(rows: &[Row<'_>]) -> Result<(Vec<f64>, Vec<f64>)> {
    // The first line is a header if its first field is not a number.
    let header = rows[0].fields[0].parse::<f64>().is_err();
    let mut x = Vec::with_capacity(rows.len());
    let mut y = Vec::with_capacity(rows.len());
    for row in &rows[usize::from(header)..] {
        row.expect_fields(2)?;
        x.push(row.number(0)?);
        y.push(row.number(1)?);
    }
    Ok((x, y))
}

fn parse_2d(rows: &[Row<'_>]) -> Result<(Vec<Vec<f64>>, Vec<f64>)> {
    let head = &rows[0];
    let y = (1..head.fields.len())
        .map(|k| head.number(k))
        .collect::<Result<Vec<_>>>()?;
    let mut x = Vec::with_capacity(rows.len() - 1);
    let mut table = Vec::with_capacity(rows.len() - 1);
    for row in &rows[1..] {
        row.expect_fields(head.fields.len())?;
        x.push(row.number(0)?);
        table.push(
            (1..row.fields.len())
                .map(|k| row.number(k))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    // Column-major: x varies fastest.
    let values = (0..y.len())
        .flat_map(|j| table.iter().map(move |r| r[j]))
        .collect();
    Ok((vec![x, y], values))
}

impl Interpolator {
    /// Builds a table from CSV text in one of two layouts, the ones Metis'
    /// `table_from_file_demo` reads:
    ///
    /// - **1-D**: two columns `x, value`, with an optional header line
    ///   (taken as a header when its first field is not a number).
    /// - **2-D**: a first line with an empty corner cell and the second
    ///   grid, `, y0, y1, ...`; then one line per first-grid point,
    ///   `x_i, z_i0, z_i1, ...`, so the table reads as a matrix with rows
    ///   along the first dimension.
    ///
    /// A line whose first field is empty starts a 2-D table. Blank lines and
    /// lines starting with `#` are skipped and fields are trimmed.
    ///
    /// ```
    /// use mercury::interp::{Interpolator, Method};
    ///
    /// let cd = Interpolator::from_csv(
    ///     "# drag coefficient vs (alpha, Mach)\n\
    ///      ,0.5,1.0\n\
    ///      0,0.02,0.03\n\
    ///      10,0.12,0.13\n",
    ///     Method::Linear,
    /// )?;
    /// assert_eq!(cd.grids(), &[vec![0.0, 10.0], vec![0.5, 1.0]]);
    /// assert!((cd.eval(&[5.0, 0.75])? - 0.075).abs() < 1e-15);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] naming the line and field for a field that is not
    /// a finite number or a line with the wrong number of fields, if there
    /// is no data, or as [`new`](Self::new) for the grids and values.
    pub fn from_csv(text: &str, method: Method) -> Result<Self> {
        let rows = rows(text);
        let Some(first) = rows.first() else {
            return Err(Error::Invalid("table CSV: no data".to_owned()));
        };
        let (grids, values) = if first.fields[0].is_empty() {
            parse_2d(&rows)?
        } else {
            let (x, y) = parse_1d(&rows)?;
            (vec![x], y)
        };
        if values.is_empty() {
            return Err(Error::Invalid("table CSV: no data".to_owned()));
        }
        Self::new(grids, values, method)
    }

    /// As [`from_csv`](Self::from_csv), reading the file at `path`.
    ///
    /// # Errors
    /// As [`from_csv`](Self::from_csv), with messages prefixed by the path,
    /// plus [`Error::Io`] if the file cannot be read.
    pub fn read_csv(path: impl AsRef<Path>, method: Method) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Io(format!("reading {}: {e}", path.display())))?;
        Self::from_csv(&text, method).map_err(|e| match e {
            Error::Invalid(m) => Error::Invalid(format!("{}: {m}", path.display())),
            other => other,
        })
    }

    /// The grids and values as CSV in the layout
    /// [`from_csv`](Self::from_csv) reads: two columns under an `x,value`
    /// header in 1-D, the corner layout in 2-D. Numbers are written in
    /// Rust's shortest round-trip form, so reading the text back gives the
    /// same grids and values bit for bit. The method, extrapolation and
    /// bounds are not written.
    ///
    /// # Errors
    /// [`Error::Invalid`] for a table with more than two dimensions.
    pub fn to_csv(&self) -> Result<String> {
        let grids = self.grids();
        let values = self.values();
        let mut out = String::new();
        match grids {
            [x] => {
                out.push_str("x,value\n");
                for (xi, v) in x.iter().zip(values) {
                    let _ = writeln!(out, "{xi},{v}");
                }
            }
            [x, y] => {
                for yj in y {
                    let _ = write!(out, ",{yj}");
                }
                out.push('\n');
                for (i, xi) in x.iter().enumerate() {
                    let _ = write!(out, "{xi}");
                    for j in 0..y.len() {
                        let _ = write!(out, ",{}", values[i + j * x.len()]);
                    }
                    out.push('\n');
                }
            }
            _ => {
                return Err(Error::Invalid(format!(
                    "Interpolator::to_csv: CSV holds 1-D or 2-D tables, this one has {} dimensions",
                    grids.len()
                )));
            }
        }
        Ok(out)
    }

    /// Writes [`to_csv`](Self::to_csv) to the file at `path`.
    ///
    /// # Errors
    /// As [`to_csv`](Self::to_csv), plus [`Error::Io`] if the file cannot
    /// be written.
    pub fn write_csv(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        std::fs::write(path, self.to_csv()?)
            .map_err(|e| Error::Io(format!("writing {}: {e}", path.display())))
    }
}
