//! Structural transforms of residual systems `r(x) = 0`: alias elimination,
//! block lower-triangular (BLT) decomposition and tearing.

use casadi as ca;
use casadi::Matrix as _;

use crate::function::{to_i64, to_usize};
use crate::lock::casadi_lock;
use crate::{Error, Function, Result, Sparsity};

/// One alias removed by [`Function::alias_eliminate`]: residual `residual`
/// was solved for variable `variable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alias {
    /// Index of the eliminated residual in the original output.
    pub residual: usize,
    /// Index of the eliminated variable in the original input.
    pub variable: usize,
}

/// The result of [`Function::alias_eliminate`].
#[derive(Clone, Debug)]
pub struct AliasElimination {
    /// The kept residuals as a function of the kept variables: the original
    /// inputs, with the analyzed input replaced by a column of the kept
    /// variables (same name), and one output, the kept residuals.
    pub reduced: Function,
    /// The full variable vector (output `<input>_full`) from the same inputs
    /// as [`reduced`](Self::reduced), so a solution of the reduced system
    /// maps back to one of the original system.
    pub reconstruct: Function,
    /// Original indices of the variables still unknown, increasing.
    pub kept_variables: Vec<usize>,
    /// Original indices of the eliminated variables, increasing.
    pub eliminated_variables: Vec<usize>,
    /// Original indices of the residuals still to solve, increasing.
    pub kept_residuals: Vec<usize>,
    /// Original indices of the eliminated residuals, increasing.
    pub eliminated_residuals: Vec<usize>,
    /// The eliminations in the order they were applied.
    pub aliases: Vec<Alias>,
}

/// A diagonal block of a [`Blt`]: residuals solved together for variables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    /// The block's residuals; `residuals[k]` is matched to `variables[k]`.
    pub residuals: Vec<usize>,
    /// The block's variables, increasing.
    pub variables: Vec<usize>,
    /// Variables to iterate on (tear) so that the rest of the block can be
    /// solved one residual at a time; empty for a single-variable block.
    pub tears: Vec<usize>,
}

impl Block {
    /// Whether the block couples several variables, so needs a simultaneous
    /// (or torn) solve.
    pub const fn is_coupled(&self) -> bool {
        self.variables.len() > 1
    }
}

/// A block lower-triangular decomposition of a square incidence pattern.
///
/// [`blocks`](Self::blocks) are in solve order: each block's residuals
/// involve only its own variables and those of earlier blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Blt {
    /// Residual-by-variable incidence (the Jacobian's pattern).
    pub incidence: Sparsity,
    /// The diagonal blocks, in solve order.
    pub blocks: Vec<Block>,
}

impl Blt {
    /// Residuals in block order: row `k` of the permuted system is residual
    /// `row_permutation()[k]`.
    pub fn row_permutation(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .flat_map(|b| b.residuals.iter().copied())
            .collect()
    }

    /// Variables in block order, matched to [`row_permutation`](Self::row_permutation).
    pub fn column_permutation(&self) -> Vec<usize> {
        self.blocks
            .iter()
            .flat_map(|b| b.variables.iter().copied())
            .collect()
    }
}

/// Alias elimination followed by a BLT decomposition of what remains.
#[derive(Clone, Debug)]
pub struct StructuralAnalysis {
    /// The alias elimination pass.
    pub aliases: AliasElimination,
    /// BLT decomposition of [`AliasElimination::reduced`].
    pub blt: Blt,
}

impl Sparsity {
    /// Block lower-triangular decomposition of a square residual-by-variable
    /// incidence: a perfect matching assigns each variable a residual, and
    /// the strongly connected components of "variable needs variable"
    /// (Tarjan) are the blocks. Each coupled block gets a tearing
    /// recommendation.
    ///
    /// # Errors
    /// [`Error::Invalid`] if the pattern is not square or is structurally
    /// singular, because then no assignment of residuals to variables exists.
    pub fn block_triangularize(&self) -> Result<Blt> {
        let n = self.cols();
        if self.rows() != n {
            return Err(Error::Invalid(format!(
                "BLT needs as many residuals as variables, got {}x{n}",
                self.rows()
            )));
        }
        let matching = self.matching();
        let rank = matching.iter().flatten().count();
        if rank < n {
            return Err(Error::Invalid(format!(
                "BLT of a structurally singular system: structural rank {rank} of {n}"
            )));
        }
        let row_of: Vec<usize> = matching.into_iter().flatten().collect();
        let (row_ptr, col_idx) = self.crs();
        // Variable v, solved from row_of[v], needs the other variables there.
        let needs: Vec<Vec<usize>> = (0..n)
            .map(|v| {
                let r = row_of[v];
                col_idx[row_ptr[r]..row_ptr[r + 1]]
                    .iter()
                    .copied()
                    .filter(|&c| c != v)
                    .collect()
            })
            .collect();
        // Tarjan emits a component after every component it needs.
        let blocks = strongly_connected(&needs, &vec![true; n])
            .into_iter()
            .map(|mut variables| {
                variables.sort_unstable();
                Block {
                    residuals: variables.iter().map(|&v| row_of[v]).collect(),
                    tears: tears(&needs, &variables),
                    variables,
                }
            })
            .collect();
        Ok(Blt {
            incidence: self.clone(),
            blocks,
        })
    }
}

impl Function {
    /// Removes aliases from the residual system `output(input) = 0`: each
    /// residual that is linear in at most `max_terms` of the remaining
    /// variables with constant coefficients, `a·x_p + Σ bᵢ·xᵢ + c = 0` where
    /// `c` may involve other inputs, is solved for its highest-index
    /// variable and substituted everywhere, until none is left.
    ///
    /// `max_terms = 2` covers `x = ±y + c` and `x = c`.
    ///
    /// ```
    /// use mercury::{Function, Scalar};
    ///
    /// // x1 = x0, x2 = p, sin(x0) + x2 = 2.
    /// let f = Function::trace("sys", &[("x", 3), ("p", 1)], &["r"], |a| {
    ///     let (x, p) = (&a[0], a[1][0]);
    ///     vec![vec![x[0] - x[1], x[2] - p, x[0].sin() + x[2] - 2.0]]
    /// })?;
    /// let alias = f.alias_eliminate(0, 0, 2)?;
    /// assert_eq!(alias.kept_variables, [0]);
    /// let x = alias.reconstruct.eval(&[&[1.25], &[0.5]])?;
    /// assert_eq!(x[0].as_slice(), &[1.25, 1.25, 0.5]);
    /// # Ok::<(), mercury::Error>(())
    /// ```
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices or `max_terms == 0`.
    pub fn alias_eliminate(
        &self,
        output: usize,
        input: usize,
        max_terms: usize,
    ) -> Result<AliasElimination> {
        if max_terms == 0 {
            return Err(Error::Invalid(
                "alias elimination needs max_terms >= 1".to_owned(),
            ));
        }
        let (r, x) = self.pair(output, input)?;
        let _lock = casadi_lock();
        let (n_x, n_r) = (x.numel(), r.numel());
        let x = x.reshape(n_x, 1);
        let xs = x.nonzeros();
        let mut residuals = ca::densify(r).reshape(n_r, 1);
        let mut state = x.clone();
        let mut var_kept = vec![true; to_usize(n_x)];
        let mut res_kept = vec![true; to_usize(n_r)];
        let mut aliases = Vec::new();
        loop {
            let rs = residuals.nonzeros();
            let mut found = None;
            for k in (0..rs.len()).filter(|&k| res_kept[k]) {
                if let Some(a) = alias(&rs[k], &x, &xs, max_terms)? {
                    found = Some((k, a));
                    break;
                }
            }
            let Some((row, (var, replacement))) = found else {
                break;
            };
            let mut def = xs.clone();
            def[var] = replacement;
            let def = ca::vertcat(def);
            ca::catch(|| {
                residuals = ca::substitute(&residuals, &x, &def);
                state = ca::substitute(&state, &x, &def);
            })?;
            var_kept[var] = false;
            res_kept[row] = false;
            aliases.push(Alias {
                residual: row,
                variable: var,
            });
        }
        let split =
            |kept: &[bool]| -> (Vec<usize>, Vec<usize>) { (0..kept.len()).partition(|&i| kept[i]) };
        let (kept_variables, eliminated_variables) = split(&var_kept);
        let (kept_residuals, eliminated_residuals) = split(&res_kept);

        // The kept variables become a new column input; eliminated ones no
        // longer appear, so they map to zero.
        let name = &self.input_names()[input];
        let reduced_x = ca::SX::sym_with(name.as_str(), to_i64(kept_variables.len()), 1);
        let mut full = vec![ca::SX::from(0.0); xs.len()];
        for (k, &v) in kept_variables.iter().enumerate() {
            full[v] = reduced_x.at(to_i64(k));
        }
        let full = column(full);
        let (reduced_res, reconstructed) = ca::catch(|| {
            (
                ca::substitute(&residuals, &x, &full),
                ca::substitute(&state, &x, &full),
            )
        })?;
        let reduced_res = column(
            kept_residuals
                .iter()
                .map(|&k| reduced_res.at(to_i64(k)))
                .collect(),
        );
        let mut inputs: Vec<ca::SX> = (0..self.n_in())
            .map(|i| self.input_expr(i).clone())
            .collect();
        inputs[input] = reduced_x;
        let names: Vec<&str> = self.input_names().iter().map(String::as_str).collect();
        let base = self.name();
        let reduced = Self::from_parts(
            &format!("{base}_alias_reduced"),
            inputs.clone(),
            vec![reduced_res],
            &names,
            &[self.output_names()[output].as_str()],
        )?;
        let reconstruct = Self::from_parts(
            &format!("{base}_alias_reconstruct"),
            inputs,
            vec![reconstructed],
            &names,
            &[format!("{name}_full").as_str()],
        )?;
        Ok(AliasElimination {
            reduced,
            reconstruct,
            kept_variables,
            eliminated_variables,
            kept_residuals,
            eliminated_residuals,
            aliases,
        })
    }

    /// BLT decomposition of the residual system `output(input) = 0`, from
    /// the pattern of its Jacobian; see [`Sparsity::block_triangularize`].
    ///
    /// # Errors
    /// [`Error::Invalid`] for out-of-range indices, a non-square system or a
    /// structurally singular one.
    pub fn block_triangularize(&self, output: usize, input: usize) -> Result<Blt> {
        self.jacobian_sparsity(output, input)?.block_triangularize()
    }

    /// [`alias_eliminate`](Self::alias_eliminate), then
    /// [`block_triangularize`](Self::block_triangularize) the reduced system.
    ///
    /// # Errors
    /// As those two.
    pub fn structural_analysis(
        &self,
        output: usize,
        input: usize,
        max_terms: usize,
    ) -> Result<StructuralAnalysis> {
        let aliases = self.alias_eliminate(output, input, max_terms)?;
        let blt = aliases.reduced.block_triangularize(0, input)?;
        Ok(StructuralAnalysis { aliases, blt })
    }
}

/// If `r` is an alias in `x` (linear, at most `max_terms` variables, all
/// coefficients constant), the variable it solves for and its replacement.
fn alias(
    r: &ca::SX,
    x: &ca::SX,
    xs: &[ca::SX],
    max_terms: usize,
) -> Result<Option<(usize, ca::SX)>> {
    let found = ca::catch(|| {
        if !ca::is_linear(r, x) {
            return None;
        }
        let a = ca::densify(&ca::jacobian(r, x)).nonzeros();
        let terms: Vec<usize> = (0..a.len()).filter(|&c| !a[c].is_zero()).collect();
        let (&p, others) = terms.split_last()?;
        if terms.len() > max_terms || terms.iter().any(|&c| !a[c].is_constant()) {
            return None;
        }
        // r = a_p x_p + Σ a_c x_c + c0, with c0 = r at x = 0.
        let zeros = ca::SX::zeros_with(x.numel(), 1);
        let mut rest = ca::substitute(r, x, &zeros);
        for &c in others {
            rest = &rest + &(&a[c] * &xs[c]);
        }
        Some((p, -(&rest / &a[p])))
    })?;
    Ok(found)
}

fn column(elements: Vec<ca::SX>) -> ca::SX {
    if elements.is_empty() {
        ca::SX::zeros_with(0, 1)
    } else {
        ca::vertcat(elements)
    }
}

/// Strongly connected components of the graph `edges` restricted to
/// `active` nodes (Tarjan, iterative), each emitted after every component it
/// has edges into.
fn strongly_connected(edges: &[Vec<usize>], active: &[bool]) -> Vec<Vec<usize>> {
    const UNSEEN: usize = usize::MAX;
    let n = edges.len();
    let (mut index, mut low) = (vec![UNSEEN; n], vec![0; n]);
    let mut on_stack = vec![false; n];
    let (mut stack, mut components) = (Vec::new(), Vec::new());
    let mut next = 0;
    for root in 0..n {
        if !active[root] || index[root] != UNSEEN {
            continue;
        }
        // Frames of (node, next edge position).
        let mut frames = vec![(root, 0)];
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root);
        on_stack[root] = true;
        while let Some(&mut (v, ref mut pos)) = frames.last_mut() {
            if let Some(&w) = edges[v].get(*pos) {
                *pos += 1;
                if !active[w] {
                    continue;
                }
                if index[w] == UNSEEN {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w);
                    on_stack[w] = true;
                    frames.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            frames.pop();
            if let Some(&(parent, _)) = frames.last() {
                low[parent] = low[parent].min(low[v]);
            }
            if low[v] == index[v] {
                let mut component = Vec::new();
                while let Some(w) = stack.pop() {
                    on_stack[w] = false;
                    component.push(w);
                    if w == v {
                        break;
                    }
                }
                components.push(component);
            }
        }
    }
    components
}

/// Greedy tearing of one block: while the block's dependency graph has a
/// cycle, tear the variable with the most edges inside its cyclic
/// component (lowest index on a tie). What remains is acyclic, so it can be
/// solved one residual at a time given the tears.
fn tears(needs: &[Vec<usize>], block: &[usize]) -> Vec<usize> {
    if block.len() < 2 {
        return Vec::new();
    }
    let mut active = vec![false; needs.len()];
    for &v in block {
        active[v] = true;
    }
    let mut torn = Vec::new();
    while let Some(cycle) = strongly_connected(needs, &active)
        .into_iter()
        .find(|c| c.len() > 1)
    {
        let degree = |v: usize| {
            let out = needs[v].iter().filter(|w| cycle.contains(w)).count();
            let inn = cycle.iter().filter(|&&u| needs[u].contains(&v)).count();
            out + inn
        };
        let best = cycle
            .iter()
            .copied()
            .max_by_key(|&v| (degree(v), std::cmp::Reverse(v)))
            .expect("a cyclic component has nodes");
        active[best] = false;
        torn.push(best);
    }
    torn.sort_unstable();
    torn
}
