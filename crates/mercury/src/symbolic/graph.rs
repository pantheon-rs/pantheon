//! Inspecting traced graphs: the operation graph of a [`Function`] as
//! Graphviz DOT or a self-contained HTML viewer.
//!
//! The graph comes from the SX algorithm, one node per operation, input
//! element, constant and output element. Calls to other functions are
//! already inlined when Mercury traces them, so the graph is always the
//! deep one.

use crate::lock::casadi_lock;
use std::fmt::Write as _;

use casadi as ca;

use crate::function::to_usize;
use crate::{Error, Function, Result};

/// What a node stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Input,
    Constant,
    Operation,
    Output,
}

#[derive(Clone, Debug)]
struct Node {
    label: String,
    kind: Kind,
}

/// Nodes in evaluation order and edges `(from, to)` between them.
#[derive(Debug)]
struct Graph {
    nodes: Vec<Node>,
    edges: Vec<(usize, usize)>,
}

const OP_CONST: i64 = 44;
const OP_INPUT: i64 = 45;
const OP_OUTPUT: i64 = 46;
const OP_CALL: i64 = 48;

/// Label and operand count of CasADi operation `op` (the `OP_*` codes of
/// `casadi/core/calculus.hpp` at the pinned revision), for the operations an
/// SX algorithm can hold.
fn operation(op: i64) -> (String, usize) {
    let (label, arity) = match op {
        0 => ("=", 1),
        1 => ("+", 2),
        2 => ("-", 2),
        3 => ("*", 2),
        4 => ("/", 2),
        5 => ("neg", 1),
        6 => ("exp", 1),
        7 => ("log", 1),
        8 => ("pow", 2),
        9 => ("constpow", 2),
        10 => ("sqrt", 1),
        11 => ("sq", 1),
        12 => ("twice", 1),
        13 => ("sin", 1),
        14 => ("cos", 1),
        15 => ("tan", 1),
        16 => ("asin", 1),
        17 => ("acos", 1),
        18 => ("atan", 1),
        19 => ("<", 2),
        20 => ("<=", 2),
        21 => ("==", 2),
        22 => ("!=", 2),
        23 => ("!", 1),
        24 => ("&&", 2),
        25 => ("||", 2),
        26 => ("floor", 1),
        27 => ("ceil", 1),
        28 => ("fmod", 2),
        29 => ("fabs", 1),
        30 => ("sign", 1),
        31 => ("copysign", 2),
        32 => ("if_else_zero", 2),
        33 => ("erf", 1),
        34 => ("fmin", 2),
        35 => ("fmax", 2),
        36 => ("inv", 1),
        37 => ("sinh", 1),
        38 => ("cosh", 1),
        39 => ("tanh", 1),
        40 => ("asinh", 1),
        41 => ("acosh", 1),
        42 => ("atanh", 1),
        43 => ("atan2", 2),
        86 => ("erfinv", 1),
        87 => ("printme", 2),
        88 => ("lift", 2),
        93 => ("log1p", 1),
        94 => ("expm1", 1),
        95 => ("hypot", 2),
        97 => ("remainder", 2),
        _ => return (format!("op{op}"), 1),
    };
    (label.to_owned(), arity)
}

/// `name`, `name[i]` or `name[r,c]` for element `nz` of a dense
/// `rows x cols` argument.
fn element(name: &str, (rows, cols): (usize, usize), nz: usize) -> String {
    match (rows, cols) {
        (1, 1) => name.to_owned(),
        (_, 1) => format!("{name}[{nz}]"),
        _ => format!("{name}[{},{}]", nz % rows, nz / rows),
    }
}

fn graph(f: &Function) -> Result<Graph> {
    let _lock = casadi_lock();
    let dense = f.densified()?;
    let algorithm = dense.casadi();
    let index = |v: i64| to_usize(v);
    let n = ca::catch(|| algorithm.n_instructions())?;
    let mut nodes = Vec::new();
    let mut edges = Vec::new();
    // Latest node written to each work-vector slot; CasADi reuses slots.
    let mut slots: Vec<Option<usize>> = Vec::new();
    let write = |slots: &mut Vec<Option<usize>>, slot: usize, node: usize| {
        if slots.len() <= slot {
            slots.resize(slot + 1, None);
        }
        slots[slot] = Some(node);
    };
    let read = |slots: &[Option<usize>], slot: i64| {
        slots
            .get(index(slot))
            .copied()
            .flatten()
            .ok_or_else(|| Error::Casadi(format!("instruction reads unwritten slot {slot}")))
    };
    for k in 0..n {
        let (op, inputs, outputs) = ca::catch(|| {
            (
                algorithm.instruction_id(k),
                algorithm.instruction_input(k),
                algorithm.instruction_output(k),
            )
        })?;
        let id = nodes.len();
        match op {
            OP_INPUT => {
                let (i, nz) = (index(inputs[0]), index(inputs[1]));
                let label = element(&f.input_names()[i], f.input_shape(i), nz);
                nodes.push(Node {
                    label,
                    kind: Kind::Input,
                });
                write(&mut slots, index(outputs[0]), id);
            }
            OP_OUTPUT => {
                let (o, nz) = (index(outputs[0]), index(outputs[1]));
                let label = element(&f.output_names()[o], f.output_shape(o), nz);
                nodes.push(Node {
                    label,
                    kind: Kind::Output,
                });
                edges.push((read(&slots, inputs[0])?, id));
            }
            OP_CONST => {
                let value = ca::catch(|| algorithm.instruction_constant(k))?;
                nodes.push(Node {
                    label: format!("{value}"),
                    kind: Kind::Constant,
                });
                write(&mut slots, index(outputs[0]), id);
            }
            _ => {
                let (label, arity) = if op == OP_CALL {
                    ("call".to_owned(), inputs.len())
                } else {
                    operation(op)
                };
                nodes.push(Node {
                    label,
                    kind: Kind::Operation,
                });
                for &slot in inputs.iter().take(arity) {
                    edges.push((read(&slots, slot)?, id));
                }
                for &slot in &outputs {
                    write(&mut slots, index(slot), id);
                }
            }
        }
    }
    Ok(Graph { nodes, edges })
}

/// `s` as a quoted DOT string.
fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// `s` with the characters HTML gives meaning escaped.
fn escaped(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

impl Function {
    /// The operation graph as Graphviz DOT: input elements as boxes,
    /// constants as plain text, operations as ellipses and output elements
    /// as double boxes, edges from operand to result. Render it with, for
    /// example, `dot -Tsvg`.
    ///
    /// # Errors
    /// [`Error::Casadi`] if CasADi cannot expose the algorithm.
    pub fn to_dot(&self) -> Result<String> {
        let g = graph(self)?;
        let mut out = format!("digraph {} {{\n", quoted(self.name()));
        out.push_str("  rankdir=TB;\n  node [fontname=\"Helvetica\", fontsize=11];\n");
        for (i, node) in g.nodes.iter().enumerate() {
            let style = match node.kind {
                Kind::Input => "shape=box, style=filled, fillcolor=\"#dbeafe\"",
                Kind::Constant => "shape=plaintext",
                Kind::Operation => "shape=ellipse",
                Kind::Output => "shape=box, peripheries=2, style=filled, fillcolor=\"#dcfce7\"",
            };
            let _ = writeln!(out, "  n{i} [label={}, {style}];", quoted(&node.label));
        }
        for (a, b) in &g.edges {
            let _ = writeln!(out, "  n{a} -> n{b};");
        }
        out.push_str("}\n");
        Ok(out)
    }

    /// The operation graph as a self-contained HTML page: an SVG drawing laid
    /// out in layers from inputs to outputs, with inline script for zooming
    /// (wheel), panning (drag) and highlighting what a node depends on and
    /// feeds (click). It fetches nothing, so it opens offline.
    ///
    /// # Errors
    /// [`Error::Casadi`] if CasADi cannot expose the algorithm.
    pub fn to_html(&self) -> Result<String> {
        let g = graph(self)?;
        let (columns, rows) = layout(&g);
        let (dx, dy) = (110.0, 80.0);
        let width = columns.iter().copied().fold(0.0, f64::max) * dx + dx + 40.0;
        let height = rows.iter().copied().fold(0.0, f64::max) * dy + dy + 40.0;
        let pos = |i: usize| (columns[i] * dx + dx / 2.0 + 20.0, rows[i] * dy + 40.0);
        let mut svg = String::new();
        for (k, &(a, b)) in g.edges.iter().enumerate() {
            let ((x1, y1), (x2, y2)) = (pos(a), pos(b));
            let mid = f64::midpoint(y1, y2);
            let _ = writeln!(
                svg,
                r#"<path class="edge" id="e{k}" data-from="{a}" data-to="{b}" d="M{x1:.1},{:.1} C{x1:.1},{mid:.1} {x2:.1},{mid:.1} {x2:.1},{:.1}"/>"#,
                y1 + 12.0,
                y2 - 12.0
            );
        }
        for (i, node) in g.nodes.iter().enumerate() {
            let (cx, cy) = pos(i);
            let class = match node.kind {
                Kind::Input => "input",
                Kind::Constant => "constant",
                Kind::Operation => "operation",
                Kind::Output => "output",
            };
            let label = escaped(&node.label);
            let _ = writeln!(
                svg,
                r#"<g class="node {class}" id="n{i}" transform="translate({cx:.1},{cy:.1})"><title>{label}</title><rect x="-48" y="-12" width="96" height="24" rx="{}"/><text dy="4">{label}</text></g>"#,
                if node.kind == Kind::Operation { 12 } else { 3 }
            );
        }
        let title = escaped(self.name());
        Ok(HTML_TEMPLATE
            .replace("@TITLE@", &title)
            .replace(
                "@SUMMARY@",
                &format!(
                    "{} nodes, {} edges. Wheel to zoom, drag to pan, click a node to trace it.",
                    g.nodes.len(),
                    g.edges.len()
                ),
            )
            .replace("@WIDTH@", &format!("{width:.0}"))
            .replace("@HEIGHT@", &format!("{height:.0}"))
            .replace("@SVG@", &svg))
    }
}

/// Layer (row) and position in the layer (column) for each node: inputs on
/// the first row, each operation one row below its deepest operand,
/// constants just above their first use, outputs on the last row; columns
/// ordered by the mean column of each node's operands.
fn layout(g: &Graph) -> (Vec<f64>, Vec<f64>) {
    let n = g.nodes.len();
    let mut preds = vec![Vec::new(); n];
    let mut succs = vec![Vec::new(); n];
    for &(a, b) in &g.edges {
        preds[b].push(a);
        succs[a].push(b);
    }
    // Nodes are in evaluation order, so operands come first.
    let mut row = vec![0_usize; n];
    for i in 0..n {
        row[i] = preds[i].iter().map(|&p| row[p] + 1).max().unwrap_or(0);
    }
    let last = row.iter().copied().max().unwrap_or(0);
    for i in 0..n {
        match g.nodes[i].kind {
            Kind::Output => row[i] = last.max(1),
            Kind::Constant => {
                row[i] = succs[i]
                    .iter()
                    .map(|&s| row[s].saturating_sub(1))
                    .min()
                    .unwrap_or(0);
            }
            _ => {}
        }
    }
    let rows = row.iter().copied().max().unwrap_or(0) + 1;
    let mut column = vec![0.0; n];
    for r in 0..rows {
        let mut members: Vec<(f64, usize)> = (0..n)
            .filter(|&i| row[i] == r)
            .map(|i| {
                let placed: Vec<f64> = preds[i]
                    .iter()
                    .filter(|&&p| row[p] < r)
                    .map(|&p| column[p])
                    .collect();
                let key = if placed.is_empty() {
                    crate::scalar::count(i)
                } else {
                    placed.iter().sum::<f64>() / crate::scalar::count(placed.len())
                };
                (key, i)
            })
            .collect();
        members.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (c, &(_, i)) in members.iter().enumerate() {
            column[i] = crate::scalar::count(c);
        }
    }
    let row = row.into_iter().map(crate::scalar::count).collect();
    (column, row)
}

const HTML_TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>@TITLE@</title>
<style>
  body { margin: 0; font: 13px system-ui, sans-serif; color: #1f2937; background: #f8fafc; }
  header { padding: 8px 14px; border-bottom: 1px solid #e2e8f0; background: #fff; }
  header b { font-size: 15px; margin-right: 12px; }
  #view { width: 100vw; height: calc(100vh - 38px); cursor: grab; }
  .edge { fill: none; stroke: #94a3b8; stroke-width: 1.2; marker-end: url(#arrow); }
  .node rect { stroke: #64748b; fill: #fff; }
  .node text { text-anchor: middle; font-size: 11px; pointer-events: none; }
  .input rect { fill: #dbeafe; }
  .output rect { fill: #dcfce7; stroke-width: 2; }
  .constant rect { fill: #f1f5f9; stroke-dasharray: 3 2; }
  .node { cursor: pointer; }
  .dim { opacity: 0.15; }
  .edge.hot { stroke: #dc2626; stroke-width: 2; }
  .node.hot rect { stroke: #dc2626; stroke-width: 2; }
</style>
</head>
<body>
<header><b>@TITLE@</b>@SUMMARY@</header>
<svg id="view" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 @WIDTH@ @HEIGHT@">
<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#94a3b8"/></marker></defs>
<g id="scene">
@SVG@</g>
</svg>
<script>
(() => {
  const svg = document.getElementById("view");
  const box = svg.viewBox.baseVal;
  const edges = [...document.querySelectorAll(".edge")];
  const preds = new Map(), succs = new Map();
  for (const e of edges) {
    const a = e.dataset.from, b = e.dataset.to;
    if (!succs.has(a)) succs.set(a, []);
    if (!preds.has(b)) preds.set(b, []);
    succs.get(a).push(b);
    preds.get(b).push(a);
  }
  const reach = (start, next) => {
    const seen = new Set([start]), stack = [start];
    while (stack.length) for (const m of next.get(stack.pop()) || []) {
      if (!seen.has(m)) { seen.add(m); stack.push(m); }
    }
    return seen;
  };
  let selected = null;
  const clear = () => document.querySelectorAll(".dim, .hot")
    .forEach(el => el.classList.remove("dim", "hot"));
  for (const node of document.querySelectorAll(".node")) {
    node.addEventListener("click", ev => {
      ev.stopPropagation();
      clear();
      const id = node.id.slice(1);
      if (selected === id) { selected = null; return; }
      selected = id;
      const on = new Set([...reach(id, preds), ...reach(id, succs)]);
      for (const n of document.querySelectorAll(".node")) {
        n.classList.add(on.has(n.id.slice(1)) ? "hot" : "dim");
      }
      for (const e of edges) {
        e.classList.add(on.has(e.dataset.from) && on.has(e.dataset.to) ? "hot" : "dim");
      }
    });
  }
  svg.addEventListener("click", () => { selected = null; clear(); });
  svg.addEventListener("wheel", ev => {
    ev.preventDefault();
    const k = ev.deltaY > 0 ? 1.15 : 1 / 1.15;
    const r = svg.getBoundingClientRect();
    const px = box.x + (ev.clientX - r.left) / r.width * box.width;
    const py = box.y + (ev.clientY - r.top) / r.height * box.height;
    box.x = px - (px - box.x) * k; box.y = py - (py - box.y) * k;
    box.width *= k; box.height *= k;
  }, { passive: false });
  let drag = null;
  svg.addEventListener("pointerdown", ev => { drag = [ev.clientX, ev.clientY]; svg.style.cursor = "grabbing"; });
  window.addEventListener("pointerup", () => { drag = null; svg.style.cursor = "grab"; });
  window.addEventListener("pointermove", ev => {
    if (!drag) return;
    const r = svg.getBoundingClientRect();
    box.x -= (ev.clientX - drag[0]) / r.width * box.width;
    box.y -= (ev.clientY - drag[1]) / r.height * box.height;
    drag = [ev.clientX, ev.clientY];
  });
})();
</script>
</body>
</html>
"##;
