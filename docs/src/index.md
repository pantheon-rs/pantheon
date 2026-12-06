# pantheon

[![workspace](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml)
[![mercury](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml)
[![Docs](https://github.com/pantheon-rs/pantheon/actions/workflows/docs.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg)](https://app.codecov.io/gh/pantheon-rs/pantheon)

pantheon is the Rust monorepo for pantheon-rs: differentiable math, aerospace
plant models and deterministic simulation, written once and run numerically,
with derivatives, or as a symbolic trace. It is the Rust counterpart of the
C++ stack [Metis](https://github.com/tanged123/metis),
[Vulcan](https://github.com/tanged123/vulcan) and
[Icarus](https://github.com/tanged123/icarus).

## Crates

The workspace is layered. A crate depends only on crates to its left, and CI
checks the direction (`crate-layers` in `nix flake check`).

```text
mercury  <-  vulcan  <-  icarus
```

| Crate | What it is | Guide | API |
| --- | --- | --- | --- |
| **[Mercury](mercury/index.md)** | Write-once numeric and symbolic modeling on CasADi: tracing, exact derivatives, generated C, ODEs, optimization and optimal control. Counterpart of Metis. | [Guide](mercury/index.md) | [`mercury`](api/mercury/index.html) |
| **Vulcan** | Aerospace plant models (atmosphere, gravity, propulsion, aerodynamics) over Mercury's `Scalar`. Port of the C++ Vulcan. | Not yet started | |
| **Icarus** | Deterministic simulation on Vulcan models. Port of the C++ Icarus. | Not yet started | |

Each crate's pages follow the same layout: a landing page with a quick
example, the architecture notes that hold its contracts, one guide per area,
the runnable examples, and its rustdoc API reference under [`api/`](api/mercury/index.html).

## Getting started

Everything runs in the pinned Nix shell, which provides stable Rust, a C
compiler and the CasADi libraries (x86_64-linux). [just](https://just.systems)
is the single entry point that humans, agents and CI share.

```bash
git clone https://github.com/pantheon-rs/pantheon
cd pantheon
just                        # list every command (runs inside `nix develop`)
just test mercury           # one crate's tests and doctests
just check                  # every flake check, as CI runs it
just site                   # this site, with the API reference, in ./result
```

To use Mercury from another crate in the workspace, add it as a workspace
dependency; its [landing page](mercury/index.md) has a first model.

## Contributing

Plans and open work are [GitHub issues](https://github.com/pantheon-rs/pantheon/issues).
Agents and contributors start at
[`AGENTS.md`](https://github.com/pantheon-rs/pantheon/blob/main/AGENTS.md);
each crate adds its own rules in `crates/<name>/AGENTS.md`.

These pages are built from `docs/` (this overview) and from each crate's
`crates/<name>/docs/` folder, so a crate's guides live next to its code.
Adding a crate's docs means a `docs/` folder with an `index.md`, a link to it
in `docs/src/` and its entries in `docs/src/SUMMARY.md`.
