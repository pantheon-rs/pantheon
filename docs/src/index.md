# pantheon

[![workspace](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/workspace.yml)
[![atlas](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/atlas.yml)
[![mercury](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/mercury.yml)
[![vulcan](https://github.com/pantheon-rs/pantheon/actions/workflows/vulcan.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/vulcan.yml)
[![Docs](https://github.com/pantheon-rs/pantheon/actions/workflows/docs.yml/badge.svg)](https://github.com/pantheon-rs/pantheon/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/pantheon-rs/pantheon/branch/main/graph/badge.svg)](https://app.codecov.io/gh/pantheon-rs/pantheon)

pantheon is the Rust monorepo for pantheon-rs: differentiable math, aerospace
plant models and deterministic simulation, written once and run numerically,
with derivatives, or as a symbolic trace. It is the Rust counterpart of the
C++ stack [Metis](https://github.com/tanged123/metis),
[Vulcan](https://github.com/tanged123/vulcan) and
[Icarus](https://github.com/tanged123/icarus).

## Crates

Crates fall in two worlds. Flight crates are `no_std`, allocate nothing,
never panic and never link CasADi, so they build for the flight target;
host crates may use `std` and CasADi. Each crate builds only on the crates
below it in the graph, and CI checks both the edges and the world line
(`crate-layers` in `nix flake check`). How the crates fit together into a
vehicle's simulations and flight software, and the order they are built in,
is the [architecture](architecture.md).

```mermaid
flowchart BT
    subgraph flight [Flight]
        atlas
        vulcan
        hermes
        argus
        athena
        talos
    end
    subgraph host [Host]
        mercury
        icarus
        helios
        medusa
        daedalus
    end
    vulcan --> atlas
    hermes --> atlas
    argus --> vulcan
    athena --> vulcan
    talos --> hermes
    mercury --> atlas
    icarus --> hermes & mercury & vulcan
    helios --> hermes & icarus
    medusa --> helios
    daedalus --> helios & hermes
```

An arrow points from a crate to a crate it builds on.

| Crate | World | What it is | Guide | API |
| --- | --- | --- | --- | --- |
| **[Atlas](atlas/index.md)** | flight | Plain `f64` math (through libm) generic over one `Float` trait, branch-free logic, fixed-size linear algebra, quaternions, rotations and spacing. | [Guide](atlas/index.md) | [`atlas`](api/atlas/index.html) |
| **[Mercury](mercury/index.md)** | host | The symbolic layer: its `Sym` implements Atlas's `Float`, so the same model code traces on CasADi for exact derivatives, generated C, ODEs, optimization and optimal control. Counterpart of Metis. | [Guide](mercury/index.md) | [`mercury`](api/mercury/index.html) |
| **[Vulcan](vulcan/index.md)** | flight | Physics generic over Atlas's `Float`: gravity, magnetic field, ephemeris, atmosphere, equations of motion, frames. Port of the C++ Vulcan. | [Guide](vulcan/index.md) | [`vulcan`](api/vulcan/index.html) |
| **Icarus** | host | Plant components, rates and dispersions; standalone runs. Port of the C++ Icarus. | Not yet started | |

The other crates of the graph (hermes, argus, athena, talos, helios,
medusa, daedalus) start when they have code and a consumer, in the order of
the [roadmap](architecture.md#roadmap); each has an issue.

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
