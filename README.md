# pantheon-rs

`pantheon-rs` is an umbrella workspace for Rust aerospace, simulation, and
scientific-computing libraries.

The goal is not to rewrite the C++ stack line-for-line. The goal is to preserve
the useful architecture:

- one model written once and executed numerically, with AD, or as a symbolic trace
- deterministic simulation as a first-class design constraint
- strong math, units, and data contracts at the bottom of the stack
- a clear separation between plant models, flight code, and orchestration
- tooling, replay, logging, and visualization as products of the architecture

## System Lanes

`pantheon-rs` is organized around two execution lanes and the glue that holds
them together.

1. Plant model lane, in scope now: `mercury` -> `vulcan` -> `icarus`.
   This is non-flight-code modeling: differentiable math, aerospace physics, and
   the plant simulation module.
2. Flight code lane, out of scope for now: future repos for mission-critical FSW
   and GNC executable modules. These should stay separate from plant model code.
3. Orchestration and tooling lane, in scope as shared infrastructure: `atlas`,
   `medusa`, and `daedalus`.

## Repositories

Current and planned repository names are intentionally independent from the
organization name.

| Repo | Scope |
| --- | --- |
| `mercury` | Generic math substrate: scalar contract, AD facade, linalg facade, symbolic IR, sparsity, optimization |
| `vulcan` | Plant-model aerospace physics: frames, atmosphere, gravity, aero, EoM, mass properties |
| `icarus` | Plant simulation module: non-flight-code component model built from `mercury` and `vulcan` |
| `atlas` | Shared simulation/test/execution platform primitives: data structures, clocks, schemas, common implementations |
| `medusa` | High-level simulation orchestration: generic module lifecycle, execution, logging |
| `daedalus` | Visualization, graph tooling, analysis UI |

## Getting Started

```text
git clone https://github.com/pantheon-rs/pantheon ~/sources/pantheon-rs/pantheon
cd ~/sources/pantheon-rs/pantheon
nix develop
./scripts/setup.sh   # clone every org repo as a sibling
nix flake check      # what CI runs
```

Agents start at [AGENTS.md](AGENTS.md).

## Documentation

- [Docs Index](docs/README.md)
- [Architecture Overview](docs/architecture/overview.md)
- [Repository Map](docs/architecture/repo-map.md)
- [Trace Contract](docs/architecture/trace-contract.md)
- [Roadmap](docs/roadmap.md)
- [Decision Records](docs/decisions/)
- [Brainstorming](docs/brainstorming/)

## Current Status

This repo is the organization/meta repository for `pantheon-rs`. It owns
cross-repo architecture notes, decision records, brainstorming, and shared
tooling standards.

Implementation repositories, such as `mercury`, live as sibling repos under the
local `pantheon-rs/` checkout directory.
