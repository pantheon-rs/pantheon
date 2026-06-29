# 0001: Organization And Repository Naming

Status: accepted  
Date: 2026-06-29

## Decision

Use `pantheon-rs` as the organization name.

Repository names should not be prefixed with `pantheon` or suffixed with `-rs`.
The organization already provides Rust context. Each repo should have a short,
meaningful name tied to its technical role.

Initial repo plan:

- `mercury` - generic math substrate
- `vulcan` - plant-model aerospace physics
- `icarus` - plant simulation module
- `atlas` - shared simulation, test, and execution platform primitives
- `medusa` - high-level simulation orchestration
- `daedalus` - visualization and analysis tooling

## Context

The previous C++ stack used Greek/Roman-inspired names such as `metis`, `vulcan`,
`icarus`, `daedalus`, `hermes`, and `atlas`. The Rust stack should preserve the
useful naming style while avoiding repo names that are just the organization name
with suffixes.

The math repo was initially discussed as `thales` after considering `euclid`,
`apollo`, `eudoxus`, `themis`, `vitruvius`, and related names. `euclid` has
strong math signal but is already associated with a large Rust geometry library.
The first repo was later renamed to `mercury`.

The architecture has three lanes:

- plant model lane: `mercury`, `vulcan`, `icarus`
- flight code lane: future repos for FSW/GNC executable modules, out of scope
  for now
- orchestration/tooling lane: `atlas`, `medusa`, and `daedalus`

The orchestration repo was briefly discussed as `hermes`, but was renamed to
`medusa` because `mercury` now uses the Roman counterpart of the Greek Hermes
identity.

## Consequences

- Repo names are clean: `pantheon-rs/mercury`, not `pantheon-rs/mercury-rs`.
- Crates inside a repo may use repo-qualified names, such as `mercury-core`.
- The organization can contain non-Rust support assets later without renaming
  every repo.
