# Architecture

How the pantheon crates fit together into a vehicle's simulations and flight
software. This page holds only what code and checks cannot yet carry: crate
roles, the boundaries between them, and the decisions that cross crates.

- The crate graph and the flight/host line are `nix/crate-layers.nix`
  (`crate-layers`); the [overview](index.md) draws them.
- A crate's own contracts live in its `crates/<name>/docs/`.
- Status, plans and open questions are
  [GitHub issues](https://github.com/pantheon-rs/pantheon/issues).
- Change this page when the architecture changes, not to record progress.
  When a point here gains a check or lands in a crate's docs, delete it here.

## Crate roles

This is the target. A crate's own docs say what exists today.

| Crate | World | Role |
| --- | --- | --- |
| atlas | flight | `Real`, branch-free logic, fixed-size math, time, the frame builder |
| mercury | host | CasADi: tracing, derivatives, optimization, generated C |
| vulcan | flight | Physics models at several fidelities; the state estimate type |
| argus | flight | Navigation and estimation |
| athena | flight | Guidance and control |
| hermes | flight | Messages, ports, ICD codecs, schemas, the log writer |
| talos | flight | Flight executive: tasks, partitions, ports, health, logging |
| icarus | host | The plant: components, lifecycle, integration, dispersions |
| helios | host | The driver: one clock, ports, devices, record and replay, run specs |
| medusa | host | Monte Carlo campaigns: sampling, fan-out, statistics |
| daedalus | host | Viewer and editor for every level |

Flight crates build for the target and never link CasADi. Physics, navigation
and control are still differentiable: they are generic over `atlas::Real`,
and mercury implements `Real` for its symbolic type, so a host crate traces
the same source that the flight build compiles to `f32` or `f64`.

Types stay plain `Real`. Units and frames are metadata on signals and
messages, checked when signals are wired at load time on the host, and
carried in names (`v_ecef_mps`, `q_body_from_ned`). Unit- or frame-typed
values are not used: they fight both the symbolic trace and the flight build.

## A vehicle workspace

A vehicle lives in its own repository and composes pantheon crates:

```text
drone-plant   icarus, vulcan, mercury       the truth model, owned by modsim
drone-icd     hermes                        the vehicle's messages and buses, owned by FSW
drone-gnc     argus, athena, vulcan         navigation, guidance and control
drone-fsw     talos, drone-gnc, drone-icd   the flight binary
drone-sim     helios, medusa, daedalus,     the sim executables: one per level, device models
              drone-plant, drone-icd
```

- drone-plant never depends on drone-icd: the plant produces typed values,
  never wire bytes.
- drone-gnc depends on neither drone-plant nor drone-icd: GNC never sees
  the truth model or the wire format.
- athena takes a state estimate, not argus, so drone-gnc can feed guidance
  and control from argus or from truth.
- talos builds on no GNC crate; drone-fsw composes them.

## Sim levels

The plant, ICD and GNC stay the same code at every level. A level changes
only where the code runs and how bytes move.

| Level | Plant side | Flight side | Link | Clock |
| --- | --- | --- | --- | --- |
| MIL | drone-plant | drone-gnc, same process | typed values | helios, as fast as possible |
| SITL | drone-plant, device models | drone-fsw, own process | FIFO or UDP | helios, real time or faster |
| PITL | drone-plant, device models | drone-fsw on the target | real bus | the target's tick; helios follows |
| HITL | stimulus, bus tap | drone-fsw on the flight computer, real sensors | real bus, direct | real time |

Emulating hardware is three layers, each with one owner:

| Layer | Does | Lives in | Bytes |
| --- | --- | --- | --- |
| Measurement model | truth to measurement: noise, bias, misalignment, quantization, latency | icarus component in drone-plant | no |
| Device model | the device's interface: config, acks, modes, status, faults | drone-sim, behind a helios device trait | drone-icd messages |
| Transport | moves bytes on time | helios, or a bus interface | yes |

MIL uses the first layer only. HITL replaces the first two with real sensors
and keeps only physical stimulus. On PITL, request/response buses (SPI, I²C)
need a bus emulator board: a host cannot meet their reply deadlines. The
cheaper PITL is drone-fsw on the target with its sensor drivers swapped for
a port that helios feeds over USB or serial; the real drivers are then first
exercised in HITL.

## Time, lifecycle and events

- helios owns the one clock. It builds one major frame from the rates that
  components and ports declare. On PITL and HITL it follows the target.
- icarus owns the plant's lifecycle and integration: provision (allocate,
  register signals), stage (initial conditions, trim), step, reset. Trim and
  linearization come from tracing the same components through mercury.
- `icarus::run` drives the same components alone, for open-loop runs, with
  atlas's frame builder.
- Events split by owner. Physical events of the plant (burnout, touchdown)
  are detected and applied in icarus, so standalone runs have them; icarus
  also reports them to helios. Events that cross participants (a commanded
  separation, an injected fault, a Monte Carlo scheduled event) go through
  helios, which applies them at frame boundaries and routes them through
  ports.
- A run is a pure function of build, scenario, parameters and seed. Time and
  randomness are passed in; model code reads no clock, environment or global
  RNG.

## Many vehicles

Nothing assumes one vehicle.

- icarus models several plants in one flat signal space. A vehicle is a
  namespace of components (`chaser.eom`, `target.eom`), not an object, and
  shared environment models (gravity, atmosphere, ephemeris) run once for
  all of them. Separation and docking are events between namespaces.
- helios runs any number of participants: plants, FSW instances and device
  models, each behind a transport. Participants can sit in one process, in
  several processes, or on several machines, and can mix levels (one vehicle
  on its flight computer, the others in SITL).
- Across machines helios keeps one clock in one of two modes: lockstep,
  where no participant starts a frame before its inputs for that frame
  arrive (deterministic, any speed), or real time against a shared clock
  (PTP) when hardware is in the loop. Only lockstep runs replay bit for bit.

## Truth and navigation models

Truth and navigation share vulcan's model code, not model choices. drone-plant
runs the highest fidelity it can afford, with sensor errors from datasheets
and test. argus runs what the filter can afford and covers the rest with
process noise.

A model-gap test runs one trajectory through both configurations and checks
the residuals fit inside the filter's process noise, so each simplification
is a reviewed number.

Sharing vulcan means a bug in it hits truth and navigation alike, where two
teams' separate code would catch it. vulcan is therefore checked against
outside references (SOFA/ERFA, published model test values, an independent
propagator, the C++ Vulcan's outputs as fixtures), never only against itself.

## Parameters

Parameters belong to the vehicle repository that builds the vehicle, not to
pantheon. Each has one typed, reviewed definition there: value, unit, frame,
provenance, owner and dispersion. The plant reads the truth value; the
flight software reads its knowledge value, which is the same entry unless an
explicit override with a reason says otherwise. The build generates the
flight software's constant tables (no parsing on the target), and every run
log records the parameter set's hash.

pantheon adds parameter tooling only when a second vehicle needs the same
code. hermes stays messages and their schemas.

## Monte Carlo

| Concern | Owner |
| --- | --- |
| Which parameters are uncertain, and how | the component that uses them, declared next to the model |
| A run reproduces exactly | helios: build, scenario, parameters and seed make the run spec |
| Sampling, fan-out, statistics | medusa |
| Which dispersions, ranges and pass/fail criteria | the vehicle repository's campaign config |

Seeds derive from campaign, run index, component and parameter through a
counter-based RNG, so adding a dispersion does not change the others' draws.
medusa runs one process per run behind a runner (a local pool first), so a
crashed run does not stop the campaign and the same binary runs on a laptop
or a cluster.

## Data

Sim and flight write one format: MCAP with hermes schemas and atlas time,
through a `no_std` writer in hermes. talos writes it on the target; helios
and standalone icarus write it on the host.

- Logs record the inputs at every port, the scenario, the seed and the build
  identity, so replay re-runs a log and compares outputs bit for bit.
- Messages carry sequence counters, so a dropped frame shows.
- HDF5, Parquet and CSV are exports, never written on the target.

## Flight code

- The flight software owns its board: Rust built `no_std`, with talos as the
  executive on bare metal and no third-party autopilot underneath. Board
  support (clocks, timers, buses, outputs) is a crate per board in the
  vehicle repository; drone-fsw's device drivers decode with drone-icd.
- Where flight code must join someone else's C codebase, the same crates
  build as a static library behind a C interface. mercury's generated C is
  for optimization-based GNC.
- Target rules for flight crates, each to become a check as the crates land:
  no `unsafe` outside named wrapper modules (`#![forbid(unsafe_code)]`
  first), no floating-point paths that change bits between host and target,
  and golden vectors run on x86 and on the target architecture.
- Flight code is generic over `Real`, which has `f32` and `f64` lanes, and
  every flight crate builds for the target in both. Which a vehicle flies in
  follows its processor and is the vehicle's choice.
