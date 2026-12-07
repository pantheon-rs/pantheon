# Architecture

The target design of pantheon: what the crates are for, how a vehicle
composes them into simulations and flight software, and the order in which
they get built. It is the north star for every crate and pull request. Code
that disagrees with it either changes the code or changes this page in the
same pull request.

- The crate graph and the flight/host line are `nix/crate-layers.nix`
  (`crate-layers`); the [overview](index.md) draws them.
- A crate's own contracts live in its `crates/<name>/docs/`.
- This page is the one source of truth for the design and the order of
  work. Status, plans and open questions are
  [GitHub issues](https://github.com/pantheon-rs/pantheon/issues):
  [#106](https://github.com/pantheon-rs/pantheon/issues/106) tracks progress
  through one sub-issue per piece of work and links here instead of
  restating it.
- Change this page when the architecture changes, not to record progress.
  When a point here gains a check or lands in a crate's docs, delete it here.

## Principles

- **Write once, run at every level.** Physics, navigation, guidance and
  control are written once and run unchanged in model-in-the-loop, on a
  host in software-in-the-loop, and on the flight computer. A sim level
  changes where code runs and how bytes move, never the model code.
- **Numeric, derivative or symbolic from one source.** Numbers are plain
  `f64`. Model code is generic over one trait, `atlas::Float`, which `f64`
  implements, so the flight build compiles it to plain floating point. On
  the host, mercury's symbolic `Sym` implements the same trait and traces
  the same source for derivatives, trim, linearization and optimization.
  atlas holds the fundamental math and knows nothing of symbols; mercury
  holds the symbolic layer.
- **Two worlds.** Flight crates run on the flight computer; host crates
  may use `std` and CasADi. The checks under [Flight code](#flight-code)
  hold the line.
- **Deterministic.** A run is a pure function of build, scenario, parameters
  and seed. Time and randomness are passed in; model code reads no clock,
  environment or global RNG. A lockstep run replays bit for bit.
- **Vehicles live outside.** pantheon is the library. Each vehicle is its own
  repository that composes the crates, and owns its parameters, messages and
  campaigns.
- **Checked, not described.** A rule that can be a check becomes one, and
  this page then names the check instead of the rule.

## Roadmap

pantheon is built bottom-up in stages. Each stage builds only on the ones
before it, and model-in-the-loop comes first because it needs no hardware:
the whole closed loop runs in one process on a laptop or in CI, so every
later stage starts from GNC that already works.

```mermaid
flowchart LR
    S0[Foundations] --> S1[MIL] --> S2[SITL] --> S3[PITL] --> S4[HITL]
    subgraph nohw [No hardware]
        S0
        S1
        S2
    end
    subgraph hw [Hardware in the loop]
        S3
        S4
    end
    classDef focus stroke-width:3px
    class S1 focus
```

| Stage | Needs hardware | Crates | Done when |
| --- | --- | --- | --- |
| 0. Foundations | no | atlas, mercury | Flight math builds and runs bit-identically on host and target; mercury traces the same source |
| 1. MIL | no | vulcan, hermes, icarus, helios, argus, athena, medusa | A vehicle flies closed loop in one process, replays bit for bit, and runs a Monte Carlo campaign |
| 2. SITL | no | talos, helios transports and device models, daedalus | The flight binary runs in its own process against the plant over a FIFO or UDP |
| 3. PITL | the flight processor | helios following the target's clock | The flight binary runs on its processor against the simulated plant |
| 4. HITL | the flight computer and sensors | helios stimulus and bus taps | The flight computer runs with real sensors on its real buses |

Within MIL the crate graph sets the order:

1. vulcan: physics models over `Float`, checked against outside references.
2. hermes: messages, ports and schemas, and the `no_std` log writer.
3. icarus: plant components and lifecycle; an open-loop run of a plant
   alone, written to a log.
4. helios: one clock driving plant and GNC in one process.
5. argus and athena: navigation, guidance and control close the loop, first
   on truth, then on the state estimate.
6. medusa: Monte Carlo campaigns over helios runs.

A crate starts when it has code and a consumer in its stage. Each has an
issue; #106 tracks which are done.

## Crate roles

| Crate | World | Stage | Role |
| --- | --- | --- | --- |
| atlas | flight | 0 | Fundamental math on plain floats: the `Float` trait, branch-free logic, fixed-size linear algebra, rotations, time, the frame builder, counter-based random numbers |
| mercury | host | 0 | The symbolic layer on CasADi: `Sym` implements `Float`; tracing, derivatives, optimization, generated C |
| vulcan | flight | 1 | Physics models at several fidelities: Earth model, frames and time scales, atmosphere and wind, gravity, ephemerides, magnetic field, mass properties, equations of motion, sensor error processes, actuator dynamics; the state estimate type |
| icarus | host | 1 | The plant: components, lifecycle, integration, dispersions |
| hermes | flight | 1 | Messages, ports, ICD codecs, schemas, the log writer |
| helios | host | 1 | The driver: one clock, ports, devices, record and replay, run specs |
| argus | flight | 1 | Navigation and estimation |
| athena | flight | 1 | Guidance and control |
| medusa | host | 1 | Monte Carlo campaigns: sampling, fan-out, statistics |
| talos | flight | 2 | Flight executive: tasks, partitions, ports, health, logging |
| daedalus | host | 2 | Viewer and editor for every level |

Flight crates are differentiable too: they are generic over `atlas::Float`,
and mercury implements `Float` for its symbolic type, so a host crate traces
the same source that the flight build compiles. A flight crate also traces
its own models in its tests and examples, with mercury as a
dev-dependency: flight builds compile normal dependencies only, so CasADi
never reaches them.

Values stay plain floats (`T: Float`). Units and frames are metadata on signals and
messages, checked when signals are wired at load time on the host, and
carried in names (`v_ecef_mps`, `q_body_from_ned`). Unit- or frame-typed
values are not used: they fight both the symbolic trace and the flight build.
A frame change is a function that returns the rotation it applies, named for
it (`dcm_ned_from_ecef`); flight code has no runtime frame graph.

## A vehicle workspace

A vehicle lives in its own repository and composes pantheon crates. For a
vehicle named `vehicle`:

```mermaid
flowchart BT
    plant["vehicle-plant<br/>icarus, vulcan, mercury"]
    icd["vehicle-icd<br/>hermes"]
    gnc["vehicle-gnc<br/>argus, athena, vulcan"]
    fsw["vehicle-fsw<br/>talos"]
    sim["vehicle-sim<br/>helios, medusa, daedalus"]
    fsw --> gnc & icd
    sim --> plant & icd
```

Each box is a crate of the vehicle repository and the pantheon crates it
builds on; an arrow points from a crate to a crate it builds on.

- The plant never depends on the ICD: it produces typed values, never wire
  bytes.
- GNC depends on neither the plant nor the ICD: it never sees the truth
  model or the wire format.
- athena takes a state estimate, not argus, so GNC can feed guidance and
  control from argus or from truth.
- talos builds on no GNC crate; the flight binary composes them.

MIL needs only the plant, GNC and a sim executable. The ICD and the flight
binary join at SITL.

## Sim levels

The plant, ICD and GNC stay the same code at every level. A level changes
only where the code runs and how bytes move.

| Level | Plant side | Flight side | Link | Clock |
| --- | --- | --- | --- | --- |
| MIL | plant | GNC, same process | typed values | helios, as fast as possible |
| SITL | plant, device models | flight binary, own process | FIFO or UDP | helios, real time or faster |
| PITL | plant, device models | flight binary on the target | real bus | the target's tick; helios follows |
| HITL | stimulus, bus tap | flight binary on the flight computer, real sensors | real bus, direct | real time |

```mermaid
flowchart TB
    subgraph MIL
        direction LR
        p1[plant] <-->|typed values| g1[GNC]
    end
    subgraph SITL
        direction LR
        p2[plant, device models] <-->|FIFO or UDP| f2[flight binary process]
    end
    subgraph PITL
        direction LR
        p3[plant, device models] <-->|real bus| f3[flight binary on the target]
    end
    subgraph HITL
        direction LR
        p4[stimulus, bus tap] <-->|real sensors and buses| f4[flight computer]
    end
    MIL ~~~ SITL ~~~ PITL ~~~ HITL
```

Emulating hardware is three layers, each with one owner:

```mermaid
flowchart TB
    truth[truth] --> meas[Measurement model]
    meas -->|measurement| dev[Device model]
    dev -->|ICD messages| tx[Transport]
    tx -->|bytes| fsw[flight software]
```

| Layer | Does | Lives in | Bytes |
| --- | --- | --- | --- |
| Measurement model | truth to measurement: noise, bias, misalignment, quantization, latency | icarus component in the plant | no |
| Device model | the device's interface: config, acks, modes, status, faults | the sim, behind a helios device trait | ICD messages |
| Transport | moves bytes on time | helios, or a bus interface | yes |

MIL uses the first layer only. HITL replaces the first two with real sensors
and keeps only physical stimulus. On PITL, request/response buses (SPI, I²C)
need a bus emulator board: a host cannot meet their reply deadlines. The
cheaper PITL runs the flight binary on the target with its sensor drivers
swapped for a port that helios feeds over USB or serial; the real drivers
are then first exercised in HITL.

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

## Many vehicles

Nothing assumes one vehicle.

- icarus models several plants in one flat signal space. A vehicle is a
  namespace of components (`chaser.eom`, `target.eom`), not an object, and
  shared environment models (gravity, atmosphere, ephemeris) run once for
  all of them. Separation and docking are events between namespaces.
- helios runs any number of participants: plants, flight software instances
  and device models, each behind a transport. Participants can sit in one
  process, in several processes, or on several machines, and can mix levels
  (one vehicle on its flight computer, the others in SITL).
- Across machines helios keeps one clock in one of two modes: lockstep,
  where no participant starts a frame before its inputs for that frame
  arrive (deterministic, any speed), or real time against a shared clock
  (PTP) when hardware is in the loop. Only lockstep runs replay bit for bit.

## Truth and navigation models

Truth and navigation share vulcan's model code, not model choices. The
plant runs the highest fidelity it can afford, with sensor errors from
datasheets and test. argus runs what the filter can afford and covers the
rest with process noise.

A model-gap test runs one trajectory through both configurations and checks
the residuals fit inside the filter's process noise, so each simplification
is a reviewed number.

Sharing vulcan means a bug in it hits truth and navigation alike, where two
teams' separate code would catch it. vulcan is therefore checked against
outside references (SOFA/ERFA, published model test values, an independent
propagator, the C++ Vulcan's outputs as fixtures), never only against itself.

## Parameters

Parameters belong to the vehicle repository, not to pantheon. Each has one
typed, reviewed definition there: value, unit, frame, provenance, owner and
dispersion. The plant reads the truth value; the flight software reads its
knowledge value, which is the same entry unless an explicit override with a
reason says otherwise. The build generates the flight software's constant
tables (no parsing on the target), and every run log records the parameter
set's hash.

pantheon adds parameter tooling only when a second vehicle needs the same
code. hermes stays messages and their schemas.

## Monte Carlo

| Concern | Owner |
| --- | --- |
| Which parameters are uncertain, and how | the component that uses them, declared next to the model |
| A run reproduces exactly | helios: build, scenario, parameters and seed make the run spec |
| Sampling, fan-out, statistics | medusa |
| Which dispersions, ranges and pass/fail criteria | the vehicle repository's campaign config |

Seeds derive from campaign, run index, component and parameter through
atlas's counter-based RNG, so adding a dispersion does not change the others' draws.
medusa runs one process per run behind a runner (a local pool first), so a
crashed run does not stop the campaign and the same binary runs on a laptop
or a cluster.

## Data

Sim and flight write one format: MCAP with hermes schemas and atlas time,
through a `no_std` writer in hermes. talos writes it on the target; helios
and standalone icarus write it on the host.

- Logs record the inputs at every port, the scenario, the seed and the build
  identity, so replay re-runs a log and, for a lockstep run, compares
  outputs bit for bit.
- Messages carry sequence counters, so a dropped frame shows.
- HDF5, Parquet and CSV are exports, never written on the target.

## Flight code

- How flight code runs on a board is decided per vehicle, after MIL: as its
  own `no_std` binary with talos as the executive, or inside an existing
  autopilot as a static library behind a C interface. The flight crates
  build both ways. mercury's generated C is for optimization-based GNC.
- The ground link is MAVLink, defined as messages in the vehicle's ICD, so
  existing ground stations work.
- Flight code is generic over `Float` and flies in `f64`. An `f32` lane is
  added only when a vehicle's processor needs it; the first board, the Cube
  Orange, has a double-precision FPU.
- Checks that hold flight crates to these rules: `crate-layers` (no host
  crate or CasADi among normal and build dependencies; mercury only as a
  dev-dependency), `flight-build` (builds for a bare-metal
  Cortex-M target), `no-panic` (no panic path survives linking a probe
  that calls the flight crates' public `f64` entry points) and `arm-golden`
  (golden bit patterns match on the target CPU). The workspace denies
  `unsafe_code`.
