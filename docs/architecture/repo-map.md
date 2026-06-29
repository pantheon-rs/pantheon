# Repository Map

The organization name is `pantheon-rs`. Repositories do not use a shared
`pantheon-*` prefix; each repo name carries its own technical meaning.

## Plant Model Lane

This lane is non-flight-code plant modeling. It owns differentiable math,
aerospace physics, and the plant simulation module.

### mercury

Generic math and differentiable-computing substrate.

Responsibilities:

- scalar traits and math operations
- numeric, AD, and symbolic execution contracts
- vector/matrix facade
- dense derivative APIs
- symbolic expression IR
- sparsity patterns and graph coloring
- root finding and optimization interfaces
- derivative testing utilities

`mercury` should remain useful outside aerospace.

### vulcan

Stateless aerospace physics library for plant models.

Responsibilities:

- frames and coordinate transforms
- atmosphere, gravity, wind
- aerodynamics helpers and table models
- propulsion primitives
- 6DOF equations of motion
- mass property aggregation
- spatial algebra where it simplifies force/moment accounting

`vulcan` depends on `mercury`, but not on `icarus` or the high-level
orchestration platform.

### icarus

Plant simulation module.

Responsibilities:

- component lifecycle: provision, stage, step
- plant-model components
- plant-model signal declarations
- plant-model scheduling constraints
- deterministic stepping of non-flight-code physics modules
- Monte Carlo execution without putting Monte Carlo logic in physics code

`icarus` composes `vulcan` models but should not own physics formulas or the
generic orchestration platform.

## Flight Code Lane

This lane is out of scope for the current repos.

Future repos may hold:

- executable mission-critical FSW modules
- GNC algorithms
- estimators, guidance, navigation, control, mode logic
- flight-code-facing interfaces and test harnesses

Flight code should not depend on plant-model implementation details. Plant model
code should not embed flight code.

## Orchestration And Tooling Lane

This lane provides shared infrastructure and glue for plant modules, future
flight-code modules, tests, logging, replay, and visualization.

### atlas

Common simulation, test, and execution platform primitives.

Responsibilities:

- shared data structures
- clocks and timebase implementations
- common execution and test utilities
- module interface schemas
- scenario and run description schemas
- deterministic seed and replay primitives where they are platform-level

`atlas` should be generic infrastructure. It should not own plant physics or FSW
algorithms.

### medusa

High-level simulation orchestration platform.

Responsibilities:

- generic module lifecycle
- process and module execution
- orchestration of plant modules and future flight-code modules
- logging and run metadata
- transport and IPC adapters
- SITL/HITL execution wiring where appropriate

`medusa` should orchestrate modules without assuming that a module is plant code
or flight code.

### daedalus

Visualization and analysis tooling.

Responsibilities:

- signal browser
- plots and telemetry inspection
- topology graph visualization
- replay controls
- graph export and derivative diagnostics

## Boundary Rules

- `mercury` must not depend on aerospace concepts.
- `vulcan` must not depend on `icarus`.
- `icarus` may depend on `vulcan` and `mercury`.
- `atlas` should stay generic and avoid plant-model or flight-code assumptions.
- The high-level orchestration platform should execute generic modules, not own
  plant physics or FSW algorithms.
- `daedalus` should consume graph, signal, telemetry, and replay interfaces
  without becoming a required dependency for hot-loop execution.
