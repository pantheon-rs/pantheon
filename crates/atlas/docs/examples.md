# Examples

Complete programs in [`crates/atlas/examples/`](https://github.com/pantheon-rs/pantheon/tree/main/crates/atlas/examples).
CI builds and runs every one of them, so they stay in step with the API.
Run one from the repository root; `just example atlas` lists them and `just examples atlas` runs them all:

```bash
just example atlas attitude_propagation
```

| Example | What it shows |
| --- | --- |
| [`attitude_propagation`](#attitude_propagation) | Propagating attitude under a constant body rate, exactly and by an Euler step |
| [`dispersed_runs`](#dispersed_runs) | Monte Carlo dispersions from counter-based streams: any run replays alone, and adding a parameter moves no other draw |
| [`drag_table`](#drag_table) | A drag model with hard and smooth switches, tabulated without allocating |
| [`lift_table`](#lift_table) | A lift-coefficient map over Mach and angle of attack in a fixed-size table, clamped and extrapolated |
| [`gimbal_lock`](#gimbal_lock) | How Euler-angle recovery degrades near 90° pitch, and how quaternions do not |

## attitude_propagation

Attitude propagation under a constant body rate, two ways: the exact step `q ← q ⊗ exp(ω dt / 2)` and a first-order Euler step of `q̇ = ½ q ⊗ (0, ω)` with renormalization, both checked against the closed form.

```rust,ignore
{{#include ../examples/attitude_propagation.rs}}
```

## dispersed_runs

A campaign disperses thrust and dry mass per run, each parameter with its
own key derived from campaign, run, component and parameter. A run drawn
alone matches the campaign bit for bit, and dispersing a new parameter
(wind) leaves the existing draws where they were.

```rust,ignore
{{#include ../examples/dispersed_runs.rs}}
```

## drag_table

A transonic drag-coefficient model written once over `Float`, with `select` for a hard switch and `sigmoid_blend` for a smooth one, tabulated on a cosine-spaced Mach grid in a fixed-size array.

```rust,ignore
{{#include ../examples/drag_table.rs}}
```

## gimbal_lock

As pitch approaches 90°, recovering Euler angles from a quaternion loses about `ε / cos(pitch)`, while the quaternion's own round trip through a rotation matrix stays within a few `ε`. At lock, roll is set to zero and the rotation is kept.

```rust,ignore
{{#include ../examples/gimbal_lock.rs}}
```

## lift_table

A lift-coefficient map from thin-airfoil theory with the Prandtl-Glauert correction, sampled on a coarse Mach and angle-of-attack grid in a `Table2`, looked up against the formula, and continued past the last angle by each extrapolation mode.

```rust,ignore
{{#include ../examples/lift_table.rs}}
```
