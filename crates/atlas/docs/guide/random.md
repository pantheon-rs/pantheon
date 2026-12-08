# Random numbers

[`random`](../../api/atlas/random/index.html) gives random draws that are
pure functions of a key and an index. Nothing carries state, so a
simulation replays bit for bit, on the host and on the flight target, and
adding a stream or skipping draws changes no other draw.

```rust
use atlas::linalg::Matrix2;
use atlas::random::{Key, correlated_gaussian, normal, uniform};

// One stream per thing that draws: here a sensor's noise in run 12 of a
// campaign. Names hash to ids with a fixed, documented hash.
let key = Key::from_ids(&[2026, 12, Key::id("imu"), Key::id("accel_noise")]);

// Draw i of the stream, at any i, in any order.
let first = normal(&key, 0);
let millionth = normal(&key, 999_999);
assert_eq!(first.to_bits(), normal(&key, 0).to_bits());
assert!(first.is_finite() && millionth.is_finite());
assert!((0.0..1.0).contains(&uniform(&key, 3)));

// Correlated noise from the lower Cholesky factor of its covariance.
let l = Matrix2::new(0.2, 0.0, 0.05, 0.1);
let pair = correlated_gaussian(&key, 7, &l);
assert!(pair.iter().all(|x| x.is_finite()));
```

| Function | Draw |
| --- | --- |
| `philox4x64` | the Philox4x64-10 block function, bit-exact with Random123 and `NumPy` |
| `random_u64` | 64 random bits |
| `uniform`, `uniform_in` | uniform on `[0, 1)` in steps of `2⁻⁵³`, or on `[low, high)` |
| `uniform_int` | an integer on `[low, high]`, bias below `span / 2⁶⁴` |
| `normal`, `normal_with` | standard normal by Box–Muller, or with a mean and standard deviation |
| `gaussian::<N>` | `N` independent standard normals |
| `correlated_gaussian` | `L z`: zero mean, covariance `L Lᵀ` |

## Keys

A key names a stream. `Key::from_ids` absorbs a tuple of ids through the
generator itself, so it depends on every id and their order and on nothing
else; `Key::id` hashes a name with 64-bit FNV-1a. Derive one key per
quantity that draws (component and parameter, under campaign and run), and
the draws of one never move when another is added.

Uniform and normal draws of the same key come from separate counter
domains, so they never share bits.

## Determinism

The generator is integer arithmetic, and the normal draws use only `libm`'s
`ln`, `sqrt`, `sin` and `cos`, so every target computes the same bits. The
`arm-golden` check runs pinned draws on a Cortex-M4F to hold that.
