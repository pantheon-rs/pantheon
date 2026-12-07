# The `Float` trait and branching

Model code in pantheon-rs is generic over the [`Float`](../../api/atlas/trait.Float.html)
trait and written once. Numbers are plain `f64`; Mercury's `Sym`
implements the same trait to trace the code. This page is how to write it so it runs on the flight
target and still traces in Mercury.

## Writing generic code

Take `T: Float`, build constants with `T::from`, and use the arithmetic and
math functions as for `f64`. Arithmetic with an `f64` on the right needs no
conversion:

```rust
use atlas::Float;

/// Speed of sound in an ideal gas, m/s.
fn speed_of_sound<T: Float>(temperature: T) -> T {
    (temperature * (1.4 * 287.052_87)).sqrt()
}

/// Mach number from true airspeed and temperature.
fn mach<T: Float>(airspeed: T, temperature: T) -> T {
    airspeed / speed_of_sound(temperature)
}

let m = mach(340.0, 288.15);
assert!((m - 0.999).abs() < 1e-3);
```

`T::zero()` and `T::one()` come from `num_traits`, which `Float` implies.

On a concrete `f64`, `x.sin()` is `std`'s inherent method, not
`Float::sin`; inside `T: Float` code it is always `Float`'s. Write
`Float::sin(x)` when a concrete `f64` must take Atlas's libm path, as
Atlas's own tests do.

## Branching on values

Comparisons return `1` or `0` in the scalar type, and any nonzero
condition (NaN included) counts as true. [`if_else`](../../api/atlas/logic/fn.if_else.html)
picks between two values, [`select`](../../api/atlas/logic/fn.select.html)
takes the first value whose condition holds:

```rust
use atlas::{Float, ge, if_else, lt, select};

/// Ground reaction: zero in the air, a spring below the surface.
fn ground_force<T: Float>(altitude: T) -> T {
    if_else(ge(altitude, T::zero()), T::zero(), altitude * -5.0e4)
}

/// A three-regime drag coefficient.
fn cd<T: Float>(mach: T) -> T {
    select(
        [lt(mach, T::from(0.8)), lt(mach, T::from(1.2))],
        [T::from(0.025), T::from(0.05)],
        T::from(0.03),
    )
}

assert_eq!(ground_force(10.0), 0.0);
assert_eq!(ground_force(-0.01), 500.0);
assert_eq!(cd(1.0), 0.05);
```

Both arms are always computed, so keep each finite over the whole domain,
derivatives included. Floor a `sqrt` argument at a small positive value
with `max`, not at zero, and keep divisors away from zero, or a NaN in the
unused arm will poison derivatives in Mercury.

[`sigmoid_blend`](../../api/atlas/logic/fn.sigmoid_blend.html) is the
smooth version of a two-way switch, for optimizers that need a useful
derivative everywhere. [`clamp`](../../api/atlas/logic/fn.clamp.html),
[`and`](../../api/atlas/logic/fn.and.html), [`or`](../../api/atlas/logic/fn.or.html),
[`not`](../../api/atlas/logic/fn.not.html), [`all`](../../api/atlas/logic/fn.all.html)
and [`any`](../../api/atlas/logic/fn.any.html) complete the set.

## What may still use `if`

Anything known without values: sizes, loop counts, configuration flags,
`f64` constants. A scalar that is a known constant can be read with
[`Float::constant`](../../api/atlas/trait.Float.html#tymethod.constant),
always `Some` for `f64` and for a traced constant. Argument checks use it,
so they behave the same on both lanes:

```rust
use atlas::spacing::{SpacingError, geomspace};

let mut out = [0.0; 4];
assert_eq!(
    geomspace(0.0, 10.0, &mut out),
    Err(SpacingError::InvalidGeometricEndpoints)
);
```

## Do not compare with `==`

nalgebra's bounds make `Float` imply `PartialEq`, but `==` on a traced
value panics: a trace has nothing to compare. Use
[`eq`](../../api/atlas/logic/fn.eq.html) and `if_else` instead. No lint can
catch this in generic code; Mercury's tests trace every primitive, so the
panic fires there.

## Semantics both lanes share

| Operation | Result |
| --- | --- |
| `sign(x)` | `-1`, `1`, or `x` itself for `±0` and NaN (CasADi's definition) |
| `min`, `max` | the other value when one is NaN |
| `x % y` | C's `fmod`: sign of `x`; NaN for `y = 0` |
| `round` | half-way cases away from zero |
| `powi(n)` | `pow(x, n)`, one rounding |
