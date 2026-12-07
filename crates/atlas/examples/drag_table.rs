//! A transonic drag-coefficient model written once over `Float`, tabulated
//! on a cosine-spaced Mach grid in a fixed-size array: no allocation, as
//! flight code needs. Two versions of the same step: `select` (a hard
//! switch, for simulation) and `sigmoid_blend` (smooth, for optimizers that
//! need a derivative everywhere).

#![allow(clippy::float_cmp)] // The endpoints are exact by contract.

use atlas::spacing::cosine_spacing;
use atlas::{Float, lt, select, sigmoid_blend};

/// Subsonic, transonic and supersonic plateaus, switched hard.
fn cd_switched<T: Float>(mach: T) -> T {
    select(
        [lt(mach, T::from(0.8)), lt(mach, T::from(1.2))],
        [T::from(0.025), T::from(0.05)],
        T::from(0.03),
    )
}

/// The same plateaus joined by smooth steps at Mach 0.8 and 1.2.
fn cd_smooth<T: Float>(mach: T) -> T {
    let rise = sigmoid_blend(
        mach,
        T::from(0.8),
        T::from(0.025),
        T::from(0.05),
        T::from(40.0),
    );
    sigmoid_blend(mach, T::from(1.2), rise, T::from(0.03), T::from(40.0))
}

fn main() -> Result<(), atlas::spacing::SpacingError> {
    // Fifteen Mach numbers on [0.3, 2.0], denser toward both ends, written
    // into a stack array.
    let mut mach = [0.0; 15];
    cosine_spacing(0.3, 2.0, &mut mach)?;

    println!("{:>6} {:>10} {:>10}", "Mach", "switched", "smooth");
    let mut previous = f64::NAN;
    for &m in &mach {
        let (hard, soft) = (cd_switched(m), cd_smooth(m));
        println!("{m:>6.3} {hard:>10.4} {soft:>10.4}");
        // Away from the switch points the two agree.
        if (m - 0.8).abs() > 0.15 && (m - 1.2).abs() > 0.15 {
            assert!((hard - soft).abs() < 1e-3, "Mach {m}: {hard} vs {soft}");
        }
        // The smooth model never jumps between neighboring grid points
        // by more than the plateau difference.
        if previous.is_finite() {
            assert!((soft - previous).abs() <= 0.025 + 1e-12);
        }
        previous = soft;
    }
    assert_eq!(mach[0], 0.3);
    assert_eq!(mach[14], 2.0);
    Ok(())
}
