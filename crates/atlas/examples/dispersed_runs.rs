//! A Monte Carlo campaign's dispersions drawn from counter-based streams:
//! each run and parameter has its own key, so any run can be replayed on its
//! own, and adding a dispersed parameter leaves every other draw unchanged.

use atlas::random::{Key, normal_with, uniform_in};

/// The dispersed parameters of one run.
#[derive(Debug)]
struct Dispersions {
    thrust_scale: f64,
    dry_mass_kg: f64,
    /// Added later in the campaign's life.
    wind_speed_mps: Option<f64>,
}

/// The stream of `parameter` in `run` of `campaign`.
fn stream(campaign: u64, run: u64, parameter: &str) -> Key {
    Key::from_ids(&[campaign, run, Key::id("vehicle"), Key::id(parameter)])
}

fn draw(campaign: u64, run: u64, with_wind: bool) -> Dispersions {
    Dispersions {
        thrust_scale: normal_with(&stream(campaign, run, "thrust_scale"), 0, 1.0, 0.01),
        dry_mass_kg: normal_with(&stream(campaign, run, "dry_mass"), 0, 1_200.0, 5.0),
        wind_speed_mps: with_wind.then(|| uniform_in(&stream(campaign, run, "wind"), 0, 0.0, 15.0)),
    }
}

fn main() {
    let campaign = 2026;
    println!(
        "{:>4} {:>8} {:>10} {:>8}",
        "run", "thrust", "dry kg", "wind m/s"
    );
    for run in 0..5 {
        let d = draw(campaign, run, true);
        println!(
            "{run:>4} {:>8.4} {:>10.2} {:>8.2}",
            d.thrust_scale,
            d.dry_mass_kg,
            d.wind_speed_mps.unwrap_or(f64::NAN)
        );
    }

    // Run 3 alone, replayed: the same bits as in the campaign.
    let replay = draw(campaign, 3, true);
    let again = draw(campaign, 3, true);
    assert_eq!(replay.thrust_scale.to_bits(), again.thrust_scale.to_bits());

    // The campaign before wind was dispersed draws the same thrust and mass.
    let before = draw(campaign, 3, false);
    assert_eq!(before.thrust_scale.to_bits(), replay.thrust_scale.to_bits());
    assert_eq!(before.dry_mass_kg.to_bits(), replay.dry_mass_kg.to_bits());
    println!(
        "\nrun 3 replays bit for bit, and adding wind moved none of its other draws: {before:?}"
    );
}
