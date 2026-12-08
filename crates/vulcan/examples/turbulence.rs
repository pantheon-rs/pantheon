//! Turbulence for an aircraft descending through the boundary layer: the
//! MIL-F-8785C intensities and scale lengths at each height, the mean
//! wind from a logarithmic profile, and a minute of Dryden and von Kármán
//! gusts whose sample RMS is printed beside the model's.

use atlas::random::Key;
use vulcan::dryden::{self, DrydenDraws, DrydenState};
use vulcan::turbulence::{GustRateState, Severity, Spectrum, gust_rates_step, mil_spec_params};
use vulcan::von_karman::{self, VonKarmanDraws, VonKarmanState};
use vulcan::wind_profile::{ROUGHNESS_OPEN_M, log_law_factor};

fn main() {
    let severity = Severity::Moderate;
    let w20 = severity.wind_20ft_mps();
    println!("Moderate turbulence, W20 = {w20:.2} m/s");
    println!(
        "{:>7} {:>8} {:>7} {:>7} {:>8} {:>8}",
        "h m", "wind m/s", "σu m/s", "σw m/s", "Lu m", "Lw m"
    );
    for h in [10.0, 50.0, 150.0, 300.0, 450.0, 600.0, 3_000.0] {
        let p = mil_spec_params(h, w20, severity.exceedance(), Spectrum::Dryden);
        // The mean wind, from W20 at 20 ft (6.1 m) over open grassland,
        // within the surface layer where the logarithmic profile holds.
        let wind = if h <= 150.0 {
            format!(
                "{:.2}",
                w20 * log_law_factor(h, 6.096, ROUGHNESS_OPEN_M, 0.0)
            )
        } else {
            "-".to_string()
        };
        println!(
            "{h:>7.0} {wind:>8} {:>7.2} {:>7.2} {:>8.0} {:>8.0}",
            p.sigma_u_mps, p.sigma_w_mps, p.l_u_m, p.l_w_m
        );
    }

    // One minute at 300 m and 70 m/s, at 100 Hz, from the stationary
    // distribution; a 10 m wingspan for the angular rates.
    let (h, v, dt, span) = (300.0, 70.0, 0.01, 10.0);
    let key = Key::from_ids(&[2026, Key::id("turbulence example")]);
    let dryden_params = mil_spec_params(h, w20, severity.exceedance(), Spectrum::Dryden);
    let karman_params = mil_spec_params(h, w20, severity.exceedance(), Spectrum::VonKarman);
    let mut dryden_state = DrydenState::stationary(&DrydenDraws::from_key(&key, 0));
    let mut karman_state = VonKarmanState::stationary(&VonKarmanDraws::from_key(&key, 0));
    let mut rates_state = GustRateState::default();
    let (mut sum_dryden, mut sum_karman, mut sum_rates) = ([0.0; 3], [0.0; 3], [0.0; 3]);
    let steps = 6_000_u32;
    for k in 1..=u64::from(steps) {
        let (next, gust) = dryden::step(
            &dryden_state,
            &dryden_params,
            v,
            dt,
            &DrydenDraws::from_key(&key, k),
        );
        dryden_state = next;
        let (next, rates) = gust_rates_step(
            &rates_state,
            &dryden_params,
            span,
            v,
            dt,
            &gust,
            atlas::random::normal(&key, k),
        );
        rates_state = next;
        let (next, karman) = von_karman::step(
            &karman_state,
            &karman_params,
            v,
            dt,
            &VonKarmanDraws::from_key(&key, k),
        );
        karman_state = next;
        for axis in 0..3 {
            sum_dryden[axis] += gust[axis] * gust[axis];
            sum_karman[axis] += karman[axis] * karman[axis];
            sum_rates[axis] += rates[axis] * rates[axis];
        }
    }
    let rms = |sum: f64| (sum / f64::from(steps)).sqrt();
    println!();
    let scale_lengths = v * 60.0 / dryden_params.l_u_m;
    println!(
        "One minute at {h} m and {v} m/s, about {scale_lengths:.0} scale lengths (sample RMS):"
    );
    println!("{:>12} {:>8} {:>8} {:>8}", "", "u m/s", "v m/s", "w m/s");
    println!(
        "{:>12} {:>8.2} {:>8.2} {:>8.2}",
        "model σ", dryden_params.sigma_u_mps, dryden_params.sigma_v_mps, dryden_params.sigma_w_mps
    );
    println!(
        "{:>12} {:>8.2} {:>8.2} {:>8.2}",
        "Dryden",
        rms(sum_dryden[0]),
        rms(sum_dryden[1]),
        rms(sum_dryden[2])
    );
    println!(
        "{:>12} {:>8.2} {:>8.2} {:>8.2}",
        "von Kármán",
        rms(sum_karman[0]),
        rms(sum_karman[1]),
        rms(sum_karman[2])
    );
    println!(
        "Gust rates (Dryden), RMS: p {:.4}, q {:.4}, r {:.4} rad/s",
        rms(sum_rates[0]),
        rms(sum_rates[1]),
        rms(sum_rates[2])
    );
}
