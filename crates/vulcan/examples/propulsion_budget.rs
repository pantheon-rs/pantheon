//! Three propulsion budgets: a kerosene first-stage engine's thrust and
//! specific impulse as the air thins, the Δv of the stage it drives; an
//! ion thruster's thrust and propellant from its power; and an
//! airliner's range and endurance from the Breguet equations.

use vulcan::atmosphere::ussa1976;
use vulcan::propulsion::{
    breguet_endurance_s, breguet_range_m, burn_time_s, delta_v_mps, electric_mass_flow_kgps,
    electric_thrust_n, exhaust_velocity_mps, mass_flow_kgps, propellant_mass_kg,
    specific_impulse_s, thrust_at_pressure_n,
};

fn main() {
    // An engine of 914 kN and 311 s in vacuum, with a 0.9 m² nozzle exit.
    let (vacuum_thrust_n, vacuum_isp_s, exit_area_m2) = (914_000.0, 311.0, 0.9);
    let mdot = mass_flow_kgps(vacuum_thrust_n, exhaust_velocity_mps(vacuum_isp_s));
    println!("engine mass flow {mdot:.1} kg/s");
    println!("{:>8} {:>12} {:>9}", "alt km", "thrust kN", "Isp s");
    for z_km in [0.0_f64, 5.0, 10.0, 20.0, 40.0, 80.0] {
        let thrust = thrust_at_pressure_n(
            vacuum_thrust_n,
            ussa1976::pressure_pa(z_km * 1000.0),
            exit_area_m2,
        );
        println!(
            "{z_km:>8.0} {:>12.1} {:>9.1}",
            thrust / 1000.0,
            specific_impulse_s(thrust, mdot)
        );
    }

    // Nine such engines on a stage of 420 t propellant and 30 t dry,
    // under a 120 t upper stack, counted at vacuum Isp.
    let (propellant_kg, dry_kg, payload_kg) = (420_000.0, 30_000.0, 120_000.0);
    let m0 = propellant_kg + dry_kg + payload_kg;
    let c = exhaust_velocity_mps(vacuum_isp_s);
    let dv = delta_v_mps(c, m0, m0 - propellant_kg);
    println!(
        "\nstage: burn {:.0} s, Δv {dv:.0} m/s; the first 1 km/s costs {:.0} t",
        burn_time_s(propellant_kg, 9.0 * mdot),
        propellant_mass_kg(1000.0, m0, c) / 1000.0
    );

    // A 4.5 kW xenon ion thruster at 4000 s and 65% efficiency.
    let c_ion = exhaust_velocity_mps(4000.0);
    let thrust = electric_thrust_n(4500.0, 0.65, c_ion);
    let flow = electric_mass_flow_kgps(4500.0, 0.65, c_ion);
    let year_s = 365.25 * 86_400.0;
    println!(
        "\nion: {:.0} mN, {:.1} kg of xenon a year of thrusting, {:.2} km/s on a 2 t spacecraft",
        thrust * 1000.0,
        flow * year_s,
        delta_v_mps(c_ion, 2000.0, 2000.0 - flow * year_s) / 1000.0
    );

    // An airliner at 230 m/s, L/D 17 and TSFC 0.6 /h, burning 15 t of 70 t.
    let tsfc_kgpns = 0.6 / 3600.0 / vulcan::constants::physics::G0_MPS2;
    let (m_start, m_end) = (70_000.0, 55_000.0);
    println!(
        "\ncruise: {:.0} km in {:.1} h",
        breguet_range_m(230.0, tsfc_kgpns, 17.0, m_start, m_end) / 1000.0,
        breguet_endurance_s(tsfc_kgpns, 17.0, m_start, m_end) / 3600.0
    );
}
