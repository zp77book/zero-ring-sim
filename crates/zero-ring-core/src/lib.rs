//! Single-source-of-truth 1000 Hz Rust physics kernel for ZERO-POINT (《零点》).
//!
//! Jingxing Zero-Point Racing (#77) | https://zp77book.github.io/

pub mod cup37;
pub mod rng;
pub mod storm;
pub mod vehicle;

#[cfg(feature = "wasm")]
pub mod wasm_api;

#[cfg(feature = "python")]
pub mod py_api;

#[cfg(test)]
mod tests {
    use crate::cup37::{run_cup37_signal_probe, simulate_cup37, Cup37Parameters};
    use crate::rng::NumpyPcg64;
    use crate::storm::{
        scan_operating_envelope, simulate_jeddah, DEFAULT_MU, DEFAULT_SPEED_KPH, DEFAULT_WIND_MS,
        REGION_EARLY_DECEL_REQUEST, REGION_OUTSIDE, REGION_STABLE,
    };
    use crate::vehicle::{
        make_finland_140kph_scenario, make_jiading_160kph_scenario, simulate_vehicle,
        STATE_FRICTION_CIRCLE_SATURATED,
    };

    #[test]
    fn rng_matches_numpy_pcg64_seed_77() {
        let mut rng = NumpyPcg64::from_seed(77);
        let expected = [
            0.4277699642047284_f64,
            -0.5708375568864456,
            2.6544606897300973,
            -1.6085449528642095,
            0.6617156616641691,
            -0.14342594397899663,
        ];
        for (i, &exp) in expected.iter().enumerate() {
            let got = rng.standard_normal();
            assert!(
                (got - exp).abs() < 1e-12,
                "draw {i}: got {got}, expected {exp}"
            );
        }
    }

    #[test]
    fn jiading_160kph_matches_python_reference() {
        let active = simulate_vehicle(&make_jiading_160kph_scenario(true));
        let base = simulate_vehicle(&make_jiading_160kph_scenario(false));

        assert!(!active.lane_departed);
        assert!(!active.boundary_alarm_triggered);
        assert!((active.max_abs_y - 0.1793).abs() < 5e-4, "got {}", active.max_abs_y);
        assert!((active.final_abs_y - 0.1079).abs() < 5e-4, "got {}", active.final_abs_y);
        assert!((active.max_healthy_rho - 0.73069267).abs() < 1e-5, "got {}", active.max_healthy_rho);
        assert!(active.max_friction_violation <= 1e-6);

        assert!(base.lane_departed);
        assert!((base.max_abs_y - 2.1757).abs() < 5e-4, "got {}", base.max_abs_y);
    }

    #[test]
    fn finland_140kph_triggers_professor_lin_boundary_alarm() {
        let res = simulate_vehicle(&make_finland_140kph_scenario());
        assert!(res.lane_departed);
        assert!(res.boundary_alarm_triggered);
        assert_eq!(res.boundary_alarm_label, STATE_FRICTION_CIRCLE_SATURATED);
        let at = res.boundary_alarm_time.expect("alarm time");
        assert!((at - 0.715).abs() < 2e-3, "got alarm time {at}");
        assert!((res.max_abs_y - 8.9985).abs() < 2e-3, "got {}", res.max_abs_y);
        assert!(res.max_friction_violation <= 1e-6);
    }

    #[test]
    fn jeddah_34ms_matches_python_reference() {
        let active = simulate_jeddah(
            DEFAULT_SPEED_KPH,
            DEFAULT_MU,
            DEFAULT_WIND_MS,
            77,
            true,
            true,
            None,
        );
        let base = simulate_jeddah(
            DEFAULT_SPEED_KPH,
            DEFAULT_MU,
            DEFAULT_WIND_MS,
            77,
            false,
            true,
            None,
        );
        let over = simulate_jeddah(DEFAULT_SPEED_KPH, DEFAULT_MU, 60.0, 77, true, true, None);

        assert!(!active.summary.lane_departed);
        assert!(!active.summary.boundary_alarm_triggered);
        assert!(
            (active.summary.max_abs_y - 0.10780553081732892).abs() < 1e-6,
            "got {}",
            active.summary.max_abs_y
        );
        assert!(
            (active.summary.max_healthy_rho - 0.9479775642354565).abs() < 1e-6,
            "got {}",
            active.summary.max_healthy_rho
        );
        assert!(base.summary.lane_departed);
        assert!(
            (base.summary.max_abs_y - 5.225121431065843).abs() < 1e-5,
            "got {}",
            base.summary.max_abs_y
        );
        assert!(over.summary.lane_departed && over.summary.boundary_alarm_triggered);
        assert!((over.summary.boundary_alarm_time.unwrap() - 0.54).abs() < 2e-3);
    }

    #[test]
    fn operating_envelope_3528_cells_match_python_counts() {
        let speeds: Vec<f64> = (0..21).map(|i| 80.0 + 5.0 * (i as f64)).collect();
        let mus: Vec<f64> = (10..=65).map(|i| (i as f64) / 100.0).collect();
        let winds = [0.0, 18.0, 34.0];
        let grid = scan_operating_envelope(&speeds, &mus, &winds, 77, None);
        let c0 = grid.regions.iter().filter(|&&r| r == REGION_STABLE).count();
        let c1 = grid
            .regions
            .iter()
            .filter(|&&r| r == REGION_EARLY_DECEL_REQUEST)
            .count();
        let c2 = grid.regions.iter().filter(|&&r| r == REGION_OUTSIDE).count();
        assert_eq!((c0, c1, c2), (2241, 250, 1037));
    }

    #[test]
    fn cup37_closed_loop_and_crosstalk_probe_match_python() {
        let p = Cup37Parameters::default();
        let cl = simulate_cup37(true, &p, None);
        let ol = simulate_cup37(false, &p, None);
        let probe = run_cup37_signal_probe(&p, 180.0);

        assert!(!cl.buckled && !cl.slipped && !cl.spilled);
        assert!(cl.steady_force_p2p < 0.085, "p2p={}", cl.steady_force_p2p);
        assert!(
            (cl.steady_force_p2p - 0.0783).abs() < 5e-4,
            "p2p={}",
            cl.steady_force_p2p
        );
        assert!(ol.buckled && ol.spilled);
        assert!(
            (probe.attenuation_db - 36.23384).abs() < 0.05,
            "atten={}",
            probe.attenuation_db
        );
        assert!(probe.fast_filter_delay_ms < 8.0 && probe.fast_filter_delay_ms > 2.5);
    }
}
