//! Deterministic edge-case, input-validation, and numerical-stability integration tests
//! for `zero-ring-core` (`vehicle`, `storm`, and `cup37` kernels).

use zero_ring_core::cup37::{
    run_cup37_signal_probe, simulate_cup37, validate_cup37_override, validate_cup37_probe,
    Cup37Parameters,
};
use zero_ring_core::storm::{
    scan_operating_envelope, simulate_jeddah, simulate_storm_batch, validate_envelope_axes,
    validate_storm_batch_inputs, validate_storm_inputs,
};
use zero_ring_core::vehicle::{
    make_jiading_160kph_scenario, simulate_vehicle, ScenarioConfig, SimulationResult,
};

fn assert_vehicle_result_finite(res: &SimulationResult) {
    assert!(!res.t.is_empty());
    for series in [
        &res.t,
        &res.vx,
        &res.vy,
        &res.r,
        &res.x_pos,
        &res.y_pos,
        &res.psi,
        &res.beta,
        &res.delta,
        &res.residual_margin,
        &res.mz_cmd,
        &res.mz_avail,
        &res.mz_deficit,
        &res.wind_y,
        &res.v_lyap,
    ] {
        assert!(series.iter().all(|v| v.is_finite()));
    }
    for mat in [
        &res.omega,
        &res.fz,
        &res.fx_tire,
        &res.fy_tire,
        &res.t_motor,
        &res.kappa,
        &res.alpha,
        &res.rho,
    ] {
        assert!(mat.iter().all(|row| row.iter().all(|v| v.is_finite())));
    }
    assert!(res.max_abs_y.is_finite());
    assert!(res.final_abs_y.is_finite());
    assert!(res.max_abs_yaw_rate.is_finite());
    assert!(res.max_abs_beta_deg.is_finite());
    assert!(res.max_healthy_rho.is_finite());
    assert!(res.min_residual_margin.is_finite());
    assert!(res.max_friction_violation.is_finite());
    assert!(res.final_speed_kph.is_finite());
}

#[test]
fn scenario_config_validation_rejects_non_finite_and_invalid_inputs() {
    let base = make_jiading_160kph_scenario(true);
    assert!(base.validate().is_ok());

    for bad_float in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut c = base.clone();
        c.v0_kph = bad_float;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.mu = bad_float;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.duration = bad_float;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.dt = bad_float;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.crosswind_base_mps = bad_float;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.vehicle.mass = bad_float;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.driver.max_steer = bad_float;
        assert!(c.validate().is_err());

        let mut c = base.clone();
        c.controller.mz_cmd_max = bad_float;
        assert!(c.validate().is_err());
    }

    // Structural, OOB, clamp-panic, division-by-zero, and capacity-overflow traps
    let mut bad_cases: Vec<ScenarioConfig> = Vec::new();

    for fw in [4usize, 99, usize::MAX] {
        let mut c = base.clone();
        c.fault_wheel = fw;
        bad_cases.push(c);
    }
    for sub in [0usize, 10_000] {
        let mut c = base.clone();
        c.n_substeps = sub;
        bad_cases.push(c);
    }
    for &(dur, dt) in &[(0.0, 0.001), (-1.0, 0.001), (1.0, 0.0), (1.0, -0.001), (1.0e5, 1.0e-5)] {
        let mut c = base.clone();
        c.duration = dur;
        c.dt = dt;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.v0_kph = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.mu = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.driver.reaction_delay = -0.05;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.driver.reaction_delay = 5000.0;
        bad_cases.push(c);
    }
    // Negative clamp limits that would otherwise panic `f64::clamp(-lim, lim)`
    {
        let mut c = base.clone();
        c.driver.max_steer = -0.1;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.driver.max_steer_rate = -0.1;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.controller.mz_cmd_max = -10.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.vehicle.t_motor_max = -10.0;
        bad_cases.push(c);
    }
    // Zero or out-of-range physical denominators
    {
        let mut c = base.clone();
        c.vehicle.mass = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.vehicle.iz = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.vehicle.lf = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.vehicle.rw = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.vehicle.jw = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.vehicle.kappa_peak = 0.0;
        bad_cases.push(c);
    }
    {
        let mut c = base.clone();
        c.vehicle.alpha_peak = 1.60;
        bad_cases.push(c);
    }

    for case in &bad_cases {
        assert!(case.validate().is_err(), "expected Err for {case:?}");
    }
}

#[test]
fn all_four_fault_wheels_maintain_finite_trajectories_and_mirror_symmetry() {
    for fw in 0..4 {
        for enabled in [true, false] {
            let mut cfg = make_jiading_160kph_scenario(enabled);
            cfg.duration = 2.0;
            cfg.fault_wheel = fw;
            if fw % 2 == 0 {
                // Left-side blowout kicks steering right (- -> + symmetry)
                cfg.fault_steer_kick_rad = 0.016;
                cfg.crosswind_base_mps = 3.5;
            }
            let res = simulate_vehicle(&cfg);
            assert_vehicle_result_finite(&res);
            assert!(
                res.max_friction_violation <= 1e-5,
                "fw={fw} enabled={enabled} violation={}",
                res.max_friction_violation
            );
            for (i, &ti) in res.t.iter().enumerate() {
                if ti >= cfg.fault_time {
                    assert_eq!(res.t_motor[i][fw], 0.0);
                }
            }
        }
    }

    // Exact lateral mirror symmetry between FL (0) with +wind/+kick and FR (1) with -wind/-kick
    let mut cfg_fl = make_jiading_160kph_scenario(true);
    cfg_fl.duration = 2.5;
    cfg_fl.fault_wheel = 0;
    cfg_fl.crosswind_base_mps = 3.5;
    cfg_fl.fault_steer_kick_rad = 0.016;

    let mut cfg_fr = make_jiading_160kph_scenario(true);
    cfg_fr.duration = 2.5;
    cfg_fr.fault_wheel = 1;
    cfg_fr.crosswind_base_mps = -3.5;
    cfg_fr.fault_steer_kick_rad = -0.016;

    let res_fl = simulate_vehicle(&cfg_fl);
    let res_fr = simulate_vehicle(&cfg_fr);
    // Note: 25-sweep sequential Gauss-Seidel coordinate descent visits active wheels in index order
    // ([1, 2, 3] vs [0, 2, 3] rather than mirrored [0, 3, 2]), leaving a ~0.33 mm QP residual;
    // the baseline plant (controller disabled) is exact mirror-symmetric.
    assert!(
        (res_fl.max_abs_y - res_fr.max_abs_y).abs() < 1e-3,
        "fl={} vs fr={}",
        res_fl.max_abs_y,
        res_fr.max_abs_y
    );
    assert!(
        (res_fl.final_speed_kph - res_fr.final_speed_kph).abs() < 5e-2,
        "fl={} vs fr={}",
        res_fl.final_speed_kph,
        res_fr.final_speed_kph
    );

    let mut base_fl = cfg_fl.clone();
    base_fl.controller.enabled = false;
    let mut base_fr = cfg_fr.clone();
    base_fr.controller.enabled = false;
    let b_fl = simulate_vehicle(&base_fl);
    let b_fr = simulate_vehicle(&base_fr);
    assert!(
        (b_fl.max_abs_y - b_fr.max_abs_y).abs() < 1e-9,
        "base fl={} vs fr={}",
        b_fl.max_abs_y,
        b_fr.max_abs_y
    );
}

#[test]
fn zero_wind_crawl_speed_and_fault_time_boundaries() {
    // Crawl speed + zero wind + zero reaction_delay
    let mut crawl = make_jiading_160kph_scenario(true);
    crawl.v0_kph = 2.5;
    crawl.mu = 0.85;
    crawl.duration = 1.5;
    crawl.crosswind_base_mps = 0.0;
    crawl.crosswind_gust_mps = 0.0;
    crawl.driver.reaction_delay = 0.0;
    let res_crawl = simulate_vehicle(&crawl);
    assert_vehicle_result_finite(&res_crawl);
    assert!(res_crawl.max_friction_violation <= 1e-5);
    assert!(!res_crawl.lane_departed);

    // Fault at t = 0.0
    let mut immediate = make_jiading_160kph_scenario(true);
    immediate.duration = 2.0;
    immediate.fault_time = 0.0;
    let res_imm = simulate_vehicle(&immediate);
    assert_vehicle_result_finite(&res_imm);
    assert!(res_imm.max_friction_violation <= 1e-5);
    assert!(res_imm.t_motor.iter().all(|m| m[1] == 0.0));

    // Fault after horizon (fault_time > duration => no fault occurs)
    let mut no_fault = make_jiading_160kph_scenario(true);
    no_fault.duration = 1.5;
    no_fault.fault_time = 10.0;
    no_fault.crosswind_base_mps = 1e-6;
    let res_nf = simulate_vehicle(&no_fault);
    assert_vehicle_result_finite(&res_nf);
    assert_eq!(res_nf.max_healthy_rho, 0.0);
    assert_eq!(res_nf.min_residual_margin, 1.0);
    assert!(res_nf.max_friction_violation <= 1e-5);
}

#[test]
fn multi_substep_rk4_and_long_horizon_25001_steps_stability() {
    let mut cfg1 = make_jiading_160kph_scenario(true);
    cfg1.duration = 2.5;
    cfg1.n_substeps = 1;
    let mut cfg4 = cfg1.clone();
    cfg4.n_substeps = 4;

    let r1 = simulate_vehicle(&cfg1);
    let r4 = simulate_vehicle(&cfg4);
    assert_vehicle_result_finite(&r4);
    assert!(r4.max_friction_violation <= 1e-5);
    assert!(
        (r1.max_abs_y - r4.max_abs_y).abs() < 5e-3,
        "1-substep {} vs 4-substep {}",
        r1.max_abs_y,
        r4.max_abs_y
    );

    // 25.0 s @ 1000 Hz = 25,001 steps numerical drift & stability stress test
    let mut long_cfg = make_jiading_160kph_scenario(true);
    long_cfg.duration = 25.0;
    long_cfg.dt = 0.001;
    let res_long = simulate_vehicle(&long_cfg);
    assert_eq!(res_long.t.len(), 25_001);
    assert_vehicle_result_finite(&res_long);
    assert!(
        res_long.max_friction_violation <= 1e-5,
        "max_friction_violation={}",
        res_long.max_friction_violation
    );
    assert!(!res_long.lane_departed);
    assert!(res_long.final_abs_y < 0.25);
}

#[test]
fn storm_and_envelope_validation_and_boundary_regimes() {
    assert!(validate_storm_inputs(120.0, 0.48, 0.0).is_ok());
    assert!(validate_storm_inputs(0.0, 0.48, 10.0).is_err());
    assert!(validate_storm_inputs(-5.0, 0.48, 10.0).is_err());
    assert!(validate_storm_inputs(120.0, 0.0, 10.0).is_err());
    assert!(validate_storm_inputs(120.0, 0.48, -0.1).is_err());
    assert!(validate_storm_inputs(f64::NAN, 0.48, 10.0).is_err());
    assert!(validate_storm_inputs(120.0, f64::INFINITY, 10.0).is_err());

    assert!(validate_storm_batch_inputs(&[], &[], &[], &[]).is_err());
    assert!(validate_storm_batch_inputs(&[120.0, 130.0], &[0.48], &[10.0, 10.0], &[true, true]).is_err());
    assert!(validate_storm_batch_inputs(&[120.0], &[0.48], &[f64::NAN], &[true]).is_err());

    assert!(validate_envelope_axes(&[], &[0.3], &[0.0]).is_err());
    assert!(validate_envelope_axes(&[100.0, 100.0], &[0.3], &[0.0]).is_err());
    assert!(validate_envelope_axes(&[120.0, 100.0], &[0.3], &[0.0]).is_err());
    assert!(validate_envelope_axes(&[100.0], &[0.0], &[0.0]).is_err());
    assert!(validate_envelope_axes(&[100.0], &[0.3], &[-1.0]).is_err());
    assert!(validate_envelope_axes(&[100.0], &[0.3], &[0.0, f64::NAN]).is_err());

    // Zero wind, near-zero wind, crawl speed, and severe gale
    for &(v0, mu, wind) in &[(5.0, 0.80, 0.0), (80.0, 0.50, 1e-6), (160.0, 0.20, 80.0)] {
        let tr = simulate_jeddah(v0, mu, wind, 77, true, true, None);
        assert!(tr.y_pos.iter().all(|v| v.is_finite()));
        assert!(tr.vx.iter().all(|v| v.is_finite()));
        assert!(tr.rho.iter().all(|r| r.iter().all(|v| v.is_finite())));
        assert!(tr.summary.max_friction_violation <= 1e-5);
    }

    let batch = simulate_storm_batch(&[40.0, 120.0], &[0.60, 0.48], &[0.0, 34.0], &[false, true], 77, true, None);
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|s| s.max_abs_y.is_finite() && s.max_friction_violation <= 1e-5));

    let env1 = scan_operating_envelope(&[100.0], &[0.55], &[0.0], 77, None);
    assert_eq!(env1.regions.len(), 1);
    assert!(env1.controlled[0].max_friction_violation <= 1e-5);
}

#[test]
fn cup37_validation_custom_parameters_nondefault_fs_and_long_hold() {
    let base = Cup37Parameters::default();
    assert!(base.validate().is_ok());

    let mut bad_p = base.clone();
    bad_p.duration = 0.0;
    assert!(bad_p.validate().is_err());

    let mut bad_p = base.clone();
    bad_p.fs = 800.0; // Nyquist == 400 Hz violates 20-400 Hz bandpass
    assert!(bad_p.validate().is_err());

    let mut bad_p = base.clone();
    bad_p.duration = 1.0; // <= t_lift_start (1.30)
    assert!(bad_p.validate().is_err());

    let mut bad_p = base.clone();
    bad_p.sensor_noise_std = -0.001;
    assert!(bad_p.validate().is_err());

    let mut bad_p = base.clone();
    bad_p.max_finger_vel = -0.01;
    assert!(bad_p.validate().is_err());

    let mut bad_p = base.clone();
    bad_p.delta_crit = 0.0;
    assert!(bad_p.validate().is_err());

    let mut bad_p = base.clone();
    bad_p.fill_ratio = 1.2;
    assert!(bad_p.validate().is_err());

    assert!(validate_cup37_override(&base, Some(&[0.0; 10])).is_err());
    assert!(validate_cup37_probe(&base, 0.0).is_err());
    assert!(validate_cup37_probe(&base, -10.0).is_err());
    assert!(validate_cup37_probe(&base, f64::NAN).is_err());

    // Custom fs (1250 Hz), 64-bit seed, custom fill_ratio & force target + probe replay
    let mut custom = Cup37Parameters::default();
    custom.fs = 1250.0;
    custom.seed = (1u64 << 33) + 77;
    custom.fill_ratio = 0.86;
    custom.f_target = 2.38;
    let probe = run_cup37_signal_probe(&custom, 160.0);
    assert!(probe.attenuation_db.is_finite() && probe.attenuation_db > 25.0);
    assert!(probe.fast_filter_delay_ms > 1.0 && probe.fast_filter_delay_ms < 8.0);

    let replay = simulate_cup37(true, &custom, Some(&probe.corrected_uv));
    assert!(replay.f_contact.iter().all(|v| v.is_finite()));
    assert!(!replay.buckled && !replay.slipped && !replay.spilled);
    assert!(replay.steady_force_p2p < 0.10);

    // Long 20.0 s (20,001-step) sustained hold stability
    let mut long_p = Cup37Parameters::default();
    long_p.duration = 20.0;
    let long_res = simulate_cup37(true, &long_p, None);
    assert_eq!(long_res.t.len(), 20_001);
    assert!(long_res.f_contact.iter().all(|v| v.is_finite()));
    assert!(long_res.water_rise_mm.iter().all(|v| v.is_finite()));
    assert!(!long_res.buckled && !long_res.slipped && !long_res.spilled);
    assert!(long_res.steady_force_p2p < 0.10, "p2p={}", long_res.steady_force_p2p);
}
