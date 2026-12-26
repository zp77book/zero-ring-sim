//! PyO3 native extension module `zero_ring_sim._rust_core` (`feature = "python"`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

use crate::cup37::{
    run_cup37_signal_probe, simulate_cup37, validate_cup37_override, validate_cup37_probe,
    Cup37Parameters,
};
use crate::storm::{
    scan_operating_envelope, simulate_jeddah, simulate_storm_batch, validate_envelope_axes,
    validate_storm_batch_inputs, validate_storm_inputs, StormSummaryScalar,
};
use crate::vehicle::{
    simulate_vehicle, DriverParams, ScenarioConfig, VehicleParams, ZeroRingControllerParams,
};

fn validate_seed_i128(seed: i128) -> PyResult<u64> {
    if seed < 0 || seed > (u64::MAX as i128) {
        return Err(PyValueError::new_err("seed must be an integer in [0, 2^64 - 1]"));
    }
    Ok(seed as u64)
}

fn get_f64(d: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match d.get_item(key)? {
        Some(v) => {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!("{key} must be a finite number, not bool")));
            }
            v.extract::<f64>()
        }
        None => Ok(default),
    }
}

fn get_usize(d: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    match d.get_item(key)? {
        Some(v) => {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!("{key} must be an integer, not bool")));
            }
            let val = v.extract::<i128>()?;
            if val < 0 || val > (usize::MAX as i128) {
                return Err(PyValueError::new_err(format!("{key} must be a non-negative integer")));
            }
            Ok(val as usize)
        }
        None => Ok(default),
    }
}

fn get_bool(d: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match d.get_item(key)? {
        Some(v) => v.extract::<bool>(),
        None => Ok(default),
    }
}

fn get_string(d: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    match d.get_item(key)? {
        Some(v) => v.extract::<String>(),
        None => Ok(default.to_string()),
    }
}

fn summaries_to_pydict<'py>(
    py: Python<'py>,
    items: &[StormSummaryScalar],
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("max_abs_y", items.iter().map(|s| s.max_abs_y).collect::<Vec<_>>())?;
    out.set_item("final_abs_y", items.iter().map(|s| s.final_abs_y).collect::<Vec<_>>())?;
    out.set_item("max_abs_yaw_rate", items.iter().map(|s| s.max_abs_yaw_rate).collect::<Vec<_>>())?;
    out.set_item("final_abs_yaw_rate", items.iter().map(|s| s.final_abs_yaw_rate).collect::<Vec<_>>())?;
    out.set_item("peak_energy", items.iter().map(|s| s.peak_energy).collect::<Vec<_>>())?;
    out.set_item("final_energy", items.iter().map(|s| s.final_energy).collect::<Vec<_>>())?;
    out.set_item("max_healthy_rho", items.iter().map(|s| s.max_healthy_rho).collect::<Vec<_>>())?;
    out.set_item("final_healthy_rho", items.iter().map(|s| s.final_healthy_rho).collect::<Vec<_>>())?;
    out.set_item("min_avg_margin", items.iter().map(|s| s.min_avg_margin).collect::<Vec<_>>())?;
    out.set_item(
        "max_friction_violation",
        items.iter().map(|s| s.max_friction_violation).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "peak_lateral_deficit",
        items.iter().map(|s| s.peak_lateral_deficit).collect::<Vec<_>>(),
    )?;
    out.set_item("lane_departed", items.iter().map(|s| s.lane_departed).collect::<Vec<_>>())?;
    out.set_item(
        "boundary_alarm_triggered",
        items.iter().map(|s| s.boundary_alarm_triggered).collect::<Vec<_>>(),
    )?;
    out.set_item("final_speed_kph", items.iter().map(|s| s.final_speed_kph).collect::<Vec<_>>())?;
    Ok(out)
}

#[pyfunction]
fn simulate_vehicle_rs<'py>(
    py: Python<'py>,
    cfg_dict: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let vp_def = VehicleParams::default();
    let vp = VehicleParams {
        mass: get_f64(cfg_dict, "mass", vp_def.mass)?,
        iz: get_f64(cfg_dict, "iz", vp_def.iz)?,
        lf: get_f64(cfg_dict, "lf", vp_def.lf)?,
        lr: get_f64(cfg_dict, "lr", vp_def.lr)?,
        tf: get_f64(cfg_dict, "tf", vp_def.tf)?,
        tr: get_f64(cfg_dict, "tr", vp_def.tr)?,
        h_cg: get_f64(cfg_dict, "h_cg", vp_def.h_cg)?,
        rw: get_f64(cfg_dict, "rw", vp_def.rw)?,
        jw: get_f64(cfg_dict, "jw", vp_def.jw)?,
        roll_stiff_front: get_f64(cfg_dict, "roll_stiff_front", vp_def.roll_stiff_front)?,
        cd_a: get_f64(cfg_dict, "cd_a", vp_def.cd_a)?,
        cl_a: get_f64(cfg_dict, "cl_a", vp_def.cl_a)?,
        downforce_front_frac: get_f64(
            cfg_dict,
            "downforce_front_frac",
            vp_def.downforce_front_frac,
        )?,
        af_side_ref: get_f64(cfg_dict, "af_side_ref", vp_def.af_side_ref)?,
        cy_max: get_f64(cfg_dict, "cy_max", vp_def.cy_max)?,
        x_cp: get_f64(cfg_dict, "x_cp", vp_def.x_cp)?,
        pacejka_b: get_f64(cfg_dict, "pacejka_b", vp_def.pacejka_b)?,
        pacejka_c: get_f64(cfg_dict, "pacejka_c", vp_def.pacejka_c)?,
        pacejka_e: get_f64(cfg_dict, "pacejka_e", vp_def.pacejka_e)?,
        kappa_peak: get_f64(cfg_dict, "kappa_peak", vp_def.kappa_peak)?,
        alpha_peak: get_f64(cfg_dict, "alpha_peak", vp_def.alpha_peak)?,
        c_roll: get_f64(cfg_dict, "c_roll", vp_def.c_roll)?,
        t_motor_max: get_f64(cfg_dict, "t_motor_max", vp_def.t_motor_max)?,
        tau_motor: get_f64(cfg_dict, "tau_motor", vp_def.tau_motor)?,
        tau_load_transfer: get_f64(cfg_dict, "tau_load_transfer", vp_def.tau_load_transfer)?,
    };
    let dp_def = DriverParams::default();
    let dp = DriverParams {
        reaction_delay: get_f64(cfg_dict, "reaction_delay", dp_def.reaction_delay)?,
        kp_y: get_f64(cfg_dict, "kp_y", dp_def.kp_y)?,
        kp_psi: get_f64(cfg_dict, "kp_psi", dp_def.kp_psi)?,
        kd_r: get_f64(cfg_dict, "kd_r", dp_def.kd_r)?,
        max_steer: get_f64(cfg_dict, "max_steer", dp_def.max_steer)?,
        max_steer_rate: get_f64(cfg_dict, "max_steer_rate", dp_def.max_steer_rate)?,
        tau_steer: get_f64(cfg_dict, "tau_steer", dp_def.tau_steer)?,
    };
    let cp_def = ZeroRingControllerParams::default();
    let cp = ZeroRingControllerParams {
        enabled: get_bool(cfg_dict, "enabled", cp_def.enabled)?,
        control_dt: get_f64(cfg_dict, "control_dt", cp_def.control_dt)?,
        fault_detect_delay: get_f64(cfg_dict, "fault_detect_delay", cp_def.fault_detect_delay)?,
        k_r: get_f64(cfg_dict, "k_r", cp_def.k_r)?,
        k_psi: get_f64(cfg_dict, "k_psi", cp_def.k_psi)?,
        k_beta: get_f64(cfg_dict, "k_beta", cp_def.k_beta)?,
        k_y: get_f64(cfg_dict, "k_y", cp_def.k_y)?,
        k_ydot: get_f64(cfg_dict, "k_ydot", cp_def.k_ydot)?,
        mz_cmd_max: get_f64(cfg_dict, "mz_cmd_max", cp_def.mz_cmd_max)?,
        tau_dob: get_f64(cfg_dict, "tau_dob", cp_def.tau_dob)?,
        alloc_margin: get_f64(cfg_dict, "alloc_margin", cp_def.alloc_margin)?,
        w_mz: get_f64(cfg_dict, "w_mz", cp_def.w_mz)?,
        w_fx: get_f64(cfg_dict, "w_fx", cp_def.w_fx)?,
        w_balance: get_f64(cfg_dict, "w_balance", cp_def.w_balance)?,
        slip_guard_start: get_f64(cfg_dict, "slip_guard_start", cp_def.slip_guard_start)?,
        slip_guard_gain: get_f64(cfg_dict, "slip_guard_gain", cp_def.slip_guard_gain)?,
        sat_rho_thresh: get_f64(cfg_dict, "sat_rho_thresh", cp_def.sat_rho_thresh)?,
        sat_margin_thresh: get_f64(cfg_dict, "sat_margin_thresh", cp_def.sat_margin_thresh)?,
        sat_deficit_thresh: get_f64(cfg_dict, "sat_deficit_thresh", cp_def.sat_deficit_thresh)?,
        sat_hold_time: get_f64(cfg_dict, "sat_hold_time", cp_def.sat_hold_time)?,
        early_decel_mu_frac: get_f64(
            cfg_dict,
            "early_decel_mu_frac",
            cp_def.early_decel_mu_frac,
        )?,
    };

    let cfg = ScenarioConfig {
        name: get_string(cfg_dict, "name", "Rust Vehicle Scenario")?,
        v0_kph: get_f64(cfg_dict, "v0_kph", 160.0)?,
        mu: get_f64(cfg_dict, "mu", 0.32)?,
        duration: get_f64(cfg_dict, "duration", 4.5)?,
        dt: get_f64(cfg_dict, "dt", 0.001)?,
        n_substeps: get_usize(cfg_dict, "n_substeps", 1)?,
        fault_time: get_f64(cfg_dict, "fault_time", 0.5)?,
        fault_wheel: get_usize(cfg_dict, "fault_wheel", 1)?,
        fault_burst_tau: get_f64(cfg_dict, "fault_burst_tau", 0.015)?,
        fault_drag_mu_ratio: get_f64(cfg_dict, "fault_drag_mu_ratio", 0.92)?,
        fault_lat_mu_ratio: get_f64(cfg_dict, "fault_lat_mu_ratio", 0.08)?,
        fault_steer_kick_rad: get_f64(cfg_dict, "fault_steer_kick_rad", -0.016)?,
        fault_steer_kick_decay: get_f64(cfg_dict, "fault_steer_kick_decay", 0.35)?,
        lane_half_width: get_f64(cfg_dict, "lane_half_width", 1.75)?,
        crosswind_base_mps: get_f64(cfg_dict, "crosswind_base_mps", -3.5)?,
        crosswind_gust_mps: get_f64(cfg_dict, "crosswind_gust_mps", 0.0)?,
        crosswind_gust_start: get_f64(cfg_dict, "crosswind_gust_start", 0.35)?,
        crosswind_gust_ramp: get_f64(cfg_dict, "crosswind_gust_ramp", 0.40)?,
        vehicle: vp,
        driver: dp,
        controller: cp,
    };

    cfg.validate().map_err(PyValueError::new_err)?;
    let res = py.allow_threads(|| simulate_vehicle(&cfg));
    let out = PyDict::new(py);
    out.set_item("scenario_name", res.scenario_name)?;
    out.set_item("t", res.t)?;
    out.set_item("vx", res.vx)?;
    out.set_item("vy", res.vy)?;
    out.set_item("r", res.r)?;
    out.set_item("x_pos", res.x_pos)?;
    out.set_item("y_pos", res.y_pos)?;
    out.set_item("psi", res.psi)?;
    out.set_item("beta", res.beta)?;
    out.set_item("delta", res.delta)?;
    out.set_item("omega", res.omega)?;
    out.set_item("fz", res.fz)?;
    out.set_item("fx_tire", res.fx_tire)?;
    out.set_item("fy_tire", res.fy_tire)?;
    out.set_item("t_motor", res.t_motor)?;
    out.set_item("kappa", res.kappa)?;
    out.set_item("alpha", res.alpha)?;
    out.set_item("rho", res.rho)?;
    out.set_item("residual_margin", res.residual_margin)?;
    out.set_item("mz_cmd", res.mz_cmd)?;
    out.set_item("mz_avail", res.mz_avail)?;
    out.set_item("mz_deficit", res.mz_deficit)?;
    out.set_item("wind_y", res.wind_y)?;
    out.set_item("v_lyap", res.v_lyap)?;
    out.set_item("boundary_state", res.boundary_state)?;
    out.set_item("early_decel_active", res.early_decel_active)?;
    out.set_item("max_abs_y", res.max_abs_y)?;
    out.set_item("final_abs_y", res.final_abs_y)?;
    out.set_item("max_abs_yaw_rate", res.max_abs_yaw_rate)?;
    out.set_item("max_abs_beta_deg", res.max_abs_beta_deg)?;
    out.set_item("lane_departed", res.lane_departed)?;
    out.set_item("max_healthy_rho", res.max_healthy_rho)?;
    out.set_item("min_residual_margin", res.min_residual_margin)?;
    out.set_item("max_friction_violation", res.max_friction_violation)?;
    out.set_item("boundary_alarm_triggered", res.boundary_alarm_triggered)?;
    out.set_item("boundary_alarm_time", res.boundary_alarm_time)?;
    out.set_item("boundary_alarm_label", res.boundary_alarm_label)?;
    out.set_item("final_speed_kph", res.final_speed_kph)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (v0_kph, mu, wind_ms, seed=77, zero_ring_enabled=true, enable_decel=true))]
fn simulate_jeddah_rs<'py>(
    py: Python<'py>,
    v0_kph: f64,
    mu: f64,
    wind_ms: f64,
    seed: i128,
    zero_ring_enabled: bool,
    enable_decel: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let seed_u64 = validate_seed_i128(seed)?;
    validate_storm_inputs(v0_kph, mu, wind_ms).map_err(PyValueError::new_err)?;
    let res = py.allow_threads(|| {
        simulate_jeddah(
            v0_kph,
            mu,
            wind_ms,
            seed_u64,
            zero_ring_enabled,
            enable_decel,
            None,
        )
    });
    let s = &res.summary;
    let out = PyDict::new(py);
    out.set_item("max_abs_y", s.max_abs_y)?;
    out.set_item("final_abs_y", s.final_abs_y)?;
    out.set_item("max_abs_yaw_rate", s.max_abs_yaw_rate)?;
    out.set_item("final_abs_yaw_rate", s.final_abs_yaw_rate)?;
    out.set_item("peak_energy", s.peak_energy)?;
    out.set_item("final_energy", s.final_energy)?;
    out.set_item("max_healthy_rho", s.max_healthy_rho)?;
    out.set_item("final_healthy_rho", s.final_healthy_rho)?;
    out.set_item("min_avg_margin", s.min_avg_margin)?;
    out.set_item("max_friction_violation", s.max_friction_violation)?;
    out.set_item("peak_lateral_deficit", s.peak_lateral_deficit)?;
    out.set_item("lane_departed", s.lane_departed)?;
    out.set_item("boundary_alarm_triggered", s.boundary_alarm_triggered)?;
    out.set_item("final_speed_kph", s.final_speed_kph)?;
    out.set_item("t", res.t)?;
    out.set_item("vx", res.vx)?;
    out.set_item("vy", res.vy)?;
    out.set_item("psi", res.psi)?;
    out.set_item("r", res.r)?;
    out.set_item("y_pos", res.y_pos)?;
    out.set_item("delta", res.delta)?;
    out.set_item("wind_y", res.wind_y)?;
    out.set_item("aero_force", res.aero_force)?;
    out.set_item("aero_moment", res.aero_moment)?;
    out.set_item("impact_moment", res.impact_moment)?;
    out.set_item("energy", res.energy)?;
    out.set_item("fz", res.fz)?;
    out.set_item("fx_tire", res.fx_tire)?;
    out.set_item("fy_tire", res.fy_tire)?;
    out.set_item("rho", res.rho)?;
    out.set_item("t_motor", res.t_motor)?;
    out.set_item("boundary_alarm_time", s.boundary_alarm_time)?;
    out.set_item("boundary_alarm_label", res.boundary_alarm_label)?;
    out.set_item("v0_kph", res.v0_kph)?;
    out.set_item("mu", res.mu)?;
    out.set_item("wind_ms", res.wind_ms)?;
    out.set_item("seed", res.seed)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (speeds, mus, winds, decels, seed=77, zero_ring_enabled=true))]
fn simulate_storm_batch_rs<'py>(
    py: Python<'py>,
    speeds: Vec<f64>,
    mus: Vec<f64>,
    winds: Vec<f64>,
    decels: Vec<bool>,
    seed: i128,
    zero_ring_enabled: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let seed_u64 = validate_seed_i128(seed)?;
    validate_storm_batch_inputs(&speeds, &mus, &winds, &decels).map_err(PyValueError::new_err)?;
    let items = py.allow_threads(|| {
        simulate_storm_batch(
            &speeds,
            &mus,
            &winds,
            &decels,
            seed_u64,
            zero_ring_enabled,
            None,
        )
    });
    summaries_to_pydict(py, &items)
}

#[pyfunction]
#[pyo3(signature = (speeds, mus, winds, seed=77))]
fn scan_operating_envelope_rs<'py>(
    py: Python<'py>,
    speeds: Vec<f64>,
    mus: Vec<f64>,
    winds: Vec<f64>,
    seed: i128,
) -> PyResult<Bound<'py, PyDict>> {
    let seed_u64 = validate_seed_i128(seed)?;
    validate_envelope_axes(&speeds, &mus, &winds).map_err(PyValueError::new_err)?;
    let grid = py.allow_threads(|| scan_operating_envelope(&speeds, &mus, &winds, seed_u64, None));
    let out = PyDict::new(py);
    out.set_item("regions", grid.regions)?;
    out.set_item("raw", summaries_to_pydict(py, &grid.raw)?)?;
    out.set_item("controlled", summaries_to_pydict(py, &grid.controlled)?)?;
    Ok(out)
}

fn extract_cup37_params(
    params_dict: Option<&Bound<'_, PyDict>>,
    seed_arg: i128,
) -> PyResult<Cup37Parameters> {
    let def = Cup37Parameters::default();
    let Some(d) = params_dict else {
        let mut p = def;
        p.seed = validate_seed_i128(seed_arg)?;
        return Ok(p);
    };
    let seed_u64 = match d.get_item("seed")? {
        Some(v) => {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err("seed must be an integer, not bool"));
            }
            validate_seed_i128(v.extract::<i128>()?)?
        }
        None => validate_seed_i128(seed_arg)?,
    };
    Ok(Cup37Parameters {
        duration: get_f64(d, "duration", def.duration)?,
        fs: get_f64(d, "fs", def.fs)?,
        seed: seed_u64,
        cup_mass: get_f64(d, "cup_mass", def.cup_mass)?,
        water_mass: get_f64(d, "water_mass", def.water_mass)?,
        cup_height: get_f64(d, "cup_height", def.cup_height)?,
        fill_ratio: get_f64(d, "fill_ratio", def.fill_ratio)?,
        cup_radius: get_f64(d, "cup_radius", def.cup_radius)?,
        mu_finger: get_f64(d, "mu_finger", def.mu_finger)?,
        f_buckle: get_f64(d, "f_buckle", def.f_buckle)?,
        delta_crit: get_f64(d, "delta_crit", def.delta_crit)?,
        c_cup: get_f64(d, "c_cup", def.c_cup)?,
        post_buckle_stiff_ratio: get_f64(
            d,
            "post_buckle_stiff_ratio",
            def.post_buckle_stiff_ratio,
        )?,
        t_contact_start: get_f64(d, "t_contact_start", def.t_contact_start)?,
        t_ramp_end: get_f64(d, "t_ramp_end", def.t_ramp_end)?,
        t_lift_start: get_f64(d, "t_lift_start", def.t_lift_start)?,
        t_lift_end: get_f64(d, "t_lift_end", def.t_lift_end)?,
        lift_height: get_f64(d, "lift_height", def.lift_height)?,
        f_target: get_f64(d, "f_target", def.f_target)?,
        tremor_amp_m: get_f64(d, "tremor_amp_m", def.tremor_amp_m)?,
        tremor_f1_hz: get_f64(d, "tremor_f1_hz", def.tremor_f1_hz)?,
        tremor_f2_hz: get_f64(d, "tremor_f2_hz", def.tremor_f2_hz)?,
        jolt1_time: get_f64(d, "jolt1_time", def.jolt1_time)?,
        jolt1_amp_m: get_f64(d, "jolt1_amp_m", def.jolt1_amp_m)?,
        jolt2_time: get_f64(d, "jolt2_time", def.jolt2_time)?,
        jolt2_amp_m: get_f64(d, "jolt2_amp_m", def.jolt2_amp_m)?,
        wrist_sway_acc_amp: get_f64(d, "wrist_sway_acc_amp", def.wrist_sway_acc_amp)?,
        sensor_noise_std: get_f64(d, "sensor_noise_std", def.sensor_noise_std)?,
        tau_sensor: get_f64(d, "tau_sensor", def.tau_sensor)?,
        tau_actuator: get_f64(d, "tau_actuator", def.tau_actuator)?,
        max_finger_vel: get_f64(d, "max_finger_vel", def.max_finger_vel)?,
        m_d: get_f64(d, "m_d", def.m_d)?,
        b_d: get_f64(d, "b_d", def.b_d)?,
        k_d: get_f64(d, "k_d", def.k_d)?,
        kp_force: get_f64(d, "kp_force", def.kp_force)?,
        ki_force: get_f64(d, "ki_force", def.ki_force)?,
        kd_force: get_f64(d, "kd_force", def.kd_force)?,
        slosh_zeta: get_f64(d, "slosh_zeta", def.slosh_zeta)?,
        squeeze_level_gain: get_f64(d, "squeeze_level_gain", def.squeeze_level_gain)?,
        wall_slosh_coupling: get_f64(d, "wall_slosh_coupling", def.wall_slosh_coupling)?,
    })
}

#[pyfunction]
#[pyo3(signature = (closed_loop=true, seed=77, semg_uv=None, params=None))]
fn simulate_cup37_rs<'py>(
    py: Python<'py>,
    closed_loop: bool,
    seed: i128,
    semg_uv: Option<Vec<f64>>,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = extract_cup37_params(params, seed)?;
    validate_cup37_override(&p, semg_uv.as_deref()).map_err(PyValueError::new_err)?;
    let res = py.allow_threads(|| simulate_cup37(closed_loop, &p, semg_uv.as_deref()));
    let out = PyDict::new(py);
    out.set_item("mode_name", res.mode_name)?;
    out.set_item("closed_loop", res.closed_loop)?;
    out.set_item("t", res.t)?;
    out.set_item("semg_raw", res.semg_raw)?;
    out.set_item("semg_env", res.semg_env)?;
    out.set_item("f_ref", res.f_ref)?;
    out.set_item("f_contact", res.f_contact)?;
    out.set_item("f_meas", res.f_meas)?;
    out.set_item("f_fingers", res.f_fingers)?;
    out.set_item("f_slip_min", res.f_slip_min)?;
    out.set_item("f_buckle_limit", res.f_buckle_limit)?;
    out.set_item("delta_wall_mm", res.delta_wall_mm)?;
    out.set_item("arm_disturbance_mm", res.arm_disturbance_mm)?;
    out.set_item("lift_z_m", res.lift_z_m)?;
    out.set_item("lift_az_mps2", res.lift_az_mps2)?;
    out.set_item("water_rise_mm", res.water_rise_mm)?;
    out.set_item("slosh_mm", res.slosh_mm)?;
    out.set_item("freeboard_mm", res.freeboard_mm)?;
    out.set_item("steady_force_mean", res.steady_force_mean)?;
    out.set_item("steady_force_p2p", res.steady_force_p2p)?;
    out.set_item("steady_force_max_err", res.steady_force_max_err)?;
    out.set_item("steady_force_rms_err", res.steady_force_rms_err)?;
    out.set_item("max_contact_force", res.max_contact_force)?;
    out.set_item("min_hold_force", res.min_hold_force)?;
    out.set_item("min_margin_to_buckle", res.min_margin_to_buckle)?;
    out.set_item("min_margin_to_slip", res.min_margin_to_slip)?;
    out.set_item("steady_indentation_mm", res.steady_indentation_mm)?;
    out.set_item("max_indentation_mm", res.max_indentation_mm)?;
    out.set_item("max_water_rise_mm", res.max_water_rise_mm)?;
    out.set_item("buckled", res.buckled)?;
    out.set_item("slipped", res.slipped)?;
    out.set_item("spilled", res.spilled)?;
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (seed=77, pulse_uv=180.0, params=None))]
fn run_cup37_signal_probe_rs<'py>(
    py: Python<'py>,
    seed: i128,
    pulse_uv: f64,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = extract_cup37_params(params, seed)?;
    validate_cup37_probe(&p, pulse_uv).map_err(PyValueError::new_err)?;
    let probe = py.allow_threads(|| run_cup37_signal_probe(&p, pulse_uv));
    let out = PyDict::new(py);
    out.set_item("t", probe.t)?;
    out.set_item("baseline_uv", probe.baseline_uv)?;
    out.set_item("injected_uv", probe.injected_uv)?;
    out.set_item("corrected_uv", probe.corrected_uv)?;
    out.set_item("fast_filter_delay_ms", probe.fast_filter_delay_ms)?;
    out.set_item("envelope_delay_ms", probe.envelope_delay_ms)?;
    out.set_item("injected_peak_uv", probe.injected_peak_uv)?;
    out.set_item("residual_peak_uv", probe.residual_peak_uv)?;
    out.set_item("attenuation_db", probe.attenuation_db)?;
    Ok(out)
}

#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(simulate_vehicle_rs, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_jeddah_rs, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_storm_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(scan_operating_envelope_rs, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_cup37_rs, m)?)?;
    m.add_function(wrap_pyfunction!(run_cup37_signal_probe_rs, m)?)?;
    Ok(())
}
