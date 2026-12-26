//! WebAssembly bindings (`feature = "wasm"`) for `#lab` and `#cup`.
//!
//! Zero-serde ultra-compact JSON serializer keeps the compiled `.wasm` well under 100 KB
//! while executing full 1000 Hz RK4 / storm / Cup #37 integration in real time.

use core::fmt::Write;
use wasm_bindgen::prelude::*;

use crate::cup37::{run_cup37_signal_probe, simulate_cup37, Cup37Parameters};
use crate::storm::{
    scan_operating_envelope, simulate_jeddah, StormTrace, DEFAULT_MU, DEFAULT_SPEED_KPH,
    DEFAULT_WIND_MS, DURATION, FAULT_TIME,
};
use crate::vehicle::{
    make_finland_140kph_scenario, make_jiading_160kph_scenario, simulate_vehicle,
    ScenarioConfig, SimulationResult,
};

#[inline]
fn round4(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let r = (v * 10_000.0).round() / 10_000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn push_f64_clean(s: &mut String, v: f64) {
    if !v.is_finite() {
        s.push('0');
        return;
    }
    let _ = write!(s, "{v}");
}

fn push_r4(s: &mut String, v: f64) {
    push_f64_clean(s, round4(v));
}

fn push_str_json(s: &mut String, text: &str) {
    s.push('"');
    for ch in text.chars() {
        match ch {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            _ => s.push(ch),
        }
    }
    s.push('"');
}

fn push_vec_r4(s: &mut String, data: &[f64], idxs: &[usize]) {
    s.push('[');
    for (k, &i) in idxs.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        push_r4(s, data[i]);
    }
    s.push(']');
}

fn push_slice_r4(s: &mut String, data: &[f64]) {
    s.push('[');
    for (k, &v) in data.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        push_r4(s, v);
    }
    s.push(']');
}

fn push_wheels_r4(s: &mut String, data: &[[f64; 4]], idxs: &[usize]) {
    s.push('[');
    for (k, &i) in idxs.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        let w = data[i];
        s.push('[');
        push_r4(s, w[0]);
        s.push(',');
        push_r4(s, w[1]);
        s.push(',');
        push_r4(s, w[2]);
        s.push(',');
        push_r4(s, w[3]);
        s.push(']');
    }
    s.push(']');
}

fn sample_indices(n: usize, duration: f64, sample_hz: u32) -> Vec<usize> {
    if n <= 1 {
        return vec![0];
    }
    let hz = sample_hz.clamp(10, 250) as f64;
    let total = (duration * hz).round() as usize;
    let mut idxs = Vec::with_capacity(total + 2);
    for k in 0..=total {
        let idx = ((k as f64) * ((n - 1) as f64) / (total.max(1) as f64)).round() as usize;
        let idx = idx.min(n - 1);
        if idxs.last().copied() != Some(idx) {
            idxs.push(idx);
        }
    }
    if idxs.last().copied() != Some(n - 1) {
        idxs.push(n - 1);
    }
    idxs
}

#[allow(clippy::too_many_arguments)]
fn write_zptel_json(
    model: &str,
    scenario: &str,
    label: &str,
    v0_kph: f64,
    mu: f64,
    wind_ms: f64,
    seed: u64,
    fault_time_s: f64,
    duration_s: f64,
    sample_hz: u32,
    zero_ring_enabled: bool,
    max_abs_y: f64,
    final_abs_y: f64,
    max_abs_yaw_rate: f64,
    final_abs_yaw_rate: f64,
    max_healthy_rho: f64,
    min_avg_margin: f64,
    max_friction_violation: f64,
    peak_energy: f64,
    final_energy: f64,
    final_speed_kph: f64,
    lane_departed: bool,
    alarm_triggered: bool,
    alarm_time: Option<f64>,
    alarm_label: &str,
    t: &[f64],
    vx: &[f64],
    vy: &[f64],
    y: &[f64],
    psi: &[f64],
    r: &[f64],
    delta: &[f64],
    wind_y: &[f64],
    v_lyap: &[f64],
    fx: &[[f64; 4]],
    fy: &[[f64; 4]],
    fz: &[[f64; 4]],
    rho: &[[f64; 4]],
    torque: &[[f64; 4]],
) -> String {
    let idxs = sample_indices(t.len(), duration_s, sample_hz);
    let mut s = String::with_capacity(40_000);
    s.push_str("{\"schema\":\"zptel/v1.0\",\"engine\":\"zero-ring-core/wasm\",\"model\":");
    push_str_json(&mut s, model);
    s.push_str(",\"scenario\":");
    push_str_json(&mut s, scenario);
    s.push_str(",\"label\":");
    push_str_json(&mut s, label);
    let _ = write!(
        s,
        ",\"v0_kph\":{v0_kph},\"mu\":{mu},\"wind_ms\":{wind_ms},\"seed\":{seed},\"fault_time_s\":{fault_time_s},\"duration_s\":{duration_s},\"sample_hz\":{sample_hz},\"zero_ring_enabled\":{zero_ring_enabled},\"controller\":{},\"metrics\":{{\"max_abs_y_m\":{max_abs_y},\"final_abs_y_m\":{final_abs_y},\"max_abs_yaw_rate_rad_s\":{max_abs_yaw_rate},\"final_abs_yaw_rate_rad_s\":{final_abs_yaw_rate},\"max_healthy_rho\":{max_healthy_rho},\"min_single_wheel_margin\":{},\"min_avg_margin\":{min_avg_margin},\"max_friction_violation_n\":{},\"peak_energy_j\":{peak_energy},\"final_energy_j\":{final_energy},\"final_speed_kph\":{final_speed_kph},\"lane_departed\":{lane_departed},\"boundary_alarm_triggered\":{alarm_triggered},\"boundary_alarm_time_s\":",
        if zero_ring_enabled {
            "\"zero-ring-1.0\""
        } else {
            "\"human-baseline\""
        },
        1.0 - max_healthy_rho,
        max_friction_violation.max(0.0)
    );
    match alarm_time {
        Some(at) => push_f64_clean(&mut s, at),
        None => s.push_str("null"),
    }
    s.push_str(",\"boundary_alarm_label\":");
    push_str_json(&mut s, alarm_label);
    s.push_str("},\"t\":");
    push_vec_r4(&mut s, t, &idxs);
    s.push_str(",\"vx\":");
    push_vec_r4(&mut s, vx, &idxs);
    s.push_str(",\"vy\":");
    push_vec_r4(&mut s, vy, &idxs);
    s.push_str(",\"y\":");
    push_vec_r4(&mut s, y, &idxs);
    s.push_str(",\"psi\":");
    push_vec_r4(&mut s, psi, &idxs);
    s.push_str(",\"r\":");
    push_vec_r4(&mut s, r, &idxs);
    s.push_str(",\"delta\":");
    push_vec_r4(&mut s, delta, &idxs);
    s.push_str(",\"wind_y\":");
    push_vec_r4(&mut s, wind_y, &idxs);
    s.push_str(",\"v_lyap\":");
    push_vec_r4(&mut s, v_lyap, &idxs);
    s.push_str(",\"wheels\":{\"fx\":");
    push_wheels_r4(&mut s, fx, &idxs);
    s.push_str(",\"fy\":");
    push_wheels_r4(&mut s, fy, &idxs);
    s.push_str(",\"fz\":");
    push_wheels_r4(&mut s, fz, &idxs);
    s.push_str(",\"rho\":");
    push_wheels_r4(&mut s, rho, &idxs);
    s.push_str(",\"torque\":");
    push_wheels_r4(&mut s, torque, &idxs);
    s.push_str("}}");
    s
}

fn vehicle_to_json(scenario: &str, cfg: &ScenarioConfig, res: &SimulationResult, hz: u32) -> String {
    let peak_e = res.v_lyap.iter().copied().fold(0.0f64, f64::max);
    let final_e = res.v_lyap.last().copied().unwrap_or(0.0);
    let final_r = res.r.last().copied().unwrap_or(0.0).abs();
    write_zptel_json(
        "vehicle",
        scenario,
        &res.scenario_name,
        cfg.v0_kph,
        cfg.mu,
        (cfg.crosswind_base_mps + cfg.crosswind_gust_mps).abs(),
        77,
        cfg.fault_time,
        cfg.duration,
        hz,
        cfg.controller.enabled,
        res.max_abs_y,
        res.final_abs_y,
        res.max_abs_yaw_rate,
        final_r,
        res.max_healthy_rho,
        res.min_residual_margin,
        res.max_friction_violation,
        peak_e,
        final_e,
        res.final_speed_kph,
        res.lane_departed,
        res.boundary_alarm_triggered,
        res.boundary_alarm_time,
        &res.boundary_alarm_label,
        &res.t,
        &res.vx,
        &res.vy,
        &res.y_pos,
        &res.psi,
        &res.r,
        &res.delta,
        &res.wind_y,
        &res.v_lyap,
        &res.fx_tire,
        &res.fy_tire,
        &res.fz,
        &res.rho,
        &res.t_motor,
    )
}

fn storm_to_json(
    scenario: &str,
    label: &str,
    zero_ring_enabled: bool,
    res: &StormTrace,
    hz: u32,
) -> String {
    let st = &res.summary;
    write_zptel_json(
        "storm",
        scenario,
        label,
        res.v0_kph,
        res.mu,
        res.wind_ms,
        res.seed,
        FAULT_TIME,
        DURATION,
        hz,
        zero_ring_enabled,
        st.max_abs_y,
        st.final_abs_y,
        st.max_abs_yaw_rate,
        st.final_abs_yaw_rate,
        st.max_healthy_rho,
        st.min_avg_margin,
        st.max_friction_violation,
        st.peak_energy,
        st.final_energy,
        st.final_speed_kph,
        st.lane_departed,
        st.boundary_alarm_triggered,
        st.boundary_alarm_time,
        &res.boundary_alarm_label,
        &res.t,
        &res.vx,
        &res.vy,
        &res.y_pos,
        &res.psi,
        &res.r,
        &res.delta,
        &res.wind_y,
        &res.energy,
        &res.fx_tire,
        &res.fy_tire,
        &res.fz,
        &res.rho,
        &res.t_motor,
    )
}

#[wasm_bindgen]
pub fn simulate_scenario(scenario_id: &str, zero_ring_enabled: bool) -> Result<String, JsValue> {
    match scenario_id {
        "jiading" => {
            let cfg = make_jiading_160kph_scenario(zero_ring_enabled);
            let res = simulate_vehicle(&cfg);
            Ok(vehicle_to_json("jiading", &cfg, &res, 60))
        }
        "finland" => {
            let mut cfg = make_finland_140kph_scenario();
            cfg.controller.enabled = zero_ring_enabled;
            let res = simulate_vehicle(&cfg);
            Ok(vehicle_to_json("finland", &cfg, &res, 60))
        }
        "jeddah" => {
            let res = simulate_jeddah(
                DEFAULT_SPEED_KPH,
                DEFAULT_MU,
                DEFAULT_WIND_MS,
                77,
                zero_ring_enabled,
                true,
                None,
            );
            let label = if zero_ring_enabled {
                "Jeddah 34 m/s Black Storm (Zero-Ring 1.0)"
            } else {
                "Jeddah 34 m/s Black Storm (No Zero-Ring Baseline)"
            };
            Ok(storm_to_json("jeddah", label, zero_ring_enabled, &res, 60))
        }
        "jeddah_over_limit" => {
            let res = simulate_jeddah(
                DEFAULT_SPEED_KPH,
                DEFAULT_MU,
                60.0,
                77,
                zero_ring_enabled,
                true,
                None,
            );
            Ok(storm_to_json(
                "jeddah_over_limit",
                "Jeddah 60 m/s Over-Limit Stress Test",
                zero_ring_enabled,
                &res,
                60,
            ))
        }
        other => Err(JsValue::from_str(&format!("Unknown scenario_id: {other}"))),
    }
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn simulate_custom(
    model: &str,
    v0_kph: f64,
    mu: f64,
    wind_ms: f64,
    seed: u64,
    zero_ring_enabled: bool,
    enable_decel: bool,
    sample_hz: u32,
) -> Result<String, JsValue> {
    if !v0_kph.is_finite()
        || v0_kph <= 5.0
        || !mu.is_finite()
        || mu <= 0.02
        || !wind_ms.is_finite()
        || wind_ms < 0.0
    {
        return Err(JsValue::from_str("Invalid custom simulation parameters"));
    }
    let hz = if sample_hz == 0 { 60 } else { sample_hz };
    let label = format!("Custom {v0_kph:.0} km/h · mu={mu:.2} · wind={wind_ms:.0} m/s");
    if model == "vehicle" {
        let mut cfg = make_jiading_160kph_scenario(zero_ring_enabled);
        cfg.name = label;
        cfg.v0_kph = v0_kph;
        cfg.mu = mu;
        cfg.crosswind_base_mps = -wind_ms;
        let res = simulate_vehicle(&cfg);
        Ok(vehicle_to_json("custom", &cfg, &res, hz))
    } else {
        let res = simulate_jeddah(v0_kph, mu, wind_ms, seed, zero_ring_enabled, enable_decel, None);
        Ok(storm_to_json("custom", &label, zero_ring_enabled, &res, hz))
    }
}

#[wasm_bindgen]
pub fn scan_operating_envelope_wasm(
    wind_ms: f64,
    speeds: &[f64],
    mus: &[f64],
    seed: u64,
) -> Result<String, JsValue> {
    let default_speeds: Vec<f64> = if speeds.is_empty() {
        (0..21).map(|i| 80.0 + 5.0 * (i as f64)).collect()
    } else {
        speeds.to_vec()
    };
    let default_mus: Vec<f64> = if mus.is_empty() {
        (10..=65).map(|i| (i as f64) / 100.0).collect()
    } else {
        mus.to_vec()
    };
    if !wind_ms.is_finite() || wind_ms < 0.0 {
        return Err(JsValue::from_str("Invalid wind_ms"));
    }
    crate::storm::validate_envelope_axes(
        &default_speeds,
        &default_mus,
        core::slice::from_ref(&wind_ms),
    )
    .map_err(JsValue::from_str)?;

    let grid = scan_operating_envelope(&default_speeds, &default_mus, &[wind_ms], seed, None);
    let ns = default_speeds.len();
    let nm = default_mus.len();
    let mut counts = [0usize; 3];
    let mut s = String::with_capacity(nm * (ns + 4) + 512);
    let _ = write!(s, "{{\"wind_ms\":{wind_ms},\"seed\":{seed},\"speeds_kph\":");
    push_slice_r4(&mut s, &default_speeds);
    s.push_str(",\"mus\":");
    push_slice_r4(&mut s, &default_mus);
    s.push_str(",\"rows\":[");
    for m_i in 0..nm {
        if m_i > 0 {
            s.push(',');
        }
        s.push('"');
        for s_i in 0..ns {
            let code = grid.regions[m_i * ns + s_i];
            if (code as usize) < 3 {
                counts[code as usize] += 1;
            }
            s.push((b'0' + code) as char);
        }
        s.push('"');
    }
    let _ = write!(
        s,
        "],\"counts\":[{},{},{}]}}",
        counts[0], counts[1], counts[2]
    );
    Ok(s)
}

#[wasm_bindgen]
pub fn simulate_cup37_wasm(
    closed_loop: bool,
    with_crosstalk: bool,
    pulse_uv: f64,
    seed: u64,
) -> Result<String, JsValue> {
    let mut p = Cup37Parameters::default();
    p.seed = seed;
    let pulse = if pulse_uv.is_finite() && pulse_uv > 0.0 {
        pulse_uv
    } else {
        180.0
    };
    let probe = run_cup37_signal_probe(&p, pulse);
    let override_uv = if with_crosstalk {
        Some(probe.corrected_uv.as_slice())
    } else {
        None
    };
    let res = simulate_cup37(closed_loop, &p, override_uv);

    let idxs = sample_indices(res.t.len(), p.duration, 60);
    let z_start = ((p.jolt1_time - 0.04) * p.fs).round() as usize;
    let z_end = (((p.jolt1_time + 0.06) * p.fs).round() as usize).min(res.t.len() - 1);

    let semg_uv_all: Vec<f64> = idxs.iter().map(|&i| res.semg_raw[i] * 1000.0).collect();
    let z_t_ms: Vec<f64> = (z_start..=z_end)
        .map(|i| (res.t[i] - p.jolt1_time) * 1000.0)
        .collect();
    let z_base: Vec<f64> = (z_start..=z_end).map(|i| probe.baseline_uv[i]).collect();
    let z_inj: Vec<f64> = (z_start..=z_end)
        .map(|i| probe.baseline_uv[i] + probe.injected_uv[i])
        .collect();
    let z_corr: Vec<f64> = (z_start..=z_end).map(|i| probe.corrected_uv[i]).collect();
    let z_fc: Vec<f64> = (z_start..=z_end).map(|i| res.f_contact[i]).collect();

    let mut s = String::with_capacity(32_000);
    let _ = write!(
        s,
        "{{\"schema\":\"cup37/v1.0\",\"engine\":\"zero-ring-core/wasm\",\"closed_loop\":{closed_loop},\"with_crosstalk\":{with_crosstalk},\"seed\":{seed},\"freeboard_mm\":{},\"f_buckle_n\":{},\"f_target_n\":{},\"steady_force_mean_n\":{},\"steady_force_p2p_n\":{},\"steady_force_max_err_n\":{},\"steady_force_rms_err_n\":{},\"max_contact_force_n\":{},\"max_indentation_mm\":{},\"max_water_rise_mm\":{},\"buckled\":{},\"slipped\":{},\"spilled\":{},\"injected_peak_uv\":{},\"residual_peak_uv\":{},\"attenuation_db\":{},\"fast_filter_delay_ms\":{},\"envelope_delay_ms\":{},\"t\":",
        res.freeboard_mm,
        p.f_buckle,
        p.f_target,
        res.steady_force_mean,
        res.steady_force_p2p,
        res.steady_force_max_err,
        res.steady_force_rms_err,
        res.max_contact_force,
        res.max_indentation_mm,
        res.max_water_rise_mm,
        res.buckled,
        res.slipped,
        res.spilled,
        probe.injected_peak_uv,
        probe.residual_peak_uv,
        probe.attenuation_db,
        probe.fast_filter_delay_ms,
        probe.envelope_delay_ms
    );
    push_vec_r4(&mut s, &res.t, &idxs);
    s.push_str(",\"semg_uv\":");
    push_slice_r4(&mut s, &semg_uv_all);
    s.push_str(",\"f_ref\":");
    push_vec_r4(&mut s, &res.f_ref, &idxs);
    s.push_str(",\"f_contact\":");
    push_vec_r4(&mut s, &res.f_contact, &idxs);
    s.push_str(",\"f_slip_min\":");
    push_vec_r4(&mut s, &res.f_slip_min, &idxs);
    s.push_str(",\"delta_mm\":");
    push_vec_r4(&mut s, &res.delta_wall_mm, &idxs);
    s.push_str(",\"water_rise_mm\":");
    push_vec_r4(&mut s, &res.water_rise_mm, &idxs);
    s.push_str(",\"jolt_zoom\":{\"t_ms\":");
    push_slice_r4(&mut s, &z_t_ms);
    s.push_str(",\"baseline_uv\":");
    push_slice_r4(&mut s, &z_base);
    s.push_str(",\"injected_uv\":");
    push_slice_r4(&mut s, &z_inj);
    s.push_str(",\"corrected_uv\":");
    push_slice_r4(&mut s, &z_corr);
    s.push_str(",\"f_contact_n\":");
    push_slice_r4(&mut s, &z_fc);
    s.push_str("}}");
    Ok(s)
}
