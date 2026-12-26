//! Chapters 80 & 93–98: 1000 Hz Jeddah Black Storm recovery & 2D Operating Envelope scanner.
//!
//! Bit-exact port of `zero_ring_sim.jeddah_storm` and `zero_ring_sim.operating_envelope`.

use crate::rng::NumpyPcg64;
use crate::vehicle::{
    DriverParams, VehicleParams, AIR_DENSITY, GRAVITY, STATE_FAULT_ISOLATED_3WD,
    STATE_FRICTION_CIRCLE_SATURATED, STATE_NO_ZERO_RING_BASELINE,
};

pub const DEFAULT_SPEED_KPH: f64 = 120.0;
pub const DEFAULT_MU: f64 = 0.48;
pub const DEFAULT_WIND_MS: f64 = 34.0;
pub const DT: f64 = 0.001;
pub const FAULT_TIME: f64 = 0.5;
pub const DURATION: f64 = 4.5;
pub const LANE_HALF_WIDTH: f64 = 1.75;
pub const CURRENT_TAU: f64 = 0.00045;
pub const CORNERING_GAIN: f64 = 25.0;
pub const IMPACT_MASS: f64 = 10.0;
pub const IMPACT_TAU: f64 = 0.045;

// Operating Envelope recovery criteria (Chapter 80 | Professor Lin '*')
pub const END_Y_TOL_M: f64 = 0.25;
pub const END_R_TOL_RAD_S: f64 = 0.025;
pub const MAX_ENERGY_RATIO: f64 = 0.10;
pub const RHO_EPS: f64 = 1e-8;
pub const SPEED_EPS_KPH: f64 = 1e-6;

pub const REGION_STABLE: u8 = 0;
pub const REGION_EARLY_DECEL_REQUEST: u8 = 1;
pub const REGION_OUTSIDE: u8 = 2;
pub const MAX_BATCH_CASES: usize = 2_000_000;

pub fn validate_storm_inputs(v0_kph: f64, mu: f64, wind_ms: f64) -> Result<(), &'static str> {
    if !v0_kph.is_finite() || !mu.is_finite() || !wind_ms.is_finite() {
        return Err("Expected finite speed, grip, and wind inputs");
    }
    if v0_kph <= 0.0 || mu <= 0.0 || wind_ms < 0.0 {
        return Err("Expected positive speed and grip, nonnegative wind and finite inputs");
    }
    Ok(())
}

pub fn validate_storm_batch_inputs(
    speeds: &[f64],
    mus: &[f64],
    winds: &[f64],
    decels: &[bool],
) -> Result<(), &'static str> {
    let n = speeds.len();
    if n == 0 || n > MAX_BATCH_CASES {
        return Err("Storm batch must be non-empty and within MAX_BATCH_CASES");
    }
    if mus.len() != n || winds.len() != n || decels.len() != n {
        return Err("speeds, mus, winds, and decels must have identical lengths");
    }
    for i in 0..n {
        validate_storm_inputs(speeds[i], mus[i], winds[i])?;
    }
    Ok(())
}

pub fn validate_envelope_axis(
    values: &[f64],
    allow_zero: bool,
) -> Result<(), &'static str> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return Err("Envelope axis must be a finite, strictly increasing, non-empty vector");
    }
    if values.windows(2).any(|w| w[1] <= w[0]) {
        return Err("Envelope axis must be strictly increasing");
    }
    if values[0] < 0.0 || (!allow_zero && values[0] == 0.0) {
        return Err("Envelope axis minimum out of bounds");
    }
    Ok(())
}

pub fn validate_envelope_axes(
    speeds_kph: &[f64],
    mus: &[f64],
    winds_ms: &[f64],
) -> Result<(), &'static str> {
    validate_envelope_axis(speeds_kph, false)?;
    validate_envelope_axis(mus, false)?;
    validate_envelope_axis(winds_ms, true)?;
    let total = winds_ms
        .len()
        .checked_mul(mus.len())
        .and_then(|v| v.checked_mul(speeds_kph.len()))
        .ok_or("Envelope grid cell count overflow")?;
    if total == 0 || total > MAX_BATCH_CASES {
        return Err("Envelope grid cell count exceeds MAX_BATCH_CASES");
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct StormSummaryScalar {
    pub max_abs_y: f64,
    pub final_abs_y: f64,
    pub max_abs_yaw_rate: f64,
    pub final_abs_yaw_rate: f64,
    pub peak_energy: f64,
    pub final_energy: f64,
    pub max_healthy_rho: f64,
    pub final_healthy_rho: f64,
    pub min_avg_margin: f64,
    pub max_friction_violation: f64,
    pub peak_lateral_deficit: f64,
    pub lane_departed: bool,
    pub boundary_alarm_triggered: bool,
    pub boundary_alarm_time: Option<f64>,
    pub final_speed_kph: f64,
}

#[derive(Clone, Debug)]
pub struct StormTrace {
    pub summary: StormSummaryScalar,
    pub t: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub psi: Vec<f64>,
    pub r: Vec<f64>,
    pub y_pos: Vec<f64>,
    pub delta: Vec<f64>,
    pub wind_y: Vec<f64>,
    pub aero_force: Vec<f64>,
    pub aero_moment: Vec<f64>,
    pub impact_moment: Vec<f64>,
    pub energy: Vec<f64>,
    pub fz: Vec<[f64; 4]>,
    pub fx_tire: Vec<[f64; 4]>,
    pub fy_tire: Vec<[f64; 4]>,
    pub t_motor: Vec<[f64; 4]>,
    pub rho: Vec<[f64; 4]>,
    pub boundary_alarm_label: String,
    pub v0_kph: f64,
    pub mu: f64,
    pub wind_ms: f64,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct EnvelopeGrid {
    pub speeds_kph: Vec<f64>,
    pub mus: Vec<f64>,
    pub winds_ms: Vec<f64>,
    pub seed: u64,
    /// Flattened (wind_idx, mu_idx, speed_idx) row-major
    pub regions: Vec<u8>,
    pub raw: Vec<StormSummaryScalar>,
    pub controlled: Vec<StormSummaryScalar>,
}

/// Generate OU gust history matching `jeddah_storm._gust(n, dt, seed)` to < 1e-14.
pub fn generate_gust(n: usize, dt: f64, seed: u64) -> Vec<f64> {
    let decay = (-dt / 0.18).exp();
    let b0 = (1.0 - decay * decay).sqrt();
    let mut rng = NumpyPcg64::from_seed(seed);
    let mut out = Vec::with_capacity(n);
    let mut y = 0.0;
    for _ in 0..n {
        let z = rng.standard_normal();
        y = b0 * z + decay * y;
        out.push(y);
    }
    out
}

#[inline]
fn allocate_storm(limit: [f64; 4], net: f64, moment: f64, half_track: f64) -> [f64; 4] {
    let left = limit[0] + limit[2];
    let right = limit[1] + limit[3];
    let d = (moment / half_track).clamp(-right - left, right + left);
    let lo = (-left).max(-right - d);
    let hi = left.min(right - d);
    let fl = (0.5 * (net - d)).max(lo).min(hi);
    let frac_l = fl / left.max(1e-9);
    let frac_r = (fl + d) / right.max(1e-9);
    [
        limit[0] * frac_l,
        limit[1] * frac_r,
        limit[2] * frac_l,
        limit[3] * frac_r,
    ]
}

struct PrecomputedEnv {
    n_steps: usize,
    t: Vec<f64>,
    wind_factor: Vec<f64>,
    impact: Vec<f64>,
    kick: Vec<f64>,
    cos_camber_grade: Vec<f64>,
    sin_camber: Vec<f64>,
    sin_grade: Vec<f64>,
}

fn precompute_env(seed: u64, gust_override: Option<&[f64]>) -> PrecomputedEnv {
    let n_steps = (DURATION / DT).round() as usize + 1;
    let mut t = Vec::with_capacity(n_steps);
    for i in 0..n_steps {
        t.push((i as f64) * DT);
    }
    let gust_owned;
    let gust: &[f64] = match gust_override {
        Some(g) => {
            assert!(
                g.len() >= n_steps && g[..n_steps].iter().all(|v| v.is_finite()),
                "gust_override must provide at least n_steps finite samples"
            );
            g
        }
        None => {
            gust_owned = generate_gust(n_steps, DT, seed);
            &gust_owned
        }
    };

    let mut wind_factor = Vec::with_capacity(n_steps);
    let mut impact = Vec::with_capacity(n_steps);
    let mut kick = Vec::with_capacity(n_steps);
    let mut cos_cg = Vec::with_capacity(n_steps);
    let mut sin_c = Vec::with_capacity(n_steps);
    let mut sin_g = Vec::with_capacity(n_steps);

    for i in 0..n_steps {
        let now = t[i];
        let s_p = (core::f64::consts::PI * now / DURATION).sin();
        let packet = s_p * s_p;
        wind_factor.push(-(1.0 + 0.11 * gust[i] * packet));
        let c_ang = packet * 0.019 * (4.1 * now).sin();
        let g_ang = packet * 0.027 * (3.4 * now).sin();
        cos_cg.push(c_ang.cos() * g_ang.cos());
        sin_c.push(c_ang.sin());
        sin_g.push(g_ang.sin());

        let elapsed = (now - FAULT_TIME).max(0.0);
        impact.push(if now >= FAULT_TIME {
            (-elapsed / IMPACT_TAU).exp() / IMPACT_TAU
        } else {
            0.0
        });
        kick.push(-0.017 * (1.0 - (-elapsed / 0.02).exp()) * (-elapsed / 0.35).exp());
    }

    PrecomputedEnv {
        n_steps,
        t,
        wind_factor,
        impact,
        kick,
        cos_camber_grade: cos_cg,
        sin_camber: sin_c,
        sin_grade: sin_g,
    }
}

fn integrate_single(
    v0_kph: f64,
    mu: f64,
    wind_ms: f64,
    enabled: bool,
    decel: bool,
    env: &PrecomputedEnv,
    record_trace: bool,
    seed: u64,
) -> (StormSummaryScalar, Option<StormTrace>) {
    let mut v = VehicleParams::default();
    v.cy_max = 1.10;
    let driver = DriverParams::default();
    let mass = v.mass;
    let h = v.tf * 0.5;
    let (wx, wy) = v.wheel_positions();
    let aero = AIR_DENSITY * v.af_side_ref * v.cy_max;
    let c_gain = CORNERING_GAIN;
    let wb = v.wheelbase();

    let mut vx = v0_kph / 3.6;
    let force0 = aero * vx * wind_ms;
    let down0 = 0.5 * AIR_DENSITY * v.cl_a * vx * vx;
    let front0 = mass * GRAVITY * v.lr / wb + v.downforce_front_frac * down0;
    let rear0 = mass * GRAVITY + down0 - front0;
    let frac = (v.lr + v.x_cp) / wb;
    let psi0 = (((1.0 - frac) * force0 / (mu * rear0)).min(0.90)).atanh() / c_gain;
    let delta0 = ((frac * force0 / (mu * front0)).min(0.90)).atanh() / c_gain - psi0;

    let mut psi = psi0;
    let mut vy = -vx * psi.tan();
    let mut delta = delta0;
    let mut y = 0.0;
    let mut r = 0.0;

    let delay = ((driver.reaction_delay / DT).round() as usize).max(1);
    let mut delayed = vec![0.0; delay];
    let mut torque = [0.0; 4];
    let current_gain = -((-DT / CURRENT_TAU).exp_m1());

    let mut alarm = false;
    let mut first_alarm: Option<f64> = None;
    let mut counter: usize = 0;
    let alarm_steps = (0.04 / DT).round() as usize;

    let mut max_y = 0.0f64;
    let mut max_r = 0.0f64;
    let mut peak_energy = 0.0f64;
    let mut final_energy = 0.0f64;
    let mut max_rho = 0.0f64;
    let mut final_peak_rho = 0.0f64;
    let mut min_avg_margin = 1.0f64;
    let mut excess = 0.0f64;
    let mut deficit = 0.0f64;

    let cap_t = if record_trace { env.n_steps } else { 0 };
    let mut vx_tr = Vec::with_capacity(cap_t);
    let mut vy_tr = Vec::with_capacity(cap_t);
    let mut psi_tr = Vec::with_capacity(cap_t);
    let mut r_tr = Vec::with_capacity(cap_t);
    let mut y_tr = Vec::with_capacity(cap_t);
    let mut delta_tr = Vec::with_capacity(cap_t);
    let mut wind_tr = Vec::with_capacity(cap_t);
    let mut fa_tr = Vec::with_capacity(cap_t);
    let mut ma_tr = Vec::with_capacity(cap_t);
    let mut imp_tr = Vec::with_capacity(cap_t);
    let mut eng_tr = Vec::with_capacity(cap_t);
    let mut fz_tr = Vec::with_capacity(cap_t);
    let mut fx_tr = Vec::with_capacity(cap_t);
    let mut fy_tr = Vec::with_capacity(cap_t);
    let mut tmot_tr = Vec::with_capacity(cap_t);
    let mut rho_tr = Vec::with_capacity(cap_t);

    let v0_mps = v0_kph / 3.6;
    let max_fx_mot = v.t_motor_max / v.rw;

    for i in 0..env.n_steps {
        let now = env.t[i];
        let failed = now >= FAULT_TIME;
        let wind_y = wind_ms * env.wind_factor[i];
        let sn = psi.sin();
        let cs = psi.cos();
        let ydot = vx * sn + vy * cs;
        let ua = vx - wind_y * sn;
        let va = vy - wind_y * cs;
        let fa = -aero * ua.abs() * va;
        let ma = v.x_cp * fa;
        let drag = 0.5 * AIR_DENSITY * v.cd_a * ua * ua.hypot(va);
        let ua_pos = ua.max(0.0);
        let down = 0.5 * AIR_DENSITY * v.cl_a * ua_pos * ua_pos;
        let weight = mass * GRAVITY * env.cos_camber_grade[i];
        let front = 0.5 * (weight * v.lr / wb + v.downforce_front_frac * down);
        let rear = 0.5 * (weight + down) - front;
        let fz = [front, front, rear, rear];
        let mut cap = [fz[0] * mu, fz[1] * mu, fz[2] * mu, fz[3] * mu];
        if failed {
            cap[1] = 0.0;
        }

        let j = i % delay;
        let cmd = (delta0 + delayed[j] + env.kick[i]).clamp(-driver.max_steer, driver.max_steer);
        delayed[j] = -driver.kp_y * y - driver.kp_psi * (psi - psi0) - driver.kd_r * r;
        delta += DT
            * ((cmd - delta) / driver.tau_steer)
                .clamp(-driver.max_steer_rate, driver.max_steer_rate);

        let sd = delta.sin();
        let cd = delta.cos();

        let mut fy = [0.0; 4];
        let mut budget = [0.0; 4];
        for w_i in 0..4 {
            let mut alpha = -(vy + wx[w_i] * r).atan2((vx - wy[w_i] * r).max(1.0));
            if w_i < 2 {
                alpha += delta;
            }
            fy[w_i] = cap[w_i] * (c_gain * alpha).tanh();
            budget[w_i] = (cap[w_i] * cap[w_i] - fy[w_i] * fy[w_i]).max(0.0).sqrt();
        }

        let grade_load = mass * GRAVITY * env.sin_grade[i];
        let fx_hold = drag + v.c_roll * weight + grade_load;
        let lateral_load = fa + mass * GRAVITY * env.sin_camber[i];
        let impact_mz = -h * IMPACT_MASS * v0_mps * env.impact[i];
        let total = cap[0] + cap[1] + cap[2] + cap[3];

        let external_y = lateral_load * cs - fx_hold * sn;
        let def_now = external_y.abs() - total;
        if def_now > deficit {
            deficit = def_now;
        }

        let request = if enabled {
            let required = -lateral_load - mass * (2.3 * y + 2.6 * ydot);
            let mut phi = (required / total).clamp(-0.94, 0.94).atanh() / c_gain;
            phi -= delta * (cap[0] + cap[1]) / total;
            let beta = vy.atan2(vx.max(1.0));
            let yaw_ref = v.iz * (84.0 * (beta + phi) - 16.0 * r);
            let natural = ma + v.lf * cd * (fy[0] + fy[1]) - v.lr * (fy[2] + fy[3]);
            let net = if alarm && decel {
                -mass * 0.40 * GRAVITY * mu
            } else {
                fx_hold
            };
            let limits = [
                (0.88 * budget[0]).min(max_fx_mot),
                (0.88 * budget[1]).min(max_fx_mot),
                (0.88 * budget[2]).min(max_fx_mot),
                (0.88 * budget[3]).min(max_fx_mot),
            ];
            allocate_storm(limits, net, yaw_ref - natural, h)
        } else if failed {
            [0.0; 4]
        } else {
            [fx_hold * 0.25; 4]
        };

        let mut fx = [0.0; 4];
        let mut rho = [0.0; 4];
        let mut peak = 0.0f64;
        let mut rho_sum = 0.0;
        for w_i in 0..4 {
            fx[w_i] = (torque[w_i] / v.rw).clamp(-budget[w_i], budget[w_i]);
            let f_mag = fx[w_i].hypot(fy[w_i]);
            let lim_w = mu * fz[w_i];
            rho[w_i] = f_mag / lim_w;
            if rho[w_i] > peak {
                peak = rho[w_i];
            }
            rho_sum += rho[w_i];
            let exc = f_mag - lim_w;
            if exc > excess {
                excess = exc;
            }
        }
        final_peak_rho = peak;

        if failed {
            if peak > max_rho {
                max_rho = peak;
            }
            let avg_m = 1.0 - rho_sum / 3.0; // FR == 0
            if avg_m < min_avg_margin {
                min_avg_margin = avg_m;
            }
        }

        if enabled {
            if peak >= 0.95 {
                counter += 1;
            } else {
                counter = 0;
            }
            if counter >= alarm_steps {
                alarm = true;
                if first_alarm.is_none() {
                    first_alarm = Some(now);
                }
            }
        }

        let energy = 0.5 * (mass * (ydot * ydot + (1.4 * y) * (1.4 * y)) + v.iz * r * r);
        final_energy = energy;
        if y.abs() > max_y {
            max_y = y.abs();
        }
        if r.abs() > max_r {
            max_r = r.abs();
        }
        if energy > peak_energy {
            peak_energy = energy;
        }

        if record_trace {
            vx_tr.push(vx);
            vy_tr.push(vy);
            psi_tr.push(psi);
            r_tr.push(r);
            y_tr.push(y);
            delta_tr.push(delta);
            wind_tr.push(wind_y);
            fa_tr.push(fa);
            ma_tr.push(ma);
            imp_tr.push(impact_mz);
            eng_tr.push(energy);
            fz_tr.push(fz);
            fx_tr.push(fx);
            fy_tr.push(fy);
            tmot_tr.push([v.rw * fx[0], v.rw * fx[1], v.rw * fx[2], v.rw * fx[3]]);
            rho_tr.push(rho);
        }

        let mut bx = fx;
        let mut by = fy;
        bx[0] = cd * fx[0] - sd * fy[0];
        bx[1] = cd * fx[1] - sd * fy[1];
        by[0] = sd * fx[0] + cd * fy[0];
        by[1] = sd * fx[1] + cd * fy[1];

        let ax = (bx[0] + bx[1] + bx[2] + bx[3] - fx_hold) / mass;
        let ay = (by[0] + by[1] + by[2] + by[3] + lateral_load) / mass;
        let mut mz_t = ma + impact_mz;
        for w_i in 0..4 {
            mz_t += wx[w_i] * by[w_i] - wy[w_i] * bx[w_i];
        }
        let dr = mz_t / v.iz;

        if i + 1 < env.n_steps {
            let next_vx = vx + DT * (ax + r * vy);
            let next_vy = vy + DT * (ay - r * vx);
            vx = next_vx;
            vy = next_vy;
            y += DT * ydot;
            psi += DT * r;
            r += DT * dr;
            for w_i in 0..4 {
                torque[w_i] += current_gain * (v.rw * request[w_i] - torque[w_i]);
            }
        }
    }

    let summary = StormSummaryScalar {
        max_abs_y: max_y,
        final_abs_y: y.abs(),
        max_abs_yaw_rate: max_r,
        final_abs_yaw_rate: r.abs(),
        peak_energy,
        final_energy,
        max_healthy_rho: max_rho,
        final_healthy_rho: final_peak_rho,
        min_avg_margin,
        max_friction_violation: excess,
        peak_lateral_deficit: deficit,
        lane_departed: max_y > LANE_HALF_WIDTH,
        boundary_alarm_triggered: alarm,
        boundary_alarm_time: first_alarm,
        final_speed_kph: vx * 3.6,
    };

    if !record_trace {
        return (summary, None);
    }

    let label = if !enabled {
        STATE_NO_ZERO_RING_BASELINE.to_string()
    } else if alarm {
        STATE_FRICTION_CIRCLE_SATURATED.to_string()
    } else {
        STATE_FAULT_ISOLATED_3WD.to_string()
    };

    let trace = StormTrace {
        summary: summary.clone(),
        t: env.t.clone(),
        vx: vx_tr,
        vy: vy_tr,
        psi: psi_tr,
        r: r_tr,
        y_pos: y_tr,
        delta: delta_tr,
        wind_y: wind_tr,
        aero_force: fa_tr,
        aero_moment: ma_tr,
        impact_moment: imp_tr,
        energy: eng_tr,
        fz: fz_tr,
        fx_tire: fx_tr,
        fy_tire: fy_tr,
        t_motor: tmot_tr,
        rho: rho_tr,
        boundary_alarm_label: label,
        v0_kph,
        mu,
        wind_ms,
        seed,
    };
    (summary, Some(trace))
}

pub fn simulate_jeddah(
    v0_kph: f64,
    mu: f64,
    wind_ms: f64,
    seed: u64,
    zero_ring_enabled: bool,
    enable_decel: bool,
    gust_override: Option<&[f64]>,
) -> StormTrace {
    if let Err(msg) = validate_storm_inputs(v0_kph, mu, wind_ms) {
        panic!("Invalid storm inputs: {msg}");
    }
    let env = precompute_env(seed, gust_override);
    let (_, trace) = integrate_single(
        v0_kph,
        mu,
        wind_ms,
        zero_ring_enabled,
        enable_decel,
        &env,
        true,
        seed,
    );
    trace.unwrap()
}

pub fn simulate_storm_batch(
    speeds: &[f64],
    mus: &[f64],
    winds: &[f64],
    decels: &[bool],
    seed: u64,
    zero_ring_enabled: bool,
    gust_override: Option<&[f64]>,
) -> Vec<StormSummaryScalar> {
    if let Err(msg) = validate_storm_batch_inputs(speeds, mus, winds, decels) {
        panic!("Invalid storm batch inputs: {msg}");
    }
    let env = precompute_env(seed, gust_override);
    let n = speeds.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let (summary, _) = integrate_single(
            speeds[i],
            mus[i],
            winds[i],
            zero_ring_enabled,
            decels[i],
            &env,
            false,
            seed,
        );
        out.push(summary);
    }
    out
}

#[inline]
pub fn is_recovered(s: &StormSummaryScalar) -> bool {
    !s.lane_departed
        && s.final_abs_y < END_Y_TOL_M
        && s.final_abs_yaw_rate < END_R_TOL_RAD_S
        && s.final_healthy_rho < 1.0 - RHO_EPS
        && s.final_energy <= MAX_ENERGY_RATIO * s.peak_energy
}

pub fn scan_operating_envelope(
    speeds_kph: &[f64],
    mus: &[f64],
    winds_ms: &[f64],
    seed: u64,
    gust_override: Option<&[f64]>,
) -> EnvelopeGrid {
    if let Err(msg) = validate_envelope_axes(speeds_kph, mus, winds_ms) {
        panic!("Invalid operating envelope axes: {msg}");
    }
    let env = precompute_env(seed, gust_override);
    let total = winds_ms.len() * mus.len() * speeds_kph.len();
    let mut regions = Vec::with_capacity(total);
    let mut raw = Vec::with_capacity(total);
    let mut controlled = Vec::with_capacity(total);

    for &w in winds_ms {
        for &mu in mus {
            for &v in speeds_kph {
                let (r_sum, _) = integrate_single(v, mu, w, true, false, &env, false, seed);
                let (c_sum, _) = integrate_single(v, mu, w, true, true, &env, false, seed);

                let stable = !r_sum.boundary_alarm_triggered
                    && is_recovered(&r_sum)
                    && r_sum.max_healthy_rho < 1.0 - RHO_EPS;
                let decel = c_sum.boundary_alarm_triggered
                    && c_sum.final_speed_kph < v - SPEED_EPS_KPH
                    && c_sum.final_speed_kph < r_sum.final_speed_kph - SPEED_EPS_KPH
                    && is_recovered(&c_sum);

                let reg = if stable {
                    REGION_STABLE
                } else if decel {
                    REGION_EARLY_DECEL_REQUEST
                } else {
                    REGION_OUTSIDE
                };
                regions.push(reg);
                raw.push(r_sum);
                controlled.push(c_sum);
            }
        }
    }

    EnvelopeGrid {
        speeds_kph: speeds_kph.to_vec(),
        mus: mus.to_vec(),
        winds_ms: winds_ms.to_vec(),
        seed,
        regions,
        raw,
        controlled,
    }
}
