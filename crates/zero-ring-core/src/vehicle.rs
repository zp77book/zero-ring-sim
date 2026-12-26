//! Nonlinear 3-DOF + 4-wheel rotational vehicle dynamics and Zero-Ring 1.0 controller.
//!
//! Direct 1000 Hz RK4 port of `zero_ring_sim.vehicle_dynamics` maintaining bit-level
//! physical fidelity with combined-slip Pacejka friction circles and 25-sweep WLS allocation.

pub const GRAVITY: f64 = 9.81;
pub const AIR_DENSITY: f64 = 1.225;
pub const MAX_SIM_STEPS: usize = 5_000_000;
pub const MAX_SUBSTEPS: usize = 1_000;
pub const MAX_DELAY_STEPS: usize = 1_000_000;

pub const STATE_NOMINAL: &str = "NOMINAL";
pub const STATE_FAULT_ISOLATED_3WD: &str = "FAULT_ISOLATED_3WD";
pub const STATE_FRICTION_CIRCLE_SATURATED: &str =
    "FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST";
pub const STATE_NO_ZERO_RING_BASELINE: &str = "NO_ZERO_RING_BASELINE";

#[derive(Clone, Debug)]
pub struct VehicleParams {
    pub mass: f64,
    pub iz: f64,
    pub lf: f64,
    pub lr: f64,
    pub tf: f64,
    pub tr: f64,
    pub h_cg: f64,
    pub rw: f64,
    pub jw: f64,
    pub roll_stiff_front: f64,
    pub cd_a: f64,
    pub cl_a: f64,
    pub downforce_front_frac: f64,
    pub af_side_ref: f64,
    pub cy_max: f64,
    pub x_cp: f64,
    pub pacejka_b: f64,
    pub pacejka_c: f64,
    pub pacejka_e: f64,
    pub kappa_peak: f64,
    pub alpha_peak: f64,
    pub c_roll: f64,
    pub t_motor_max: f64,
    pub tau_motor: f64,
    pub tau_load_transfer: f64,
}

impl Default for VehicleParams {
    fn default() -> Self {
        Self {
            mass: 1420.0,
            iz: 2180.0,
            lf: 1.32,
            lr: 1.43,
            tf: 1.64,
            tr: 1.64,
            h_cg: 0.44,
            rw: 0.33,
            jw: 1.25,
            roll_stiff_front: 0.52,
            cd_a: 0.68,
            cl_a: 1.25,
            downforce_front_frac: 0.45,
            af_side_ref: 2.05,
            cy_max: 1.28,
            x_cp: 0.24,
            pacejka_b: 2.65,
            pacejka_c: 1.40,
            pacejka_e: 0.40,
            kappa_peak: 0.10,
            alpha_peak: 0.10,
            c_roll: 0.012,
            t_motor_max: 850.0,
            tau_motor: 0.003,
            tau_load_transfer: 0.020,
        }
    }
}

impl VehicleParams {
    #[inline]
    pub fn wheelbase(&self) -> f64 {
        self.lf + self.lr
    }

    #[inline]
    pub fn wheel_positions(&self) -> ([f64; 4], [f64; 4]) {
        (
            [self.lf, self.lf, -self.lr, -self.lr],
            [
                self.tf * 0.5,
                -self.tf * 0.5,
                self.tr * 0.5,
                -self.tr * 0.5,
            ],
        )
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        let all_finite = [
            self.mass,
            self.iz,
            self.lf,
            self.lr,
            self.tf,
            self.tr,
            self.h_cg,
            self.rw,
            self.jw,
            self.roll_stiff_front,
            self.cd_a,
            self.cl_a,
            self.downforce_front_frac,
            self.af_side_ref,
            self.cy_max,
            self.x_cp,
            self.pacejka_b,
            self.pacejka_c,
            self.pacejka_e,
            self.kappa_peak,
            self.alpha_peak,
            self.c_roll,
            self.t_motor_max,
            self.tau_motor,
            self.tau_load_transfer,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !all_finite {
            return Err("VehicleParams contains non-finite value");
        }
        if self.mass <= 0.0
            || self.iz <= 0.0
            || self.lf <= 0.0
            || self.lr <= 0.0
            || self.tf <= 0.0
            || self.tr <= 0.0
            || self.rw <= 0.0
            || self.jw <= 0.0
        {
            return Err("VehicleParams inertia and geometry dimensions must be positive");
        }
        if self.h_cg < 0.0
            || !(0.0..=1.0).contains(&self.roll_stiff_front)
            || self.cd_a < 0.0
            || !(0.0..=1.0).contains(&self.downforce_front_frac)
            || self.af_side_ref < 0.0
            || self.cy_max < 0.0
            || self.c_roll < 0.0
            || self.t_motor_max < 0.0
            || self.tau_motor < 0.0
            || self.tau_load_transfer < 0.0
        {
            return Err("VehicleParams physical magnitudes and fractions out of bounds");
        }
        if self.pacejka_b <= 0.0
            || self.pacejka_c <= 0.0
            || self.kappa_peak <= 0.0
            || self.alpha_peak <= 0.0
            || self.alpha_peak >= core::f64::consts::FRAC_PI_2
        {
            return Err("VehicleParams Pacejka tire parameters out of bounds");
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct DriverParams {
    pub reaction_delay: f64,
    pub kp_y: f64,
    pub kp_psi: f64,
    pub kd_r: f64,
    pub max_steer: f64,
    pub max_steer_rate: f64,
    pub tau_steer: f64,
}

impl Default for DriverParams {
    fn default() -> Self {
        Self {
            reaction_delay: 0.28,
            kp_y: 0.016,
            kp_psi: 0.55,
            kd_r: 0.09,
            max_steer: 0.22,
            max_steer_rate: 0.45,
            tau_steer: 0.045,
        }
    }
}

impl DriverParams {
    pub fn validate(&self, dt: f64) -> Result<(), &'static str> {
        let all_finite = [
            self.reaction_delay,
            self.kp_y,
            self.kp_psi,
            self.kd_r,
            self.max_steer,
            self.max_steer_rate,
            self.tau_steer,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !all_finite {
            return Err("DriverParams contains non-finite value");
        }
        if self.reaction_delay < 0.0
            || self.max_steer < 0.0
            || self.max_steer_rate < 0.0
            || self.tau_steer < 0.0
        {
            return Err("DriverParams delay, steering limits, and time constant must be non-negative");
        }
        let delay_steps = (self.reaction_delay / dt).round();
        if !delay_steps.is_finite() || delay_steps > (MAX_DELAY_STEPS as f64) {
            return Err("DriverParams reaction_delay exceeds maximum step buffer");
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ZeroRingControllerParams {
    pub enabled: bool,
    pub control_dt: f64,
    pub fault_detect_delay: f64,
    pub k_r: f64,
    pub k_psi: f64,
    pub k_beta: f64,
    pub k_y: f64,
    pub k_ydot: f64,
    pub mz_cmd_max: f64,
    pub tau_dob: f64,
    pub alloc_margin: f64,
    pub w_mz: f64,
    pub w_fx: f64,
    pub w_balance: f64,
    pub slip_guard_start: f64,
    pub slip_guard_gain: f64,
    pub sat_rho_thresh: f64,
    pub sat_margin_thresh: f64,
    pub sat_deficit_thresh: f64,
    pub sat_hold_time: f64,
    pub early_decel_mu_frac: f64,
}

impl Default for ZeroRingControllerParams {
    fn default() -> Self {
        Self {
            enabled: true,
            control_dt: 0.001,
            fault_detect_delay: 0.003,
            k_r: 10500.0,
            k_psi: 31000.0,
            k_beta: 8200.0,
            k_y: 4000.0,
            k_ydot: 1900.0,
            mz_cmd_max: 4500.0,
            tau_dob: 0.012,
            alloc_margin: 0.94,
            w_mz: 1.0,
            w_fx: 0.04,
            w_balance: 8.0e4,
            slip_guard_start: 0.80,
            slip_guard_gain: 4200.0,
            sat_rho_thresh: 0.93,
            sat_margin_thresh: 0.14,
            sat_deficit_thresh: 160.0,
            sat_hold_time: 0.025,
            early_decel_mu_frac: 0.85,
        }
    }
}

impl ZeroRingControllerParams {
    pub fn validate(&self) -> Result<(), &'static str> {
        let all_finite = [
            self.control_dt,
            self.fault_detect_delay,
            self.k_r,
            self.k_psi,
            self.k_beta,
            self.k_y,
            self.k_ydot,
            self.mz_cmd_max,
            self.tau_dob,
            self.alloc_margin,
            self.w_mz,
            self.w_fx,
            self.w_balance,
            self.slip_guard_start,
            self.slip_guard_gain,
            self.sat_rho_thresh,
            self.sat_margin_thresh,
            self.sat_deficit_thresh,
            self.sat_hold_time,
            self.early_decel_mu_frac,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !all_finite {
            return Err("ZeroRingControllerParams contains non-finite value");
        }
        if self.control_dt <= 0.0
            || self.fault_detect_delay < 0.0
            || self.mz_cmd_max < 0.0
            || self.tau_dob < 0.0
            || self.alloc_margin <= 0.0
            || self.w_mz < 0.0
            || self.w_fx < 0.0
            || self.w_balance < 0.0
            || self.sat_hold_time < 0.0
            || self.early_decel_mu_frac < 0.0
        {
            return Err("ZeroRingControllerParams bounds violated");
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ScenarioConfig {
    pub name: String,
    pub v0_kph: f64,
    pub mu: f64,
    pub duration: f64,
    pub dt: f64,
    pub n_substeps: usize,
    pub fault_time: f64,
    pub fault_wheel: usize,
    pub fault_burst_tau: f64,
    pub fault_drag_mu_ratio: f64,
    pub fault_lat_mu_ratio: f64,
    pub fault_steer_kick_rad: f64,
    pub fault_steer_kick_decay: f64,
    pub lane_half_width: f64,
    pub crosswind_base_mps: f64,
    pub crosswind_gust_mps: f64,
    pub crosswind_gust_start: f64,
    pub crosswind_gust_ramp: f64,
    pub vehicle: VehicleParams,
    pub driver: DriverParams,
    pub controller: ZeroRingControllerParams,
}

impl ScenarioConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        let all_finite = [
            self.v0_kph,
            self.mu,
            self.duration,
            self.dt,
            self.fault_time,
            self.fault_burst_tau,
            self.fault_drag_mu_ratio,
            self.fault_lat_mu_ratio,
            self.fault_steer_kick_rad,
            self.fault_steer_kick_decay,
            self.lane_half_width,
            self.crosswind_base_mps,
            self.crosswind_gust_mps,
            self.crosswind_gust_start,
            self.crosswind_gust_ramp,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !all_finite {
            return Err("ScenarioConfig contains non-finite value");
        }
        if self.v0_kph <= 0.0 {
            return Err("v0_kph must be finite and positive");
        }
        if self.mu <= 0.0 {
            return Err("mu must be finite and positive");
        }
        if self.duration <= 0.0 || self.dt <= 0.0 {
            return Err("duration and dt must be finite and positive");
        }
        let steps_f = (self.duration / self.dt).round();
        if !steps_f.is_finite() || steps_f < 1.0 || steps_f > (MAX_SIM_STEPS as f64) {
            return Err("duration / dt step count out of valid range [1, 5_000_000]");
        }
        if self.n_substeps == 0 || self.n_substeps > MAX_SUBSTEPS {
            return Err("n_substeps must be in [1, 1000]");
        }
        if self.fault_wheel >= 4 {
            return Err("fault_wheel index must be in 0..=3");
        }
        if self.lane_half_width <= 0.0 {
            return Err("lane_half_width must be positive");
        }
        if self.fault_burst_tau < 0.0
            || self.fault_drag_mu_ratio < 0.0
            || self.fault_lat_mu_ratio < 0.0
            || self.fault_steer_kick_decay < 0.0
            || self.crosswind_gust_ramp < 0.0
        {
            return Err("ScenarioConfig time constants and friction ratios must be non-negative");
        }
        self.vehicle.validate()?;
        self.driver.validate(self.dt)?;
        self.controller.validate()?;
        Ok(())
    }
}

pub fn make_jiading_160kph_scenario(zero_ring_enabled: bool) -> ScenarioConfig {
    let mut ctrl = ZeroRingControllerParams::default();
    ctrl.enabled = zero_ring_enabled;
    ScenarioConfig {
        name: if zero_ring_enabled {
            "Jiading 160 km/h (Zero-Ring 1.0)".to_string()
        } else {
            "Jiading 160 km/h (No Zero-Ring Baseline)".to_string()
        },
        v0_kph: 160.0,
        mu: 0.32,
        duration: 4.5,
        dt: 0.001,
        n_substeps: 1,
        fault_time: 0.5,
        fault_wheel: 1,
        fault_burst_tau: 0.015,
        fault_drag_mu_ratio: 0.92,
        fault_lat_mu_ratio: 0.08,
        fault_steer_kick_rad: -0.016,
        fault_steer_kick_decay: 0.35,
        lane_half_width: 1.75,
        crosswind_base_mps: -3.5,
        crosswind_gust_mps: 0.0,
        crosswind_gust_start: 0.35,
        crosswind_gust_ramp: 0.40,
        vehicle: VehicleParams::default(),
        driver: DriverParams::default(),
        controller: ctrl,
    }
}

pub fn make_finland_140kph_scenario() -> ScenarioConfig {
    ScenarioConfig {
        name: "Finland 140 km/h Over-Limit Stress Test (Zero-Ring 1.0)".to_string(),
        v0_kph: 140.0,
        mu: 0.14,
        duration: 4.5,
        dt: 0.001,
        n_substeps: 1,
        fault_time: 0.5,
        fault_wheel: 1,
        fault_burst_tau: 0.015,
        fault_drag_mu_ratio: 0.92,
        fault_lat_mu_ratio: 0.08,
        fault_steer_kick_rad: -0.018,
        fault_steer_kick_decay: 0.35,
        lane_half_width: 1.75,
        crosswind_base_mps: -5.0,
        crosswind_gust_mps: -15.5,
        crosswind_gust_start: 0.35,
        crosswind_gust_ramp: 0.45,
        vehicle: VehicleParams::default(),
        driver: DriverParams::default(),
        controller: ZeroRingControllerParams::default(),
    }
}

#[derive(Clone, Debug)]
pub struct SimulationResult {
    pub scenario_name: String,
    pub t: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub r: Vec<f64>,
    pub x_pos: Vec<f64>,
    pub y_pos: Vec<f64>,
    pub psi: Vec<f64>,
    pub beta: Vec<f64>,
    pub delta: Vec<f64>,
    pub omega: Vec<[f64; 4]>,
    pub fz: Vec<[f64; 4]>,
    pub fx_tire: Vec<[f64; 4]>,
    pub fy_tire: Vec<[f64; 4]>,
    pub t_motor: Vec<[f64; 4]>,
    pub kappa: Vec<[f64; 4]>,
    pub alpha: Vec<[f64; 4]>,
    pub rho: Vec<[f64; 4]>,
    pub residual_margin: Vec<f64>,
    pub mz_cmd: Vec<f64>,
    pub mz_avail: Vec<f64>,
    pub mz_deficit: Vec<f64>,
    pub wind_y: Vec<f64>,
    pub v_lyap: Vec<f64>,
    pub boundary_state: Vec<String>,
    pub early_decel_active: Vec<bool>,
    pub max_abs_y: f64,
    pub final_abs_y: f64,
    pub max_abs_yaw_rate: f64,
    pub max_abs_beta_deg: f64,
    pub lane_departed: bool,
    pub max_healthy_rho: f64,
    pub min_residual_margin: f64,
    pub max_friction_violation: f64,
    pub boundary_alarm_triggered: bool,
    pub boundary_alarm_time: Option<f64>,
    pub boundary_alarm_label: String,
    pub final_speed_kph: f64,
}

#[inline]
pub fn crosswind_profile(t: f64, cfg: &ScenarioConfig) -> f64 {
    let mut w = cfg.crosswind_base_mps;
    if cfg.crosswind_gust_mps.abs() > 1e-9 && t >= cfg.crosswind_gust_start {
        let s = ((t - cfg.crosswind_gust_start) / cfg.crosswind_gust_ramp.max(1e-3)).min(1.0);
        w += cfg.crosswind_gust_mps * 0.5 * (1.0 - (core::f64::consts::PI * s).cos());
    }
    w
}

#[inline]
pub fn compute_aero_forces(
    vx: f64,
    vy: f64,
    psi: f64,
    wind_y_global: f64,
    vp: &VehicleParams,
) -> (f64, f64, f64, f64) {
    let w_bx = wind_y_global * psi.sin();
    let w_by = wind_y_global * psi.cos();
    let v_air_x = vx - w_bx;
    let v_air_y = vy - w_by;
    let v_air_sq = v_air_x * v_air_x + v_air_y * v_air_y;
    let v_air = v_air_sq.sqrt();

    let q_dyn = 0.5 * AIR_DENSITY * v_air_sq;
    let fx_aero = -0.5 * AIR_DENSITY * vp.cd_a * v_air_x * v_air;

    let beta_a = (-v_air_y).atan2(v_air_x.abs().max(1.0));
    let cy = vp.cy_max * (2.0 * beta_a).sin();
    let fy_aero = q_dyn * vp.af_side_ref * cy;
    let mz_aero = vp.x_cp * fy_aero;

    let vx_pos = v_air_x.max(0.0);
    let f_down = 0.5 * AIR_DENSITY * vp.cl_a * vx_pos * vx_pos;
    (fx_aero, fy_aero, mz_aero, f_down)
}

#[inline]
pub fn compute_normal_loads(ax: f64, ay: f64, f_down: f64, vp: &VehicleParams) -> [f64; 4] {
    let l = vp.wheelbase();
    let fz_f_tot = vp.mass * GRAVITY * (vp.lr / l) + vp.downforce_front_frac * f_down;
    let fz_r_tot = vp.mass * GRAVITY * (vp.lf / l) + (1.0 - vp.downforce_front_frac) * f_down;

    let dfz_x = vp.mass * ax * vp.h_cg / l;
    let dfz_yf = vp.roll_stiff_front * vp.mass * ay * vp.h_cg / vp.tf;
    let dfz_yr = (1.0 - vp.roll_stiff_front) * vp.mass * ay * vp.h_cg / vp.tr;

    [
        (0.5 * fz_f_tot - 0.5 * dfz_x - dfz_yf).max(10.0),
        (0.5 * fz_f_tot - 0.5 * dfz_x + dfz_yf).max(10.0),
        (0.5 * fz_r_tot + 0.5 * dfz_x - dfz_yr).max(10.0),
        (0.5 * fz_r_tot + 0.5 * dfz_x + dfz_yr).max(10.0),
    ]
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compute_tire_forces(
    vx: f64,
    vy: f64,
    r: f64,
    delta: f64,
    omega: &[f64; 4],
    fz: &[f64; 4],
    mu: f64,
    fault_progress: f64,
    cfg: &ScenarioConfig,
) -> ([f64; 4], [f64; 4], [f64; 4], [f64; 4], [f64; 4], [f64; 4]) {
    let vp = &cfg.vehicle;
    let (wx, wy) = vp.wheel_positions();
    let deltas = [delta, delta, 0.0, 0.0];
    let cos_d = [deltas[0].cos(), deltas[1].cos(), 1.0, 1.0];
    let sin_d = [deltas[0].sin(), deltas[1].sin(), 0.0, 0.0];

    let mut fx_tire = [0.0; 4];
    let mut fy_tire = [0.0; 4];
    let mut fx_body = [0.0; 4];
    let mut fy_body = [0.0; 4];
    let mut kappa = [0.0; 4];
    let mut alpha = [0.0; 4];
    let mut v_wx = [0.0; 4];

    let tan_ap = vp.alpha_peak.tan();
    let b = vp.pacejka_b;
    let c = vp.pacejka_c;
    let e = vp.pacejka_e;

    for j in 0..4 {
        let v_bx = vx - r * wy[j];
        let v_by = vy + r * wx[j];
        v_wx[j] = v_bx * cos_d[j] + v_by * sin_d[j];
        let v_wy = -v_bx * sin_d[j] + v_by * cos_d[j];

        let v_denom = v_wx[j].abs().max(2.0);
        kappa[j] = ((vp.rw * omega[j] - v_wx[j]) / v_denom).clamp(-1.5, 1.5);
        alpha[j] = -v_wy.atan2(v_denom);

        let sx = kappa[j] / vp.kappa_peak;
        let sy = alpha[j].clamp(-1.1, 1.1).tan() / tan_ap;
        let s = sx.hypot(sy);

        let d_max = mu * fz[j];
        let bs = b * s;
        let f_tot = d_max * (c * (bs - e * (bs - bs.atan())).atan()).sin();

        if s < 1.0e-6 {
            let slope0 = d_max * b * c;
            fx_tire[j] = slope0 * sx;
            fy_tire[j] = slope0 * sy;
        } else {
            fx_tire[j] = f_tot * (sx / s);
            fy_tire[j] = f_tot * (sy / s);
        }
    }

    if fault_progress > 0.0 {
        let fw = cfg.fault_wheel;
        let d_fw = mu * fz[fw];
        let f_drag_blown = -cfg.fault_drag_mu_ratio * d_fw * (v_wx[fw] / 1.5).tanh();
        let f_lat_blown = cfg.fault_lat_mu_ratio * fy_tire[fw];

        let mut fx_fw = (1.0 - fault_progress) * fx_tire[fw] + fault_progress * f_drag_blown;
        let mut fy_fw = (1.0 - fault_progress) * fy_tire[fw] + fault_progress * f_lat_blown;

        let mag_fw = fx_fw.hypot(fy_fw);
        if mag_fw > d_fw && mag_fw > 1e-9 {
            let scale = d_fw / mag_fw;
            fx_fw *= scale;
            fy_fw *= scale;
        }
        fx_tire[fw] = fx_fw;
        fy_tire[fw] = fy_fw;
    }

    for j in 0..4 {
        fx_body[j] = fx_tire[j] * cos_d[j] - fy_tire[j] * sin_d[j];
        fy_body[j] = fx_tire[j] * sin_d[j] + fy_tire[j] * cos_d[j];
    }

    (fx_tire, fy_tire, fx_body, fy_body, kappa, alpha)
}

pub fn allocate_three_wheel_torques(
    mz_cmd: f64,
    fx_cmd: f64,
    fx_lim: &[f64; 4],
    active_mask: &[bool; 4],
    wy: &[f64; 4],
    ctrl: &ZeroRingControllerParams,
) -> ([f64; 4], f64) {
    let mut active_idx = [0usize; 4];
    let mut n_act = 0usize;
    for i in 0..4 {
        if active_mask[i] {
            active_idx[n_act] = i;
            n_act += 1;
        }
    }
    let mut fx_alloc = [0.0; 4];
    if n_act == 0 {
        return (fx_alloc, 0.0);
    }

    let mut mz_avail = 0.0;
    let mut a_m = [0.0; 4];
    let mut lims = [0.0; 4];
    let mut inv_lim_sq = [0.0; 4];

    for k in 0..n_act {
        let idx = active_idx[k];
        mz_avail += wy[idx].abs() * fx_lim[idx];
        a_m[k] = -wy[idx];
        lims[k] = fx_lim[idx].max(0.0);
        let denom = lims[k].max(25.0);
        inv_lim_sq[k] = ctrl.w_balance / (denom * denom);
    }

    let mut h = [[0.0; 4]; 4];
    let mut g = [0.0; 4];
    let mut diag = [0.0; 4];
    for r in 0..n_act {
        g[r] = ctrl.w_mz * mz_cmd * a_m[r] + ctrl.w_fx * fx_cmd;
        for c in 0..n_act {
            h[r][c] = ctrl.w_mz * a_m[r] * a_m[c] + ctrl.w_fx;
            if r == c {
                h[r][c] += inv_lim_sq[r];
            }
        }
        diag[r] = h[r][r].max(1e-12);
    }

    let mut x = [0.0; 4];
    for _ in 0..25 {
        for k in 0..n_act {
            let mut dot = 0.0;
            for c in 0..n_act {
                dot += h[k][c] * x[c];
            }
            let r_k = g[k] - dot + diag[k] * x[k];
            x[k] = (r_k / diag[k]).clamp(-lims[k], lims[k]);
        }
    }

    for k in 0..n_act {
        fx_alloc[active_idx[k]] = x[k];
    }
    (fx_alloc, mz_avail)
}

pub fn simulate_vehicle(cfg: &ScenarioConfig) -> SimulationResult {
    if let Err(msg) = cfg.validate() {
        panic!("Invalid ScenarioConfig: {msg}");
    }
    let vp = &cfg.vehicle;
    let dp = &cfg.driver;
    let cp = &cfg.controller;
    let (wx, wy) = vp.wheel_positions();

    let dt = cfg.dt;
    let n_steps = (cfg.duration / dt).round() as usize + 1;
    let dt_sub = dt / (cfg.n_substeps as f64);

    let v0 = cfg.v0_kph / 3.6;
    let mut state: [f64; 10] = [
        v0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        v0 / vp.rw,
        v0 / vp.rw,
        v0 / vp.rw,
        v0 / vp.rw,
    ];

    let (fx_a0, fy_a0, _mz_a0, f_down0) =
        compute_aero_forces(v0, 0.0, 0.0, cfg.crosswind_base_mps, vp);
    let fz0 = compute_normal_loads(0.0, 0.0, f_down0, vp);
    let c_alpha_front =
        2.0 * (cfg.mu * 0.5 * (fz0[0] + fz0[1]) * vp.pacejka_b * vp.pacejka_c / vp.alpha_peak);
    let delta_trim = (-fy_a0 / (c_alpha_front * 2.0).max(1.0e4)).clamp(-0.04, 0.04);

    let delay_steps = ((dp.reaction_delay / dt).round() as usize).max(1);
    let mut y_hist = vec![0.0; delay_steps];
    let mut psi_hist = vec![0.0; delay_steps];
    let mut r_hist = vec![0.0; delay_steps];
    let mut hist_idx = 0usize;

    let mut delta_driver = delta_trim;
    let mut delta_actual = delta_trim;
    let init_t = ((-fx_a0 + vp.c_roll * vp.mass * GRAVITY) * vp.rw / 4.0).max(0.0);
    let mut t_motor_act = [init_t; 4];
    let mut ax_filt = 0.0;
    let mut ay_filt = 0.0;
    let mut r_prev = 0.0;
    let mut mz_dob_est = 0.0;
    let mut sat_timer = 0.0;
    let mut boundary_alarm_triggered = false;
    let mut boundary_alarm_time: Option<f64> = None;
    let mut active_state = STATE_NOMINAL;

    let mut t_out = Vec::with_capacity(n_steps);
    let mut vx_out = Vec::with_capacity(n_steps);
    let mut vy_out = Vec::with_capacity(n_steps);
    let mut r_out = Vec::with_capacity(n_steps);
    let mut x_out = Vec::with_capacity(n_steps);
    let mut y_out = Vec::with_capacity(n_steps);
    let mut psi_out = Vec::with_capacity(n_steps);
    let mut beta_out = Vec::with_capacity(n_steps);
    let mut delta_out = Vec::with_capacity(n_steps);
    let mut omega_out = Vec::with_capacity(n_steps);
    let mut fz_out = Vec::with_capacity(n_steps);
    let mut fx_tire_out = Vec::with_capacity(n_steps);
    let mut fy_tire_out = Vec::with_capacity(n_steps);
    let mut t_motor_out = Vec::with_capacity(n_steps);
    let mut kappa_out = Vec::with_capacity(n_steps);
    let mut alpha_out = Vec::with_capacity(n_steps);
    let mut rho_out = Vec::with_capacity(n_steps);
    let mut res_margin_out = Vec::with_capacity(n_steps);
    let mut mz_cmd_out = Vec::with_capacity(n_steps);
    let mut mz_avail_out = Vec::with_capacity(n_steps);
    let mut mz_deficit_out = Vec::with_capacity(n_steps);
    let mut wind_y_out = Vec::with_capacity(n_steps);
    let mut v_lyap_out = Vec::with_capacity(n_steps);
    let mut state_labels = Vec::with_capacity(n_steps);
    let mut early_decel_out = Vec::with_capacity(n_steps);

    let derivatives = |s_vec: &[f64; 10],
                       t_now: f64,
                       delta_now: f64,
                       t_mot_now: &[f64; 4],
                       fz_now: &[f64; 4],
                       wind_now: f64|
     -> ([f64; 10], f64, f64) {
        let vx_s = s_vec[0];
        let vy_s = s_vec[1];
        let r_s = s_vec[2];
        let psi_s = s_vec[5];
        let omega_s = [s_vec[6], s_vec[7], s_vec[8], s_vec[9]];

        let fault_prog = if t_now >= cfg.fault_time {
            1.0 - (-(t_now - cfg.fault_time) / cfg.fault_burst_tau.max(1e-4)).exp()
        } else {
            0.0
        };

        let (fx_t, _fy_t, fx_b, fy_b, _kap, _alp) = compute_tire_forces(
            vx_s, vy_s, r_s, delta_now, &omega_s, fz_now, cfg.mu, fault_prog, cfg,
        );
        let (fx_a, fy_a, mz_a, _) = compute_aero_forces(vx_s, vy_s, psi_s, wind_now, vp);

        let tanh_vx = (vx_s / 1.0).tanh();
        let mut fx_sum = fx_a;
        let mut fy_sum = fy_a;
        let mut mz_sum = mz_a;
        for j in 0..4 {
            let f_roll = vp.c_roll * fz_now[j] * tanh_vx;
            fx_sum += fx_b[j] - f_roll;
            fy_sum += fy_b[j];
            mz_sum += wx[j] * fy_b[j] - wy[j] * fx_b[j];
        }

        let ax_body = fx_sum / vp.mass;
        let ay_body = fy_sum / vp.mass;

        let dvx = ax_body + r_s * vy_s;
        let dvy = ay_body - r_s * vx_s;
        let dr = mz_sum / vp.iz;
        let d_x = vx_s * psi_s.cos() - vy_s * psi_s.sin();
        let d_y = vx_s * psi_s.sin() + vy_s * psi_s.cos();
        let dpsi = r_s;

        let mut t_eff = *t_mot_now;
        if t_now >= cfg.fault_time {
            t_eff[cfg.fault_wheel] = 0.0;
        }
        let b_wheel = 0.12;
        let mut domega = [0.0; 4];
        for j in 0..4 {
            domega[j] = (t_eff[j] - vp.rw * fx_t[j] - b_wheel * omega_s[j]) / vp.jw;
        }
        if t_now >= cfg.fault_time {
            let fw = cfg.fault_wheel;
            let sign_w = if omega_s[fw] > 0.0 {
                1.0
            } else if omega_s[fw] < 0.0 {
                -1.0
            } else {
                0.0
            };
            domega[fw] = (-vp.rw * fx_t[fw].abs() * sign_w - 2.5 * omega_s[fw]) / vp.jw;
        }

        (
            [
                dvx, dvy, dr, d_x, d_y, dpsi, domega[0], domega[1], domega[2], domega[3],
            ],
            ax_body,
            ay_body,
        )
    };

    let t_step = if n_steps > 1 {
        cfg.duration / ((n_steps - 1) as f64)
    } else {
        0.0
    };
    for i in 0..n_steps {
        let t_now = if i + 1 == n_steps && n_steps > 1 {
            cfg.duration
        } else {
            (i as f64) * t_step
        };
        let vx = state[0];
        let vy = state[1];
        let r = state[2];
        let x_p = state[3];
        let y_p = state[4];
        let psi = state[5];
        let omega = [state[6], state[7], state[8], state[9]];
        let wind_now = crosswind_profile(t_now, cfg);

        let fault_occurred = t_now >= cfg.fault_time;
        let fault_detected = t_now >= (cfg.fault_time + cp.fault_detect_delay);
        let fault_prog = if fault_occurred {
            1.0 - (-(t_now - cfg.fault_time) / cfg.fault_burst_tau.max(1e-4)).exp()
        } else {
            0.0
        };

        let (fx_a, _fy_a, _mz_a, f_down) = compute_aero_forces(vx, vy, psi, wind_now, vp);
        let fz = compute_normal_loads(ax_filt, ay_filt, f_down, vp);

        let (fx_t, fy_t, fx_b, _fy_b, kap, alp) = compute_tire_forces(
            vx,
            vy,
            r,
            delta_actual,
            &omega,
            &fz,
            cfg.mu,
            fault_prog,
            cfg,
        );

        let mut rho = [0.0; 4];
        for j in 0..4 {
            let f_lim_phys = (cfg.mu * fz[j]).max(1.0);
            rho[j] = fx_t[j].hypot(fy_t[j]) / f_lim_phys;
        }

        let mut active_mask = [true; 4];
        if fault_detected {
            active_mask[cfg.fault_wheel] = false;
        }

        let mut sum_margin = 0.0;
        let mut n_act_cnt = 0usize;
        let mut peak_healthy_rho = 0.0f64;
        let mut n_sat = 0usize;
        for j in 0..4 {
            if active_mask[j] {
                sum_margin += (1.0 - rho[j]).max(0.0);
                n_act_cnt += 1;
                if rho[j] > peak_healthy_rho {
                    peak_healthy_rho = rho[j];
                }
                if rho[j] >= cp.sat_rho_thresh {
                    n_sat += 1;
                }
            }
        }
        let res_margin = if n_act_cnt > 0 {
            sum_margin / (n_act_cnt as f64)
        } else {
            0.0
        };

        // Human driver delayed feedback
        let y_del = y_hist[hist_idx];
        let psi_del = psi_hist[hist_idx];
        let r_del = r_hist[hist_idx];
        y_hist[hist_idx] = y_p;
        psi_hist[hist_idx] = psi;
        r_hist[hist_idx] = r;
        hist_idx = (hist_idx + 1) % delay_steps;

        let delta_cmd_driver =
            (delta_trim - dp.kp_y * y_del - dp.kp_psi * psi_del - dp.kd_r * r_del)
                .clamp(-dp.max_steer, dp.max_steer);
        let max_step = dp.max_steer_rate * dt;
        delta_driver += (delta_cmd_driver - delta_driver).clamp(-max_step, max_step);

        let delta_kick = if fault_occurred {
            let dt_f = t_now - cfg.fault_time;
            cfg.fault_steer_kick_rad
                * (1.0 - (-dt_f / 0.02).exp())
                * (-dt_f / cfg.fault_steer_kick_decay.max(1e-3)).exp()
        } else {
            0.0
        };
        let delta_target = (delta_driver + delta_kick).clamp(-dp.max_steer, dp.max_steer);
        delta_actual += (delta_target - delta_actual) * (dt / dp.tau_steer.max(dt));

        let beta = vy.atan2(vx.max(1.0));
        let ydot_global = vx * psi.sin() + vy * psi.cos();
        let fz_sum = fz[0] + fz[1] + fz[2] + fz[3];
        let f_cruise_eq = -fx_a + vp.c_roll * fz_sum;

        let mut mz_cmd = 0.0;
        let mz_avail;
        let mut mz_deficit = 0.0;
        let mut t_mot_cmd = [0.0; 4];

        if cp.enabled {
            let r_dot_est = (r - r_prev) / dt;
            let mut act_mz = 0.0;
            for j in 0..4 {
                if active_mask[j] {
                    act_mz += -wy[j] * fx_b[j];
                }
            }
            let mz_ext_inst = vp.iz * r_dot_est - act_mz;
            mz_dob_est += (mz_ext_inst - mz_dob_est) * (dt / cp.tau_dob.max(dt));

            if fault_detected && active_state == STATE_NOMINAL {
                active_state = STATE_FAULT_ISOLATED_3WD;
            }

            if boundary_alarm_triggered {
                let mz_fb = -cp.k_r * r - 0.5 * cp.k_psi * psi - cp.k_beta * beta;
                mz_cmd = (mz_fb - 0.50 * mz_dob_est).clamp(-cp.mz_cmd_max, cp.mz_cmd_max);
            } else if fault_detected || r.abs() > 0.002 || y_p.abs() > 0.02 {
                let y_err_sat = y_p.clamp(-2.0, 2.0);
                let mz_fb = -cp.k_r * r
                    - cp.k_psi * psi
                    - cp.k_beta * beta
                    - cp.k_y * y_err_sat
                    - cp.k_ydot * ydot_global;
                mz_cmd = (mz_fb - 0.65 * mz_dob_est).clamp(-cp.mz_cmd_max, cp.mz_cmd_max);
            } else {
                mz_cmd = 0.0;
            }

            let fx_cmd = if boundary_alarm_triggered {
                let ax_req = -cp.early_decel_mu_frac * cfg.mu * GRAVITY;
                vp.mass * ax_req - fx_a
            } else if !fault_detected {
                f_cruise_eq
            } else {
                0.0
            };

            let mut fx_lim = [0.0; 4];
            let max_fx_mot = vp.t_motor_max / vp.rw;
            for j in 0..4 {
                let budget_sq = (cp.alloc_margin * cfg.mu * fz[j]).powi(2) - fy_t[j] * fy_t[j];
                fx_lim[j] = budget_sq.max(0.0).sqrt().min(max_fx_mot);
            }
            if fault_detected {
                fx_lim[cfg.fault_wheel] = 0.0;
            }

            let (fx_alloc, avail) =
                allocate_three_wheel_torques(mz_cmd, fx_cmd, &fx_lim, &active_mask, &wy, cp);
            mz_avail = avail;
            mz_deficit = (mz_cmd.abs() - mz_avail).max(0.0);

            let k_lim = cp.slip_guard_start * vp.kappa_peak;
            for w_idx in 0..4 {
                if !active_mask[w_idx] {
                    t_mot_cmd[w_idx] = 0.0;
                    continue;
                }
                let mut t_raw = vp.rw * fx_alloc[w_idx];
                if kap[w_idx] > k_lim {
                    t_raw -= cp.slip_guard_gain * (kap[w_idx] - k_lim);
                } else if kap[w_idx] < -k_lim {
                    t_raw += cp.slip_guard_gain * (-k_lim - kap[w_idx]);
                }
                t_mot_cmd[w_idx] = t_raw.clamp(-vp.t_motor_max, vp.t_motor_max);
            }

            let is_saturated_now = (peak_healthy_rho >= cp.sat_rho_thresh
                && res_margin <= cp.sat_margin_thresh)
                || (n_sat >= 2 && mz_deficit >= cp.sat_deficit_thresh)
                || (mz_deficit >= 2.0 * cp.sat_deficit_thresh && peak_healthy_rho >= 0.88);
            if is_saturated_now {
                sat_timer += dt;
            } else {
                sat_timer = (sat_timer - 0.5 * dt).max(0.0);
            }

            if !boundary_alarm_triggered && sat_timer >= cp.sat_hold_time {
                boundary_alarm_triggered = true;
                boundary_alarm_time = Some(t_now);
                active_state = STATE_FRICTION_CIRCLE_SATURATED;
            }
        } else {
            if !fault_occurred {
                let c_t = (f_cruise_eq * vp.rw / 4.0).clamp(-vp.t_motor_max, vp.t_motor_max);
                t_mot_cmd = [c_t; 4];
            } else {
                t_mot_cmd = [0.0; 4];
            }
            let mut avail = 0.0;
            for j in 0..4 {
                if active_mask[j] {
                    avail += wy[j].abs()
                        * ((cfg.mu * fz[j]).powi(2) - fy_t[j] * fy_t[j])
                            .max(0.0)
                            .sqrt();
                }
            }
            mz_avail = avail;
        }

        let mut t_logged = t_motor_act;
        if fault_occurred {
            t_logged[cfg.fault_wheel] = 0.0;
        }
        let v_lyap = 0.5
            * (vp.mass * (ydot_global * ydot_global + (1.4 * y_p) * (1.4 * y_p))
                + vp.iz * r * r);

        t_out.push(t_now);
        vx_out.push(vx);
        vy_out.push(vy);
        r_out.push(r);
        x_out.push(x_p);
        y_out.push(y_p);
        psi_out.push(psi);
        beta_out.push(beta);
        delta_out.push(delta_actual);
        omega_out.push(omega);
        fz_out.push(fz);
        fx_tire_out.push(fx_t);
        fy_tire_out.push(fy_t);
        t_motor_out.push(t_logged);
        kappa_out.push(kap);
        alpha_out.push(alp);
        rho_out.push(rho);
        res_margin_out.push(res_margin);
        mz_cmd_out.push(mz_cmd);
        mz_avail_out.push(mz_avail);
        mz_deficit_out.push(mz_deficit);
        wind_y_out.push(wind_now);
        v_lyap_out.push(v_lyap);
        state_labels.push(active_state.to_string());
        early_decel_out.push(boundary_alarm_triggered);

        r_prev = r;

        if i + 1 < n_steps {
            let alpha_m = dt / vp.tau_motor.max(dt);
            for j in 0..4 {
                t_motor_act[j] += (t_mot_cmd[j] - t_motor_act[j]) * alpha_m;
            }
            if fault_occurred {
                t_motor_act[cfg.fault_wheel] = 0.0;
            }

            let mut s_cur = state;
            let mut ax_step = ax_filt;
            let mut ay_step = ay_filt;
            for sub in 0..cfg.n_substeps {
                let t_s = t_now + (sub as f64) * dt_sub;
                let (k1, ax1, ay1) =
                    derivatives(&s_cur, t_s, delta_actual, &t_motor_act, &fz, wind_now);
                let mut s2 = [0.0; 10];
                for m in 0..10 {
                    s2[m] = s_cur[m] + 0.5 * dt_sub * k1[m];
                }
                let (k2, _, _) = derivatives(
                    &s2,
                    t_s + 0.5 * dt_sub,
                    delta_actual,
                    &t_motor_act,
                    &fz,
                    wind_now,
                );
                let mut s3 = [0.0; 10];
                for m in 0..10 {
                    s3[m] = s_cur[m] + 0.5 * dt_sub * k2[m];
                }
                let (k3, _, _) = derivatives(
                    &s3,
                    t_s + 0.5 * dt_sub,
                    delta_actual,
                    &t_motor_act,
                    &fz,
                    wind_now,
                );
                let mut s4 = [0.0; 10];
                for m in 0..10 {
                    s4[m] = s_cur[m] + dt_sub * k3[m];
                }
                let (k4, _, _) = derivatives(
                    &s4,
                    t_s + dt_sub,
                    delta_actual,
                    &t_motor_act,
                    &fz,
                    wind_now,
                );
                for m in 0..10 {
                    s_cur[m] += (dt_sub / 6.0) * (k1[m] + 2.0 * k2[m] + 2.0 * k3[m] + k4[m]);
                }
                s_cur[0] = s_cur[0].max(0.5);
                for m in 6..10 {
                    s_cur[m] = s_cur[m].max(0.0);
                }
                ax_step = ax1;
                ay_step = ay1;
            }
            state = s_cur;
            let alpha_lt = dt / vp.tau_load_transfer.max(dt);
            ax_filt += alpha_lt * (ax_step - ax_filt);
            ay_filt += alpha_lt * (ay_step - ay_filt);
        }
    }

    // Post-fault summary metrics matching vehicle_dynamics.py lines 791-806
    let mut healthy_cols = [0usize; 3];
    let mut hc = 0usize;
    for j in 0..4 {
        if j != cfg.fault_wheel {
            healthy_cols[hc] = j;
            hc += 1;
        }
    }

    let mut max_abs_y = 0.0f64;
    let mut max_abs_yaw_rate = 0.0f64;
    let mut max_abs_beta = 0.0f64;
    let mut max_healthy_rho = 0.0f64;
    let mut min_residual_margin = f64::INFINITY;
    let mut max_friction_violation = f64::NEG_INFINITY;

    for i in 0..n_steps {
        max_abs_y = max_abs_y.max(y_out[i].abs());
        max_abs_yaw_rate = max_abs_yaw_rate.max(r_out[i].abs());
        max_abs_beta = max_abs_beta.max(beta_out[i].abs());

        for j in 0..4 {
            let excess = fx_tire_out[i][j].hypot(fy_tire_out[i][j]) - cfg.mu * fz_out[i][j];
            if excess > max_friction_violation {
                max_friction_violation = excess;
            }
        }

        if t_out[i] >= cfg.fault_time {
            let mut mean_m = 0.0;
            for &j in &healthy_cols {
                if rho_out[i][j] > max_healthy_rho {
                    max_healthy_rho = rho_out[i][j];
                }
                mean_m += 1.0 - rho_out[i][j];
            }
            mean_m /= 3.0;
            res_margin_out[i] = mean_m;
            if mean_m < min_residual_margin {
                min_residual_margin = mean_m;
            }
        }
    }
    if !min_residual_margin.is_finite() {
        min_residual_margin = 1.0;
    }

    let final_abs_y = y_out.last().copied().unwrap_or(0.0).abs();
    let max_abs_beta_deg = max_abs_beta.to_degrees();
    let lane_departed = max_abs_y > cfg.lane_half_width;
    let final_speed_kph = vx_out.last().copied().unwrap_or(0.0) * 3.6;

    let boundary_alarm_label = if boundary_alarm_triggered {
        STATE_FRICTION_CIRCLE_SATURATED.to_string()
    } else if cp.enabled {
        STATE_FAULT_ISOLATED_3WD.to_string()
    } else {
        STATE_NO_ZERO_RING_BASELINE.to_string()
    };

    SimulationResult {
        scenario_name: cfg.name.clone(),
        t: t_out,
        vx: vx_out,
        vy: vy_out,
        r: r_out,
        x_pos: x_out,
        y_pos: y_out,
        psi: psi_out,
        beta: beta_out,
        delta: delta_out,
        omega: omega_out,
        fz: fz_out,
        fx_tire: fx_tire_out,
        fy_tire: fy_tire_out,
        t_motor: t_motor_out,
        kappa: kappa_out,
        alpha: alpha_out,
        rho: rho_out,
        residual_margin: res_margin_out,
        mz_cmd: mz_cmd_out,
        mz_avail: mz_avail_out,
        mz_deficit: mz_deficit_out,
        wind_y: wind_y_out,
        v_lyap: v_lyap_out,
        boundary_state: state_labels,
        early_decel_active: early_decel_out,
        max_abs_y,
        final_abs_y,
        max_abs_yaw_rate,
        max_abs_beta_deg,
        lane_departed,
        max_healthy_rho,
        min_residual_margin,
        max_friction_violation,
        boundary_alarm_triggered,
        boundary_alarm_time,
        boundary_alarm_label,
        final_speed_kph,
    }
}
