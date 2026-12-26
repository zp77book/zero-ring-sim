//! Volume IV Cup #37 thin-wall paper cup 5-finger sEMG bionic hand impedance-control simulator.
//!
//! Bit-exact 1000 Hz port of `zero_ring_sim.cup37_control`, including exact SciPy-matched
//! IIR conditioning filters, 3-tap reference-electrode crosstalk canceller (180 μV pulse
//! rejected with < 8 ms fast-filter delay), and < 0.1 N admittance-impedance closed loop.

use crate::rng::NumpyPcg64;
use crate::vehicle::GRAVITY;

pub const FINGER_LOAD_SHARES: [f64; 5] = [1.00, 0.35, 0.30, 0.20, 0.15];
pub const MAX_CUP37_STEPS: usize = 5_000_000;
pub const MIN_CUP37_FS: f64 = 800.0;
pub const MAX_CUP37_FS: f64 = 100_000.0;

// Exact 1000 Hz SciPy filter coefficients (iirnotch & butter)
const NOTCH_50_B: [f64; 3] = [
    9.94791237659376937e-01,
    -1.89220537785854237e+00,
    9.94791237659376937e-01,
];
const NOTCH_50_A: [f64; 3] = [
    1.00000000000000000e+00,
    -1.89220537785854237e+00,
    9.89582475318753874e-01,
];
const BAND_20_400_B: [f64; 9] = [
    3.62768862350143773e-01,
    0.0,
    -1.45107544940057509e+00,
    0.0,
    2.17661317410086275e+00,
    0.0,
    -1.45107544940057509e+00,
    0.0,
    3.62768862350143773e-01,
];
const BAND_20_400_A: [f64; 9] = [
    1.00000000000000000e+00,
    -1.31842440130706207e+00,
    -1.27410049567451211e+00,
    1.42989847014990668e+00,
    1.35790052457702970e+00,
    -8.45549323644662953e-01,
    -6.52577231863755491e-01,
    1.72752107501607077e-01,
    1.31680715038691776e-01,
];
const LP_4_B: [f64; 3] = [
    1.55148423475699060e-04,
    3.10296846951398119e-04,
    1.55148423475699060e-04,
];
const LP_4_A: [f64; 3] = [
    1.00000000000000000e+00,
    -1.96446058020523240e+00,
    9.65081173899135281e-01,
];
const CARR_25_320_B: [f64; 9] = [
    1.58465398061235274e-01,
    0.0,
    -6.33861592244941097e-01,
    0.0,
    9.50792388367411645e-01,
    0.0,
    -6.33861592244941097e-01,
    0.0,
    1.58465398061235274e-01,
];
const CARR_25_320_A: [f64; 9] = [
    1.00000000000000000e+00,
    -2.56892787954629576e+00,
    2.04878962030627454e+00,
    -7.83380160305029771e-01,
    9.26376650354525322e-01,
    -7.24484787937998864e-01,
    3.64887802037710124e-02,
    3.94007928339784042e-02,
    2.76473526466660367e-02,
];
const REF_LP_1_2_B: [f64; 3] = [
    1.41367939777286003e-05,
    2.82735879554572007e-05,
    1.41367939777286003e-05,
];
const REF_LP_1_2_A: [f64; 3] = [
    1.00000000000000000e+00,
    -1.98933718117371638e+00,
    9.89393728349627244e-01,
];

#[derive(Clone, Debug)]
pub struct Cup37Parameters {
    pub duration: f64,
    pub fs: f64,
    pub seed: u64,
    pub cup_mass: f64,
    pub water_mass: f64,
    pub cup_height: f64,
    pub fill_ratio: f64,
    pub cup_radius: f64,
    pub mu_finger: f64,
    pub f_buckle: f64,
    pub delta_crit: f64,
    pub c_cup: f64,
    pub post_buckle_stiff_ratio: f64,
    pub t_contact_start: f64,
    pub t_ramp_end: f64,
    pub t_lift_start: f64,
    pub t_lift_end: f64,
    pub lift_height: f64,
    pub f_target: f64,
    pub tremor_amp_m: f64,
    pub tremor_f1_hz: f64,
    pub tremor_f2_hz: f64,
    pub jolt1_time: f64,
    pub jolt1_amp_m: f64,
    pub jolt2_time: f64,
    pub jolt2_amp_m: f64,
    pub wrist_sway_acc_amp: f64,
    pub sensor_noise_std: f64,
    pub tau_sensor: f64,
    pub tau_actuator: f64,
    pub max_finger_vel: f64,
    pub m_d: f64,
    pub b_d: f64,
    pub k_d: f64,
    pub kp_force: f64,
    pub ki_force: f64,
    pub kd_force: f64,
    pub slosh_zeta: f64,
    pub squeeze_level_gain: f64,
    pub wall_slosh_coupling: f64,
}

impl Default for Cup37Parameters {
    fn default() -> Self {
        Self {
            duration: 6.0,
            fs: 1000.0,
            seed: 77,
            cup_mass: 0.005,
            water_mass: 0.225,
            cup_height: 0.090,
            fill_ratio: 0.90,
            cup_radius: 0.036,
            mu_finger: 0.58,
            f_buckle: 2.78,
            delta_crit: 0.00255,
            c_cup: 12.0,
            post_buckle_stiff_ratio: 0.14,
            t_contact_start: 0.35,
            t_ramp_end: 1.15,
            t_lift_start: 1.30,
            t_lift_end: 2.40,
            lift_height: 0.14,
            f_target: 2.42,
            tremor_amp_m: 0.00024,
            tremor_f1_hz: 4.8,
            tremor_f2_hz: 7.3,
            jolt1_time: 3.20,
            jolt1_amp_m: 0.00032,
            jolt2_time: 4.65,
            jolt2_amp_m: -0.00028,
            wrist_sway_acc_amp: 0.11,
            sensor_noise_std: 0.004,
            tau_sensor: 0.002,
            tau_actuator: 0.004,
            max_finger_vel: 0.065,
            m_d: 0.008,
            b_d: 6.0,
            k_d: 3.5,
            kp_force: 1.50,
            ki_force: 90.0,
            kd_force: 0.002,
            slosh_zeta: 0.045,
            squeeze_level_gain: 1.35,
            wall_slosh_coupling: 0.45,
        }
    }
}

impl Cup37Parameters {
    #[inline]
    pub fn total_mass(&self) -> f64 {
        self.cup_mass + self.water_mass
    }
    #[inline]
    pub fn freeboard_m(&self) -> f64 {
        self.cup_height * (1.0 - self.fill_ratio)
    }
    #[inline]
    pub fn k1_shell(&self) -> f64 {
        1.5 * self.f_buckle / self.delta_crit
    }
    #[inline]
    pub fn k3_shell(&self) -> f64 {
        self.k1_shell() / (3.0 * self.delta_crit * self.delta_crit)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        let all_finite = [
            self.duration,
            self.fs,
            self.cup_mass,
            self.water_mass,
            self.cup_height,
            self.fill_ratio,
            self.cup_radius,
            self.mu_finger,
            self.f_buckle,
            self.delta_crit,
            self.c_cup,
            self.post_buckle_stiff_ratio,
            self.t_contact_start,
            self.t_ramp_end,
            self.t_lift_start,
            self.t_lift_end,
            self.lift_height,
            self.f_target,
            self.tremor_amp_m,
            self.tremor_f1_hz,
            self.tremor_f2_hz,
            self.jolt1_time,
            self.jolt1_amp_m,
            self.jolt2_time,
            self.jolt2_amp_m,
            self.wrist_sway_acc_amp,
            self.sensor_noise_std,
            self.tau_sensor,
            self.tau_actuator,
            self.max_finger_vel,
            self.m_d,
            self.b_d,
            self.k_d,
            self.kp_force,
            self.ki_force,
            self.kd_force,
            self.slosh_zeta,
            self.squeeze_level_gain,
            self.wall_slosh_coupling,
        ]
        .iter()
        .all(|v| v.is_finite());
        if !all_finite {
            return Err("Cup37Parameters contains non-finite value");
        }
        if self.fs <= MIN_CUP37_FS || self.fs > MAX_CUP37_FS {
            return Err("fs must be in (800.0, 100_000.0] Hz to satisfy 20-400 Hz sEMG Nyquist band");
        }
        if self.duration <= 0.0 {
            return Err("duration must be positive");
        }
        let steps_f = (self.duration * self.fs).round();
        if !steps_f.is_finite() || steps_f < 2.0 || steps_f > (MAX_CUP37_STEPS as f64) {
            return Err("duration * fs sample count out of valid range [2, 5_000_000]");
        }
        if self.cup_mass < 0.0
            || self.water_mass < 0.0
            || self.total_mass() <= 0.0
            || self.cup_height <= 0.0
            || !(0.0..=1.0).contains(&self.fill_ratio)
            || self.cup_radius <= 0.0
            || self.mu_finger <= 0.0
            || self.f_buckle <= 0.0
            || self.delta_crit <= 0.0
            || self.c_cup < 0.0
            || self.post_buckle_stiff_ratio < 0.0
        {
            return Err("Cup37Parameters cup geometry, mass, or buckling bounds violated");
        }
        if self.t_contact_start < 0.0
            || self.t_ramp_end <= self.t_contact_start
            || self.t_lift_start < 0.0
            || self.t_lift_start >= self.duration
            || self.t_lift_end <= self.t_lift_start
        {
            return Err("Cup37Parameters timeline ordering violated");
        }
        if self.f_target <= 0.0
            || self.tremor_f1_hz < 0.0
            || self.tremor_f2_hz < 0.0
            || self.sensor_noise_std < 0.0
            || self.tau_sensor < 0.0
            || self.tau_actuator < 0.0
            || self.max_finger_vel < 0.0
            || self.m_d <= 0.0
            || self.b_d < 0.0
            || self.k_d < 0.0
            || self.slosh_zeta < 0.0
            || self.squeeze_level_gain < 0.0
        {
            return Err("Cup37Parameters controller, sensor, or slosh parameters out of bounds");
        }
        Ok(())
    }

    pub fn sample_count(&self) -> Result<usize, &'static str> {
        self.validate()?;
        Ok((self.duration * self.fs).round() as usize + 1)
    }
}

pub fn validate_cup37_override(
    p: &Cup37Parameters,
    semg_uv: Option<&[f64]>,
) -> Result<usize, &'static str> {
    let n = p.sample_count()?;
    if let Some(ov) = semg_uv {
        if ov.len() != n || ov.iter().any(|v| !v.is_finite()) {
            return Err("Expected one finite sEMG sample in microvolts per time step");
        }
    }
    Ok(n)
}

pub fn validate_cup37_probe(p: &Cup37Parameters, pulse_uv: f64) -> Result<(), &'static str> {
    p.validate()?;
    if !pulse_uv.is_finite() || pulse_uv <= 0.0 || !(p.jolt1_time > 0.0 && p.jolt1_time < p.duration) {
        return Err("Use a finite positive pulse and an in-window shoulder jolt");
    }
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Cup37SignalProbe {
    pub t: Vec<f64>,
    pub baseline_uv: Vec<f64>,
    pub injected_uv: Vec<f64>,
    pub corrected_uv: Vec<f64>,
    pub fast_filter_delay_ms: f64,
    pub envelope_delay_ms: f64,
    pub injected_peak_uv: f64,
    pub residual_peak_uv: f64,
    pub attenuation_db: f64,
}

#[derive(Clone, Debug)]
pub struct Cup37Result {
    pub mode_name: String,
    pub closed_loop: bool,
    pub t: Vec<f64>,
    pub semg_raw: Vec<f64>,
    pub semg_env: Vec<f64>,
    pub f_ref: Vec<f64>,
    pub f_contact: Vec<f64>,
    pub f_meas: Vec<f64>,
    pub f_fingers: Vec<[f64; 5]>,
    pub f_slip_min: Vec<f64>,
    pub f_buckle_limit: Vec<f64>,
    pub delta_wall_mm: Vec<f64>,
    pub arm_disturbance_mm: Vec<f64>,
    pub lift_z_m: Vec<f64>,
    pub lift_az_mps2: Vec<f64>,
    pub water_rise_mm: Vec<f64>,
    pub slosh_mm: Vec<f64>,
    pub freeboard_mm: f64,
    pub steady_force_mean: f64,
    pub steady_force_p2p: f64,
    pub steady_force_max_err: f64,
    pub steady_force_rms_err: f64,
    pub max_contact_force: f64,
    pub min_hold_force: f64,
    pub min_margin_to_buckle: f64,
    pub min_margin_to_slip: f64,
    pub steady_indentation_mm: f64,
    pub max_indentation_mm: f64,
    pub max_water_rise_mm: f64,
    pub buckled: bool,
    pub slipped: bool,
    pub spilled: bool,
}

/// Direct-Form-II-Transposed causal filter matching `scipy.signal.lfilter(b, a, x)`.
pub fn lfilter(b: &[f64], a: &[f64], x: &[f64]) -> Vec<f64> {
    let n_ord = b.len().max(a.len());
    let mut b_pad = vec![0.0; n_ord];
    let mut a_pad = vec![0.0; n_ord];
    let a0 = a[0];
    for i in 0..b.len() {
        b_pad[i] = b[i] / a0;
    }
    for i in 0..a.len() {
        a_pad[i] = a[i] / a0;
    }

    let mut z = vec![0.0; n_ord];
    let mut y = Vec::with_capacity(x.len());
    for &xi in x {
        let yi = b_pad[0] * xi + z[0];
        for k in 0..(n_ord - 1) {
            z[k] = b_pad[k + 1] * xi - a_pad[k + 1] * yi + z[k + 1];
        }
        y.push(yi);
    }
    y
}

#[inline]
fn c_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

#[inline]
fn c_div(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    let den = b.0 * b.0 + b.1 * b.1;
    ((a.0 * b.0 + a.1 * b.1) / den, (a.1 * b.0 - a.0 * b.1) / den)
}

#[inline]
fn c_sqrt(z: (f64, f64)) -> (f64, f64) {
    let r = z.0.hypot(z.1);
    if r == 0.0 {
        return (0.0, 0.0);
    }
    let re = (0.5 * (r + z.0)).max(0.0).sqrt();
    let im_mag = (0.5 * (r - z.0)).max(0.0).sqrt();
    (re, if z.1 >= 0.0 { im_mag } else { -im_mag })
}

fn notch_50_coeffs(fs: f64) -> ([f64; 3], [f64; 3]) {
    if (fs - 1000.0).abs() == 0.0 {
        return (NOTCH_50_B, NOTCH_50_A);
    }
    let w0 = 2.0 * core::f64::consts::PI * (50.0 / fs);
    let bw = w0 / 30.0;
    let beta = (0.5 * bw).tan();
    let g = 1.0 / (1.0 + beta);
    let c = w0.cos();
    ([g, -2.0 * g * c, g], [1.0, -2.0 * g * c, 2.0 * g - 1.0])
}

fn butter2_lp_coeffs(fc: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    if (fs - 1000.0).abs() == 0.0 {
        if (fc - 4.0).abs() == 0.0 {
            return (LP_4_B, LP_4_A);
        }
        if (fc - 1.2).abs() == 0.0 {
            return (REF_LP_1_2_B, REF_LP_1_2_A);
        }
    }
    let k = (core::f64::consts::PI * fc / fs).tan();
    let kk = k * k;
    let rt2 = core::f64::consts::SQRT_2;
    let norm = 1.0 + rt2 * k + kk;
    (
        [kk / norm, 2.0 * kk / norm, kk / norm],
        [
            1.0,
            2.0 * (kk - 1.0) / norm,
            (1.0 - rt2 * k + kk) / norm,
        ],
    )
}

fn butter4_bp_coeffs(f_lo: f64, f_hi: f64, fs: f64) -> ([f64; 9], [f64; 9]) {
    if (fs - 1000.0).abs() == 0.0 {
        if (f_lo - 20.0).abs() == 0.0 && (f_hi - 400.0).abs() == 0.0 {
            return (BAND_20_400_B, BAND_20_400_A);
        }
        if (f_lo - 25.0).abs() == 0.0 && (f_hi - 320.0).abs() == 0.0 {
            return (CARR_25_320_B, CARR_25_320_A);
        }
    }
    let u_lo = 4.0 * (core::f64::consts::PI * f_lo / fs).tan();
    let u_hi = 4.0 * (core::f64::consts::PI * f_hi / fs).tan();
    let bw = u_hi - u_lo;
    let w0_sq = u_lo * u_hi;

    let mut poles_bp = [(0.0, 0.0); 8];
    for k in 0..4 {
        let ang = core::f64::consts::PI * ((2 * k + 5) as f64) / 8.0;
        let half = (0.5 * bw * ang.cos(), 0.5 * bw * ang.sin());
        let h_sq = c_mul(half, half);
        let root = c_sqrt((h_sq.0 - w0_sq, h_sq.1));
        poles_bp[2 * k] = (half.0 + root.0, half.1 + root.1);
        poles_bp[2 * k + 1] = (half.0 - root.0, half.1 - root.1);
    }

    let mut denom_prod = (1.0, 0.0);
    let mut z_poles = [(0.0, 0.0); 8];
    for (idx, &p) in poles_bp.iter().enumerate() {
        let four_minus_p = (4.0 - p.0, -p.1);
        let four_plus_p = (4.0 + p.0, p.1);
        denom_prod = c_mul(denom_prod, four_minus_p);
        z_poles[idx] = c_div(four_plus_p, four_minus_p);
    }
    let gain = c_div(((4.0 * bw).powi(4), 0.0), denom_prod).0;
    let b = [
        gain,
        0.0,
        -4.0 * gain,
        0.0,
        6.0 * gain,
        0.0,
        -4.0 * gain,
        0.0,
        gain,
    ];

    let mut poly = [(0.0, 0.0); 9];
    poly[0] = (1.0, 0.0);
    for (deg, &zp) in z_poles.iter().enumerate() {
        for j in (1..=(deg + 1)).rev() {
            let prod = c_mul(poly[j - 1], zp);
            poly[j] = (poly[j].0 - prod.0, poly[j].1 - prod.1);
        }
    }
    let mut a = [0.0; 9];
    for i in 0..9 {
        a[i] = poly[i].0;
    }
    (b, a)
}

fn fast_filter(samples: &[f64], fs: f64) -> Vec<f64> {
    let (nb, na) = notch_50_coeffs(fs);
    let (bb, ba) = butter4_bp_coeffs(20.0, 400.0, fs);
    let n1 = lfilter(&nb, &na, samples);
    lfilter(&bb, &ba, &n1)
}

fn envelope(samples: &[f64], fs: f64) -> Vec<f64> {
    let ff = fast_filter(samples, fs);
    let scale = (2.0 / core::f64::consts::PI).sqrt();
    let rect: Vec<f64> = ff.into_iter().map(|v| v.abs() / scale).collect();
    let (lpb, lpa) = butter2_lp_coeffs(4.0, fs);
    lfilter(&lpb, &lpa, &rect)
        .into_iter()
        .map(|v| v.max(0.0))
        .collect()
}

fn generate_and_filter_semg(
    t: &[f64],
    p: &Cup37Parameters,
    rng: &mut NumpyPcg64,
    override_uv: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = t.len();
    let mut intent_true = vec![0.0; n];
    for i in 0..n {
        let ti = t[i];
        if ti >= p.t_contact_start && ti < p.t_ramp_end {
            let s = (ti - p.t_contact_start) / (p.t_ramp_end - p.t_contact_start);
            intent_true[i] = 10.0 * s.powi(3) - 15.0 * s.powi(4) + 6.0 * s.powi(5);
        } else if ti >= p.t_ramp_end {
            intent_true[i] = 1.0;
        }
        if ti >= p.t_lift_start && ti <= p.t_lift_end {
            let s_l = (ti - p.t_lift_start) / (p.t_lift_end - p.t_lift_start);
            intent_true[i] += 0.04 * (core::f64::consts::PI * s_l).sin();
        }
    }

    let mut white = Vec::with_capacity(n);
    for _ in 0..n {
        white.push(rng.standard_normal());
    }
    let (cb, ca) = butter4_bp_coeffs(25.0, 320.0, p.fs);
    let mut carrier = lfilter(&cb, &ca, &white);
    let mean_c: f64 = carrier.iter().sum::<f64>() / (n as f64);
    let var_c: f64 = carrier
        .iter()
        .map(|v| (v - mean_c) * (v - mean_c))
        .sum::<f64>()
        / (n as f64);
    let std_c = var_c.sqrt().max(1e-6);
    for c in &mut carrier {
        *c /= std_c;
    }

    let mut semg_raw = Vec::with_capacity(n);
    for i in 0..n {
        let ti = t[i];
        let hum = 0.22 * (2.0 * core::f64::consts::PI * 50.0 * ti + 0.4).sin();
        let bnoise = rng.normal(0.0, 0.045);
        let z1 = (ti - p.jolt1_time) / 0.06;
        let z2 = (ti - p.jolt2_time) / 0.06;
        let motion = 0.16 * (-0.5 * z1 * z1).exp() * (2.0 * core::f64::consts::PI * 6.0 * ti).sin()
            - 0.14 * (-0.5 * z2 * z2).exp() * (2.0 * core::f64::consts::PI * 7.0 * ti).sin();
        semg_raw.push(intent_true[i] * carrier[i] + hum + bnoise + motion);
    }

    if let Some(ov) = override_uv {
        semg_raw = ov.iter().map(|&v| v / 1000.0).collect();
    }
    let semg_env = envelope(&semg_raw, p.fs);
    (intent_true, semg_raw, semg_env)
}

/// Solve 3x3 symmetric positive-definite linear system A x = b via Gaussian elimination with pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> [f64; 3] {
    for k in 0..3 {
        let mut piv = k;
        for r in (k + 1)..3 {
            if a[r][k].abs() > a[piv][k].abs() {
                piv = r;
            }
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let d = a[k][k];
        for r in (k + 1)..3 {
            let f = a[r][k] / d;
            for c in k..3 {
                a[r][c] -= f * a[k][c];
            }
            b[r] -= f * b[k];
        }
    }
    let mut x = [0.0; 3];
    for k in (0..3).rev() {
        let mut s = b[k];
        for c in (k + 1)..3 {
            s -= a[k][c] * x[c];
        }
        x[k] = s / a[k][k];
    }
    x
}

pub fn run_cup37_signal_probe(p: &Cup37Parameters, pulse_uv: f64) -> Cup37SignalProbe {
    if let Err(msg) = validate_cup37_probe(p, pulse_uv) {
        panic!("Invalid Cup37 probe parameters: {msg}");
    }
    let fs = p.fs;
    let n = (fs * p.duration).round() as usize + 1;
    let t_step = p.duration / ((n - 1) as f64);
    let mut t = Vec::with_capacity(n);
    for i in 0..n {
        t.push(if i + 1 == n { p.duration } else { (i as f64) * t_step });
    }

    let mut rng_base = NumpyPcg64::from_seed(p.seed);
    let (_, raw, _) = generate_and_filter_semg(&t, p, &mut rng_base, None);
    let baseline_uv: Vec<f64> = raw.iter().map(|&v| v * 1000.0).collect();

    // NumPy default_rng([p.seed, 37])
    let lo = (p.seed & 0xffff_ffff) as u32;
    let hi = (p.seed >> 32) as u32;
    let mut rng = if hi == 0 {
        NumpyPcg64::from_entropy(&[lo, 37u32])
    } else {
        NumpyPcg64::from_entropy(&[lo, hi, 37u32])
    };

    let path = [0.76, 0.22, 0.02];
    let n_cal = fs.round() as usize;
    let mut shoulder = Vec::with_capacity(n_cal);
    for _ in 0..n_cal {
        shoulder.push(rng.normal(0.0, 65.0));
    }
    let mut measured = Vec::with_capacity(n_cal);
    for &sh in &shoulder {
        measured.push(sh + rng.standard_normal());
    }
    let leak_clean = lfilter(&path, &[1.0], &shoulder);
    let mut leakage = Vec::with_capacity(n_cal);
    for &lc in &leak_clean {
        leakage.push(lc + rng.standard_normal());
    }

    // 3-tap causal least-squares: design row k = [measured[k+2], measured[k+1], measured[k]]
    let mut xtx = [[0.0; 3]; 3];
    let mut xty = [0.0; 3];
    for k in 0..(n_cal - 2) {
        let row = [measured[k + 2], measured[k + 1], measured[k]];
        let yv = leakage[k + 2];
        for r in 0..3 {
            xty[r] += row[r] * yv;
            for c in 0..3 {
                xtx[r][c] += row[r] * row[c];
            }
        }
    }
    let taps = solve_3x3(xtx, xty);

    let mut pulse: Vec<f64> = t
        .iter()
        .map(|&ti| {
            let z = (ti - p.jolt1_time) / 0.0015;
            (-0.5 * z * z).exp()
        })
        .collect();
    let inj0 = lfilter(&path, &[1.0], &pulse);
    let inj0_max = inj0.iter().copied().fold(0.0f64, f64::max);
    let scale = pulse_uv / inj0_max;
    for v in &mut pulse {
        *v *= scale;
    }
    let injected_uv = lfilter(&path, &[1.0], &pulse);
    let mut reference = Vec::with_capacity(n);
    for &pv in &pulse {
        reference.push(pv + rng.standard_normal());
    }
    let cancel = lfilter(&taps, &[1.0], &reference);
    let mut corrected_uv = Vec::with_capacity(n);
    let mut injected_peak_uv = 0.0f64;
    let mut residual_peak_uv = 0.0f64;
    for i in 0..n {
        let c = baseline_uv[i] + injected_uv[i] - cancel[i];
        corrected_uv.push(c);
        injected_peak_uv = injected_peak_uv.max(injected_uv[i].abs());
        residual_peak_uv = residual_peak_uv.max((c - baseline_uv[i]).abs());
    }

    // Fast-channel impulse energy centroid [ms]
    let n_imp = (3.0 * fs).round() as usize;
    let mut imp = vec![0.0; n_imp];
    imp[0] = 1.0;
    let ff_imp = fast_filter(&imp, fs);
    let mut num = 0.0;
    let mut den = 0.0;
    for (idx, &v) in ff_imp.iter().enumerate() {
        let e = v * v;
        num += (idx as f64) * e;
        den += e;
    }
    let fast_filter_delay_ms = (num / den.max(1e-30)) * 1000.0 / fs;

    // Group delay of 2nd-order 4 Hz Butterworth lowpass at DC (w = 0):
    // gd(0) = sum(k * b[k]) / sum(b) - sum(k * a[k]) / sum(a)
    let (lpb, lpa) = butter2_lp_coeffs(4.0, fs);
    let sb = lpb[0] + lpb[1] + lpb[2];
    let sa = lpa[0] + lpa[1] + lpa[2];
    let gd_samples = (lpb[1] + 2.0 * lpb[2]) / sb - (lpa[1] + 2.0 * lpa[2]) / sa;
    let envelope_delay_ms = gd_samples * 1000.0 / fs;
    let attenuation_db = 20.0 * (injected_peak_uv / residual_peak_uv.max(1e-12)).log10();

    Cup37SignalProbe {
        t,
        baseline_uv,
        injected_uv,
        corrected_uv,
        fast_filter_delay_ms,
        envelope_delay_ms,
        injected_peak_uv,
        residual_peak_uv,
        attenuation_db,
    }
}

#[inline]
fn cup_wall_force(delta: f64, ddelta_dt: f64, buckled: bool, p: &Cup37Parameters) -> f64 {
    if delta <= 0.0 {
        return 0.0;
    }
    if !buckled {
        let d_c = delta.min(p.delta_crit);
        let f_el = p.k1_shell() * d_c - p.k3_shell() * d_c * d_c * d_c;
        return (f_el + p.c_cup * ddelta_dt).max(0.0);
    }
    let k_post = p.post_buckle_stiff_ratio * p.k1_shell();
    let f_collapse = 0.55 * p.f_buckle + k_post * (delta - p.delta_crit).max(0.0);
    (f_collapse + 0.4 * p.c_cup * ddelta_dt).max(0.0)
}

pub fn simulate_cup37(
    closed_loop: bool,
    p: &Cup37Parameters,
    semg_uv: Option<&[f64]>,
) -> Cup37Result {
    let n = match validate_cup37_override(p, semg_uv) {
        Ok(cnt) => cnt,
        Err(msg) => panic!("Invalid Cup37 parameters: {msg}"),
    };
    let mut rng = NumpyPcg64::from_seed(p.seed);
    let dt = 1.0 / p.fs;
    let t_step = p.duration / ((n - 1) as f64);
    let mut t = Vec::with_capacity(n);
    for i in 0..n {
        t.push(if i + 1 == n { p.duration } else { (i as f64) * t_step });
    }

    let (_, semg_raw, semg_env) = generate_and_filter_semg(&t, p, &mut rng, semg_uv);

    // Lift kinematics + arm disturbance + wrist sway
    let t_lift_span = p.t_lift_end - p.t_lift_start;
    let mut lift_z = vec![0.0; n];
    let mut lift_az = vec![0.0; n];
    let mut d_arm = vec![0.0; n];
    let mut ay_wrist = vec![0.0; n];

    for i in 0..n {
        let ti = t[i];
        let mut az = 0.0;
        if ti >= p.t_lift_start && ti <= p.t_lift_end {
            let tau = (ti - p.t_lift_start) / t_lift_span;
            lift_z[i] = p.lift_height * (10.0 * tau.powi(3) - 15.0 * tau.powi(4) + 6.0 * tau.powi(5));
            az = (p.lift_height / (t_lift_span * t_lift_span))
                * (60.0 * tau - 180.0 * tau * tau + 120.0 * tau.powi(3));
        } else if ti > p.t_lift_end {
            lift_z[i] = p.lift_height;
        }
        let tremor_env = 0.5 * (1.0 + ((ti - p.t_lift_start) / 0.15).tanh());
        let d_tremor = tremor_env
            * p.tremor_amp_m
            * (0.65 * (2.0 * core::f64::consts::PI * p.tremor_f1_hz * ti + 0.3).sin()
                + 0.35 * (2.0 * core::f64::consts::PI * p.tremor_f2_hz * ti + 1.7).sin());
        let z1 = (ti - p.jolt1_time) / 0.055;
        let z2 = (ti - p.jolt2_time) / 0.060;
        let d_j1 = p.jolt1_amp_m * (-0.5 * z1 * z1).exp();
        let d_j2 = p.jolt2_amp_m * (-0.5 * z2 * z2).exp();
        d_arm[i] = d_tremor + d_j1 + d_j2;
        lift_az[i] = az + tremor_env * 0.14 * (2.0 * core::f64::consts::PI * p.tremor_f1_hz * ti).sin();

        let w1 = (ti - p.jolt1_time) / 0.05;
        let w2 = (ti - p.jolt2_time) / 0.05;
        ay_wrist[i] = tremor_env
            * p.wrist_sway_acc_amp
            * (0.7 * (2.0 * core::f64::consts::PI * 1.45 * ti + 0.5).sin()
                + 0.3 * (2.0 * core::f64::consts::PI * p.tremor_f1_hz * ti).sin())
            + 0.28 * (-0.5 * w1 * w1).exp()
            - 0.24 * (-0.5 * w2 * w2).exp();
    }

    let lam1 = 1.8412;
    let h0 = p.cup_height * p.fill_ratio;
    let omega_s = ((lam1 * GRAVITY / p.cup_radius) * (lam1 * h0 / p.cup_radius).tanh()).sqrt();
    let slosh_lat_gain = (2.0 * p.cup_radius / (lam1 * lam1 - 1.0)) * (omega_s * omega_s / GRAVITY);

    let mut f_slip_min = vec![0.0; n];
    for i in 0..n {
        if t[i] >= p.t_lift_start {
            f_slip_min[i] = p.total_mass() * (GRAVITY + lift_az[i]).max(0.0) / (2.0 * p.mu_finger);
        } else if t[i] >= p.t_ramp_end {
            f_slip_min[i] = p.total_mass() * GRAVITY / (2.0 * p.mu_finger);
        }
    }

    // Solve equilibrium indentation matching np.interp(p.f_target, f_grid, d_grid)
    let mut delta_eq_target = p.delta_crit;
    let k1 = p.k1_shell();
    let k3 = p.k3_shell();
    let mut prev_d = 0.0;
    let mut prev_f = 0.0;
    for k in 1..500 {
        let d = p.delta_crit * (k as f64) / 499.0;
        let f = k1 * d - k3 * d * d * d;
        if f >= p.f_target {
            let frac = (p.f_target - prev_f) / (f - prev_f).max(1e-12);
            delta_eq_target = prev_d + frac * (d - prev_d);
            break;
        }
        prev_d = d;
        prev_f = f;
    }

    let (ref_b, ref_a) = butter2_lp_coeffs(1.2, p.fs);
    let semg_slow: Vec<f64> = lfilter(&ref_b, &ref_a, &semg_env)
        .into_iter()
        .map(|v| v.clamp(0.0, 1.35))
        .collect();
    let mut f_ref = vec![0.0; n];
    for i in 0..n {
        let ti = t[i];
        if ti < p.t_contact_start {
            f_ref[i] = 0.0;
        } else if ti < p.t_ramp_end {
            let s_r = (ti - p.t_contact_start) / (p.t_ramp_end - p.t_contact_start);
            let ramp = 10.0 * s_r.powi(3) - 15.0 * s_r.powi(4) + 6.0 * s_r.powi(5);
            f_ref[i] = p.f_target * ramp;
        } else {
            let emg_bias = (semg_slow[i] - 1.0).clamp(-0.08, 0.08) * 0.15;
            f_ref[i] = (p.f_target + emg_bias).clamp(2.20, 2.60);
        }
    }

    let mut x_finger = 0.0;
    let mut v_finger = 0.0;
    let mut x_adm = 0.0;
    let mut v_adm = 0.0;
    let mut int_err = 0.0;
    let mut f_meas = 0.0;
    let mut f_meas_prev = 0.0;
    let mut de_filt = 0.0;
    let mut delta_prev = 0.0;
    let mut v_delta_prev = 0.0;
    let mut eta_slosh = 0.0;
    let mut v_slosh = 0.0;
    let m_finger_eff = 0.035;
    let b_finger_eff = 14.0;

    let mut buckled = false;
    let mut slipped = false;

    let mut f_contact_out = Vec::with_capacity(n);
    let mut f_meas_out = Vec::with_capacity(n);
    let mut f_fingers_out = Vec::with_capacity(n);
    let mut delta_mm_out = Vec::with_capacity(n);
    let mut water_rise_mm_out = Vec::with_capacity(n);
    let mut slosh_mm_out = Vec::with_capacity(n);

    let mut sensor_noise = Vec::with_capacity(n);
    for _ in 0..n {
        sensor_noise.push(rng.normal(0.0, p.sensor_noise_std));
    }

    for i in 0..n {
        let delta = (x_finger + d_arm[i]).max(0.0);
        let ddelta_dt = (delta - delta_prev) / dt;
        let a_delta = (ddelta_dt - v_delta_prev) / dt;
        delta_prev = delta;
        v_delta_prev = ddelta_dt;

        if delta >= p.delta_crit {
            buckled = true;
        }
        let f_true = cup_wall_force(delta, ddelta_dt, buckled, p);
        if f_true >= p.f_buckle {
            buckled = true;
        }
        if t[i] >= p.t_lift_start && f_true < f_slip_min[i] {
            slipped = true;
        }

        let f_raw_meas = (f_true + sensor_noise[i]).max(0.0);
        f_meas += (f_raw_meas - f_meas) * (dt / p.tau_sensor.max(dt));

        f_fingers_out.push([
            f_true * FINGER_LOAD_SHARES[0],
            f_true * FINGER_LOAD_SHARES[1],
            f_true * FINGER_LOAD_SHARES[2],
            f_true * FINGER_LOAD_SHARES[3],
            f_true * FINGER_LOAD_SHARES[4],
        ]);

        let dd_eta = -2.0 * p.slosh_zeta * omega_s * v_slosh
            - (omega_s * omega_s) * eta_slosh
            - slosh_lat_gain * ay_wrist[i]
            + p.wall_slosh_coupling * a_delta.clamp(-2.5, 2.5);
        v_slosh += dd_eta * dt;
        eta_slosh += v_slosh * dt;

        let mut squeeze_rise = p.squeeze_level_gain * delta;
        if buckled {
            squeeze_rise += 3.8 * (delta - p.delta_crit).max(0.0);
        }
        let water_rise = squeeze_rise + eta_slosh.abs();

        f_contact_out.push(f_true);
        f_meas_out.push(f_meas);
        delta_mm_out.push(delta * 1000.0);
        water_rise_mm_out.push(water_rise * 1000.0);
        slosh_mm_out.push(eta_slosh * 1000.0);

        if closed_loop {
            let x_cmd = if t[i] < p.t_contact_start {
                x_adm = 0.0;
                v_adm = 0.0;
                int_err = 0.0;
                de_filt = 0.0;
                f_meas_prev = 0.0;
                0.0
            } else {
                let e_f = f_ref[i] - f_meas;
                let df_dt = (f_meas - f_meas_prev) / dt;
                f_meas_prev = f_meas;
                de_filt += (-df_dt - de_filt) * (dt / 0.003);
                int_err = (int_err + e_f * dt).clamp(-0.10, 0.10);

                let f_ctrl = p.kp_force * e_f + p.ki_force * int_err + p.kd_force * de_filt;
                v_adm = ((v_adm + (dt / p.m_d) * (f_ctrl - p.k_d * x_adm))
                    / (1.0 + (p.b_d / p.m_d) * dt))
                    .clamp(-p.max_finger_vel, p.max_finger_vel);
                x_adm = (x_adm + v_adm * dt).clamp(-0.003, 0.005);

                let x_ff = delta_eq_target * (f_ref[i] / p.f_target.max(1e-6));
                (x_ff + x_adm).max(0.0)
            };

            let v_des =
                ((x_cmd - x_finger) / p.tau_actuator.max(dt)).clamp(-p.max_finger_vel, p.max_finger_vel);
            v_finger += (v_des - v_finger) * (dt / (p.tau_actuator * 0.5).max(dt));
            x_finger = (x_finger + v_finger * dt).clamp(0.0, 0.012);
        } else if t[i] < p.t_contact_start {
            x_finger = 0.0;
            v_finger = 0.0;
        } else {
            let f_tendon_ol = p.f_target * 1.05 * semg_env[i];
            v_finger = ((v_finger + (dt / m_finger_eff) * (f_tendon_ol - f_true))
                / (1.0 + (b_finger_eff / m_finger_eff) * dt))
                .clamp(-p.max_finger_vel, p.max_finger_vel);
            x_finger = (x_finger + v_finger * dt).clamp(0.0, 0.010);
        }
    }

    let mut hold_sum = 0.0;
    let mut hold_cnt = 0usize;
    let mut hold_min = f64::INFINITY;
    let mut hold_max = f64::NEG_INFINITY;
    let mut max_err = 0.0f64;
    let mut sq_err_sum = 0.0;
    let mut min_margin_slip = f64::INFINITY;
    let mut ind_sum = 0.0;
    let mut max_contact_force = 0.0f64;
    let mut max_indentation_mm = 0.0f64;
    let mut max_water_rise_mm = 0.0f64;

    for i in 0..n {
        let fc = f_contact_out[i];
        max_contact_force = max_contact_force.max(fc);
        max_indentation_mm = max_indentation_mm.max(delta_mm_out[i]);
        max_water_rise_mm = max_water_rise_mm.max(water_rise_mm_out[i]);
        if t[i] >= p.t_lift_start {
            hold_sum += fc;
            hold_cnt += 1;
            hold_min = hold_min.min(fc);
            hold_max = hold_max.max(fc);
            let err = fc - f_ref[i];
            max_err = max_err.max(err.abs());
            sq_err_sum += err * err;
            min_margin_slip = min_margin_slip.min(fc - f_slip_min[i]);
            ind_sum += delta_mm_out[i];
        }
    }
    let hc = hold_cnt.max(1) as f64;
    let steady_force_mean = hold_sum / hc;
    let steady_force_p2p = hold_max - hold_min;
    let steady_force_rms_err = (sq_err_sum / hc).sqrt();
    let steady_indentation_mm = ind_sum / hc;
    let min_margin_to_buckle = p.f_buckle - max_contact_force;
    let freeboard_mm = (p.freeboard_m() * 1000.0 * 1e12).round() / 1e12;
    let spilled = max_water_rise_mm >= freeboard_mm || buckled || slipped;

    let arm_disturbance_mm = d_arm.into_iter().map(|v| v * 1000.0).collect();

    Cup37Result {
        mode_name: if closed_loop {
            "Closed-Loop sEMG-Impedance Control".to_string()
        } else {
            "Open-Loop sEMG Baseline".to_string()
        },
        closed_loop,
        t,
        semg_raw,
        semg_env,
        f_ref,
        f_contact: f_contact_out,
        f_meas: f_meas_out,
        f_fingers: f_fingers_out,
        f_slip_min,
        f_buckle_limit: vec![p.f_buckle; n],
        delta_wall_mm: delta_mm_out,
        arm_disturbance_mm,
        lift_z_m: lift_z,
        lift_az_mps2: lift_az,
        water_rise_mm: water_rise_mm_out,
        slosh_mm: slosh_mm_out,
        freeboard_mm,
        steady_force_mean,
        steady_force_p2p,
        steady_force_max_err: max_err,
        steady_force_rms_err,
        max_contact_force,
        min_hold_force: hold_min,
        min_margin_to_buckle,
        min_margin_to_slip: min_margin_slip,
        steady_indentation_mm,
        max_indentation_mm,
        max_water_rise_mm,
        buckled,
        slipped,
        spilled,
    }
}
