# ZP-TR-01: Nonlinear Fault-Tolerant Torque Vectoring (Zero-Ring 1.0) & Cup #37 Bionic sEMG-Impedance Control — Engineering Technical Report

# ZP-TR-01：《零点（ZERO-POINT）》零环 1.0 容错扭矩矢量分配与 37 号薄壁纸杯肌电-阻抗闭环控制工程技术报告

| Field / 字段 | Value / 内容 |
| :--- | :--- |
| **Document ID / 文档编号** | `ZP-TR-01` (Rev 1.0.0) |
| **Issuing Archive / 发布方** | Jingxing Zero-Point Racing (#77) · 景行零点车队开源仿真归档 |
| **Official Homepage / 官方主页** | [https://zp77book.github.io/](https://zp77book.github.io/) |
| **Boundary Review Tribute / 边界审定致敬** | Professor Lin (林教授) — Applicability Boundary `*` |
| **Companion Codebase / 配套仿真库** | `zero-ring-sim` v1.0.0 (`Python 3.10+`, `NumPy`, `SciPy`, `Matplotlib`, `pytest`) |

---

## Abstract / 摘要

### 中文摘要

本技术报告对应长篇硬核赛车与工程小说《零点（ZERO-POINT）》官方配套开源仿真仓库 **`zero-ring-sim`**。全篇严格秉持**“硬核克制、绝不玄学”**的工程原则，在经典牛顿力学、联合滑移轮胎摩擦圆物理约束与现代闭环控制理论框架下，对书中两类核心控制场景进行了可复现的纯 Python 数值建模与边界验证：

1. **四轮簧上独立电驱非线性车辆动力学与“零环 1.0”（Zero-Ring 1.0）1000 Hz 容错控制分配（`vehicle_dynamics.py`）**：建立平面三自由度（$v_x, v_y, r$）加四轮转动自由度的非线性动力学模型，结合动态纵/侧向载荷转移与气动下压力/侧风模型，采用联合滑移 Pacejka 魔术公式严格保证每一只车轮在每一毫秒均满足 $\sqrt{F_{tx,i}^2 + F_{ty,i}^2} \le \mu F_{z,i}$ 的物理摩擦圆极限。
   - **工况 1（第 87 章嘉定湿滑油膜碎冰实测，$v_0 = 160\text{ km/h}, \mu = 0.32$）**：在 $t = 0.50\text{ s}$ 右前轮（FR）断轴爆胎失效后，开启零环 1.0 控制器在 $3\text{ ms}$ 内完成故障隔离与剩余三轮（FL/RL/RR）受限最优扭矩分配，将最大横向偏差稳定收敛于 **`0.1793 m`**（约 `0.18 m`，终值收敛至 `0.1079 m`），剩余三轮峰值摩擦圆利用率仅 `0.731`、保留 `35.8%` 残余附着裕度；同等人类驾驶员转向延迟（`280 ms`）下的无零环基线工况则必然发生失稳越界（最大横向偏差 `2.1757 m > 1.75 m` 车道半宽）。
   - **工况 2（第 80 章芬兰超界压力测试，$v_0 = 140\text{ km/h}, \mu = 0.14$ 极低附着黑冰 ＋ 强侧风阵风）**：当气动侧风载荷与单轮失效偏航扰动之和超越剩余三轮在 $\mu = 0.14$ 下的物理摩擦圆包络时，FL/RL/RR 利用率迅速逼近饱和（峰值 $\rho_{\text{FL}} = 1.000, \rho_{\text{RL}} = 0.988, \rho_{\text{RR}} = 0.894$，平均残余裕度跌至 `4.16%`，横摆力矩缺口达 `1724.5 N·m`）。零环 1.0 绝不编造超物理抓地力，而是于 $t = 0.715\text{ s}$ 确定性触发 **`FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST`** 边界告警并主动介入受控提前减速（车速由 `140.0 km/h` 降至 `122.94 km/h`），以此致敬 **Professor Lin (林教授)** 在技术界定中标出的适用边界星号 `*`。
2. **第四卷 37 号薄壁纸杯五指肌电仿生手阻抗力控闭环仿真（`cup37_control.py`）**：面向林越端起九分满温水（225 mL，液面距杯口自由干舷仅 `9.0 mm`）薄壁纸杯的精细抓握任务，建立包含 50 Hz 工频干扰与运动伪迹的随机表面肌电（sEMG）实时因果滤波链路、受热湿软化薄壁圆柱壳非线性屈曲模型（临界压溃力 $F_{\text{buckle}} = 2.78\text{ N}$，动态防滑下限 $F_{\text{slip,min}} \le 2.09\text{ N}$，有效窗口仅 `~0.71 N`）、前臂/肩部生理震颤与微冲击扰动、五指协同分载以及一阶液面晃动自由干舷判据。闭环 1000 Hz 导纳-阻抗控制器在全过程将接触力峰峰值波动压制在 **`0.0783 N`（`< 0.1 N`，最大跟踪误差 `0.0339 N`，RMS `0.0110 N`）**，杯壁弹性微凹稳定停住于 **`1.76 mm`**（远低于 `2.55 mm` 屈曲折痕阈值），液面最大抬升 `3.55 mm < 9.0 mm`，实现**“杯壁微凹停住、零洒水”**；而无力反馈的开环 sEMG 基线必然压溃纸杯并导致洒水。

### English Abstract

This technical report documents **`zero-ring-sim`**, the official open-source dynamics and control companion repository for the motorsport and engineering novel *ZERO-POINT (《零点》)*, released under the public canon of **Jingxing Zero-Point Racing (#77)** ([https://zp77book.github.io/](https://zp77book.github.io/)). Built on a strictly grounded, anti-mysticism engineering philosophy, the repository implements two reproducible pure-Python nonlinear simulation suites that honor real physical limits:

1. **Four-Wheel Inboard Sprung-Motor Nonlinear Vehicle Dynamics & Zero-Ring 1.0 (1000 Hz) Fault-Tolerant Torque Allocation (`vehicle_dynamics.py`)**: A planar 3-DOF ($v_x, v_y, r$) plus 4-wheel rotational model incorporating quasi-static load transfer, aerodynamic downforce/crosswind coupling, and a combined-slip Pacejka Magic Formula tire law that strictly enforces $\sqrt{F_{tx,i}^2 + F_{ty,i}^2} \le \mu F_{z,i}$ at every millisecond.
   - **Scenario 1 — Chapter 87 Jiading Wet Oil-Film & Crushed Ice ($v_0 = 160\text{ km/h}, \mu = 0.32$)**: Following sudden front-right (FR) half-shaft fracture and tire blowout at $t = 0.50\text{ s}$, Zero-Ring 1.0 detects the fault within $3\text{ ms}$ and solves a friction-circle-constrained 3-wheel allocation problem at $1000\text{ Hz}$, limiting peak lateral excursion to **`0.1793 m`** (`~0.18 m`, converging to `0.1079 m`) with `35.8%` minimum residual adhesion margin (`max healthy ρ = 0.731`). Under the exact same human driver steering lag (`280 ms`), the unassisted baseline departs the $3.5\text{ m}$ test lane (`max |Y| = 2.1757 m > 1.75 m`).
   - **Scenario 2 — Chapter 80 Finland Beyond-Boundary Stress Test ($v_0 = 140\text{ km/h}, \mu = 0.14$ + Strong Crosswind Gust)**: When lateral wind loading and asymmetric fault drag exceed the physical three-wheel adhesion polytope, remaining healthy tires saturate onto the unit friction circle (`ρ_FL = 1.000`, `ρ_RL = 0.988`, `ρ_RR = 0.894`; mean residual margin collapses to `4.16%`; yaw-moment deficit reaches `1724.5 N·m`). Rather than inventing non-physical grip, Zero-Ring 1.0 deterministically latches **`FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST`** at $t = 0.715\text{ s}$ and initiates coordinated speed reduction (`140.0 -> 122.94 km/h`), honoring **Professor Lin (林教授)** and the applicability boundary annotation `*`.
2. **Volume IV Cup #37 Five-Finger sEMG Bionic Hand Impedance Control (`cup37_control.py`)**: Models Lin Yue's precision grasp-and-lift of a thin-wall paper cup filled 9/10 with warm water (`9.0 mm` freeboard), integrating causal sEMG conditioning (50 Hz notch + 20–400 Hz bandpass + rectification + 4 Hz envelope), nonlinear thin-shell buckling mechanics ($F_{\text{buckle}} = 2.78\text{ N}$, dynamic slip floor $F_{\text{slip,min}} \le 2.09\text{ N}$), forearm tremor and shoulder micro-jolts, five-finger synergy load distribution, and cylindrical free-surface sloshing. The 1000 Hz closed-loop admittance-impedance controller suppresses steady-hold peak-to-peak force ripple to **`0.0783 N` (`< 0.1 N`, max tracking error `0.0339 N`, RMS `0.0110 N`)**, halts elastic wall dimpling cleanly at **`1.76 mm`** (`< 2.55 mm` buckling crease), and keeps peak water level rise at `3.55 mm < 9.0 mm` (zero spill), whereas the open-loop sEMG baseline crushes the cup and overflows.

---

## 1. Module A: Vehicle Dynamics & Zero-Ring 1.0 Control Theory

### 1.1 Coordinate System & 7-DOF Planar + Wheel Equations of Motion

We adopt the right-handed ISO 8855 vehicle body-fixed coordinate frame ($+x$ forward, $+y$ left, $+z$ up, counter-clockwise yaw angle $\psi$ and yaw rate $r = \dot{\psi}$ positive). The four corners are indexed by $i \in \{\text{FL}, \text{FR}, \text{RL}, \text{RR}\}$ at body-frame positions:

$$(x_i, y_i) \in \Big\{\big(+l_f, +\tfrac{t_f}{2}\big),\ \big(+l_f, -\tfrac{t_f}{2}\big),\ \big(-l_r, +\tfrac{t_r}{2}\big),\ \big(-l_r, -\tfrac{t_r}{2}\big)\Big\}$$

The planar 3-DOF rigid-body translational and yaw dynamics are:

$$\begin{aligned}
m(\dot{v}_x - r v_y) &= \sum_{i=1}^{4} F_{bx,i} - \sum_{i=1}^{4} F_{\text{roll},i} + F_{x,\text{aero}} \\
m(\dot{v}_y + r v_x) &= \sum_{i=1}^{4} F_{by,i} + F_{y,\text{aero}} \\
I_z \dot{r} &= \sum_{i=1}^{4} \big(x_i F_{by,i} - y_i F_{bx,i}\big) + M_{z,\text{aero}}
\end{aligned}$$

Global trajectory kinematics evolve via:

$$\dot{X} = v_x \cos\psi - v_y \sin\psi, \qquad \dot{Y} = v_x \sin\psi + v_y \cos\psi, \qquad \dot{\psi} = r$$

Each wheel's rotational dynamics driven by an inboard sprung-mass independent electric motor (torque $T_{m,i}$ transmitted through a half-shaft with 1st-order electrical time constant $\tau_m = 3\text{ ms}$) follow:

$$J_w \dot{\omega}_i = T_{m,i} - R_w F_{tx,i} - b_w \omega_i$$

Upon catastrophic FR half-shaft fracture / tire blowout at $t \ge t_{\text{fault}}$, $T_{m,\text{FR}} \equiv 0$.

### 1.2 Aerodynamic Downforce, Crosswind Coupling & Dynamic Load Transfer

Given a global lateral crosswind $v_{w,Y}(t)$ (negative blowing toward $-Y$, i.e., pushing the vehicle rightward), relative body-frame airspeed components are:

$$v_{\text{air},x} = v_x - v_{w,Y}\sin\psi, \qquad v_{\text{air},y} = v_y - v_{w,Y}\cos\psi, \qquad v_{\text{air}} = \sqrt{v_{\text{air},x}^2 + v_{\text{air},y}^2}$$

With aerodynamic yaw angle $\beta_a = \operatorname{atan2}(-v_{\text{air},y}, \max(|v_{\text{air},x}|, 1.0))$ and dynamic pressure $q = \frac{1}{2}\rho_{\text{air}} v_{\text{air}}^2$:

$$F_{x,\text{aero}} = -\tfrac{1}{2}\rho_{\text{air}} C_d A \, v_{\text{air},x} v_{\text{air}}, \qquad F_{y,\text{aero}} = q A_{f,\text{ref}} C_{Y,\max}\sin(2\beta_a), \qquad M_{z,\text{aero}} = x_{\text{cp}} F_{y,\text{aero}}$$

$$F_{\text{down}} = \tfrac{1}{2}\rho_{\text{air}} C_L A \max(v_{\text{air},x}, 0)^2$$

Filtered body accelerations $(\bar{a}_x, \bar{a}_y)$ (suspension lag $\tau_{\text{susp}} = 20\text{ ms}$) produce quasi-static vertical wheel loads preserving total load $\sum_i F_{z,i} = mg + F_{\text{down}}$:

$$\begin{aligned}
F_{z,\text{FL/FR}} &= \max\left(10,\ \tfrac{1}{2}\Big(\tfrac{m g l_r}{L} + \gamma_f F_{\text{down}}\Big) - \tfrac{m \bar{a}_x h_{\text{cg}}}{2L} \mp k_{\phi,f}\tfrac{m \bar{a}_y h_{\text{cg}}}{t_f}\right) \\
F_{z,\text{RL/RR}} &= \max\left(10,\ \tfrac{1}{2}\Big(\tfrac{m g l_f}{L} + (1-\gamma_f) F_{\text{down}}\Big) + \tfrac{m \bar{a}_x h_{\text{cg}}}{2L} \mp (1-k_{\phi,f})\tfrac{m \bar{a}_y h_{\text{cg}}}{t_r}\right)
\end{aligned}$$

### 1.3 Combined-Slip Pacejka Magic Formula & Strict Friction Circle Constraint

Transforming each wheel hub velocity $(v_{bx,i}, v_{by,i}) = (v_x - r y_i,\, v_y + r x_i)$ into the steered wheel frame ($\delta_i = \delta$ for front wheels, $0$ for rear wheels) yields $(v_{wx,i}, v_{wy,i})$, longitudinal slip ratio $\kappa_i$, and slip angle $\alpha_i$:

$$\kappa_i = \frac{R_w \omega_i - v_{wx,i}}{\max(|v_{wx,i}|, v_\epsilon)}, \qquad \alpha_i = -\operatorname{atan2}\big(v_{wy,i},\, \max(|v_{wx,i}|, v_\epsilon)\big)$$

Define the normalized combined-slip vector $\mathbf{s}_i = (s_{x,i}, s_{y,i})$ and magnitude $s_i$:

$$s_{x,i} = \frac{\kappa_i}{\kappa_p}, \qquad s_{y,i} = \frac{\tan\alpha_i}{\tan\alpha_p}, \qquad s_i = \sqrt{s_{x,i}^2 + s_{y,i}^2}$$

The resultant shear force magnitude follows the Pacejka Magic Formula:

$$F_{\text{tot},i}(s_i) = \mu F_{z,i} \sin\Big(C \arctan\big(B s_i - E(B s_i - \arctan(B s_i))\big)\Big)$$

Resolved into tire longitudinal and lateral components:

$$F_{tx,i} = F_{\text{tot},i}(s_i)\frac{s_{x,i}}{s_i}, \qquad F_{ty,i} = F_{\text{tot},i}(s_i)\frac{s_{y,i}}{s_i}$$

**Exact Physical Guarantee**: Because $|\sin(\cdot)| \le 1$ identically, every healthy wheel satisfies:

$$\sqrt{F_{tx,i}^2 + F_{ty,i}^2} = |F_{\text{tot},i}(s_i)| \le \mu F_{z,i}, \qquad \rho_i \triangleq \frac{\sqrt{F_{tx,i}^2 + F_{ty,i}^2}}{\mu F_{z,i}} \in [0, 1]$$

For the faulted FR wheel ($t \ge t_{\text{fault}}$), tire blowout progresses over $\tau_{\text{burst}} = 15\text{ ms}$ ($\gamma(t) = 1 - e^{-(t-t_{\text{fault}})/\tau_{\text{burst}}}$): lateral cornering grip collapses to $8\%$ of nominal while deflated carcass drag reaches $-0.92\,\mu F_{z,\text{FR}}$, also strictly clamped inside $\mu F_{z,\text{FR}}$, simultaneously inducing a brief positive scrub-radius steering rack pull $\Delta\delta_{\text{kick}}(t)$ shared identically across Baseline and Zero-Ring runs.

### 1.4 Zero-Ring 1.0 (1000 Hz) Fault-Tolerant Control Allocator & Boundary Supervisor

At $f_c = 1000\text{ Hz}$ ($\Delta t = 1\text{ ms}$):

1. **Fault Isolation & Yaw Disturbance Observer (DOB)**: Within $\tau_{\text{det}} = 3\text{ ms}$, FR is removed from the active actuator set $\mathcal{A} = \{\text{FL}, \text{RL}, \text{RR}\}$. A 1st-order yaw DOB ($\tau_{\text{dob}} = 12\text{ ms}$) estimates external unmodeled yaw disturbance $\hat{M}_{z,\text{dist}}$ while state feedback computes:
   $$M_{z,\text{cmd}} = \operatorname{sat}_{M_{\max}}\Big(-K_r r - K_\psi \psi - K_\beta \beta - K_Y \operatorname{sat}(Y) - K_{\dot{Y}} \dot{Y} - 0.65\hat{M}_{z,\text{dist}}\Big)$$

2. **Real-Time Per-Wheel Combined-Slip Budget**: Reserving safety factor $\eta_{\text{alloc}} = 0.94$ inside the physical friction circle so lateral cornering capability is preserved:
   $$F_{x,\text{lim},i} = \min\!\left(\frac{T_{\max}}{R_w},\ \sqrt{\max\!\big(0,\, (\eta_{\text{alloc}}\mu F_{z,i})^2 - F_{ty,i}^2\big)}\right), \qquad i \in \mathcal{A}$$

3. **Box-Constrained Minimum-Utilization Control Allocation**:
   $$\min_{\{F_{x,i}\}_{i\in\mathcal{A}}} \ w_M \!\left(\sum_{i\in\mathcal{A}} (-y_i) F_{x,i} - M_{z,\text{cmd}}\right)^{\!2} + w_F \!\left(\sum_{i\in\mathcal{A}} F_{x,i} - F_{x,\text{cmd}}\right)^{\!2} + \sum_{i\in\mathcal{A}} w_{\text{bal}} \!\left(\frac{F_{x,i}}{F_{x,\text{lim},i}}\right)^{\!2}$$
   subject to $|F_{x,i}| \le F_{x,\text{lim},i}$ and $F_{x,\text{FR}} = 0$. The 3-variable strongly convex box-QP is solved deterministically to machine precision at each 1 ms step, followed by a 1000 Hz electric slip-ratio guard ($|\kappa_i| \le 0.80\,\kappa_p$) preventing low-$\mu$ wheel lockup or spin.

4. **Friction-Circle Boundary Supervisor (`*`)**: Let the mean residual 3-wheel friction margin be $m_{\text{res}} = \frac{1}{3}\sum_{i\in\mathcal{A}}\max(0, 1 - \rho_i)$ and maximum physically achievable 3-wheel yaw authority be $M_{z,\text{avail}} = \sum_{i\in\mathcal{A}} |y_i| F_{x,\text{lim},i}$, with authority deficit $\Delta M_z = \max(0, |M_{z,\text{cmd}}| - M_{z,\text{avail}})$. When tire utilization saturates ($\max_{i\in\mathcal{A}} \rho_i \ge 0.93$ with $m_{\text{res}} \le 0.14$, or $\ge 2$ healthy wheels saturated with $\Delta M_z \ge 160\text{ N}\cdot\text{m}$) continuously for $25\text{ ms}$, the supervisor latches:
   $$\texttt{FRICTION\_CIRCLE\_SATURATED -> EARLY\_DECEL\_REQUEST}$$
   immediately shifting $F_{x,\text{cmd}}$ to controlled straight-line deceleration ($a_{x,\text{req}} = -0.85\,\mu g$) and prioritizing yaw-rate/sideslip stabilization over futile lane fighting on black ice.

---

## 2. Module B: Cup #37 Five-Finger sEMG Bionic Hand Impedance Control

### 2.1 Causal Surface EMG (sEMG) Conditioning Pipeline

Forearm residual-limb sEMG is synthesized at $f_s = 1000\text{ Hz}$ as an amplitude-modulated stochastic motor-unit action potential (MUAP) band-limited carrier ($25\text{--}320\text{ Hz}$) corrupted by $50\text{ Hz}$ powerline hum, electrode baseline noise, and transient motion artifacts synchronized with shoulder micro-jolts:

$$s_{\text{raw}}(t) = a_{\text{true}}(t)\,\xi_{\text{MUAP}}(t) + A_{50}\sin(100\pi t + \phi) + \varepsilon_{\text{elec}}(t) + m_{\text{art}}(t)$$

Real-time causal conditioning applies four cascaded stages:
1. $50\text{ Hz}$ IIR notch filter ($Q = 30$) rejecting mains hum;
2. 4th-order Butterworth bandpass filter ($20\text{--}400\text{ Hz}$) suppressing DC offset and low-frequency motion artifacts;
3. Calibrated full-wave rectification $|s_{\text{bp}}(t)| / \sqrt{2/\pi}$;
4. 2nd-order causal Butterworth low-pass envelope extractor ($f_c = 4.0\text{ Hz}$).

### 2.2 Thin-Wall Cylindrical Paper Cup Mechanics & Narrow Safe Corridor

Cup #37 holds $225\text{ mL}$ of warm water ($90\%$ of $250\text{ mL}$, total mass $m_{\text{tot}} = 0.230\text{ kg}$, height $H = 90\text{ mm}$, freeboard $\Delta h_{\text{free}} = 9.0\text{ mm}$). In a 5-finger opposing cylindrical grasp (thumb carries $100\%\,F_n$; index/middle/ring/pinky share $[35\%, 30\%, 20\%, 15\%]\,F_n$), vertical lifting acceleration $a_z(t)$ sets the dynamic anti-slip lower bound:

$$F_{\text{slip,min}}(t) = \frac{m_{\text{tot}}\max(0, g + a_z(t))}{2\mu_f}$$

With silicone-on-warm-paper friction $\mu_f = 0.58$, $F_{\text{slip,min}}$ spans $1.945\text{ N}$ (static) to $2.088\text{ N}$ (lift acceleration + vertical tremor peak).

The moisture-softened thin paper wall follows a geometrically softening cylindrical shell constitutive law peaking at critical buckling indentation $\delta_{\text{crit}} = 2.55\text{ mm}$ and critical buckling force $F_{\text{buckle}} = 2.78\text{ N}$:

$$F_{\text{wall}}(\delta_w, \dot{\delta}_w) = k_1 \delta_w - k_3 \delta_w^3 + c_{\text{cup}}\dot{\delta}_w, \qquad k_1 = \frac{3 F_{\text{buckle}}}{2 \delta_{\text{crit}}} = 1635.3\text{ N/m}, \quad k_3 = \frac{k_1}{3\delta_{\text{crit}}^2} = 8.383\times 10^7\text{ N/m}^3$$

Once $\delta_w \ge \delta_{\text{crit}}$ or $F_{\text{wall}} \ge F_{\text{buckle}}$, local crease buckling permanently collapses wall stiffness to $14\%$ of $k_1$. The entire feasible gripping corridor $[2.09\text{ N},\, 2.78\text{ N}]$ is therefore only **`~0.69 N` wide**!

### 2.3 1000 Hz Admittance-Impedance Force Regulation & Free-Surface Slosh Criterion

Forearm physiological tremor ($4.8\text{ Hz}$ and $7.3\text{ Hz}$, amplitude $0.24\text{ mm}$) plus two transient shoulder/forearm micro-jolts ($+0.32\text{ mm}$ at $t = 3.20\text{ s}$, $-0.28\text{ mm}$ at $t = 4.65\text{ s}$) inject base-position disturbances $d_{\text{arm}}(t)$ directly into wall indentation $\delta_w = \max(0, x_{\text{finger}} + d_{\text{arm}}(t))$.

The closed-loop controller regulates measured fingertip force $F_{\text{meas}}$ to $F_{\text{ref}} \approx 2.42\text{ N}$ through an overdamped virtual admittance-impedance law integrated semi-implicitly at $1000\text{ Hz}$:

$$M_d \ddot{x}_a + B_d \dot{x}_a + K_d x_a = K_p e_F + K_i \int_0^t e_F\,d\tau - K_{df}\dot{F}_{\text{meas}}, \qquad e_F = F_{\text{ref}} - F_{\text{meas}}$$

with feedforward equilibrium indentation $x_{\text{cmd}} = x_{\text{ff}}(F_{\text{ref}}) + x_a$ driving the velocity-limited coreless DC tendon servo ($\tau_{\text{act}} = 4\text{ ms}$). Because the fingertips actively yield against $d_{\text{arm}}(t)$, indentation remains tightly locked at $\delta_w \approx 1.76\text{ mm}$ ("杯壁微凹停住").

Free-surface warm water sloshing obeys the fundamental antisymmetric cylindrical slosh mode ($\lambda_1 = 1.8412$, $R_c = 0.036\text{ m}$, $h_0 = 0.081\text{ m}$, natural frequency $f_s = \frac{\omega_s}{2\pi} = 3.56\text{ Hz}$, damping $\zeta_s = 0.045$):

$$\ddot{\eta} + 2\zeta_s \omega_s \dot{\eta} + \omega_s^2 \eta = -\frac{2 R_c}{\lambda_1^2 - 1}\frac{\omega_s^2}{g} a_y(t) + \gamma_{\text{wall}}\ddot{\delta}_w$$

Combined with quasi-static volume-conserving squeeze rise $\Delta h_{\text{squeeze}} = \alpha_{\text{vol}}\delta_w$, zero-spill requires $\max_t (\Delta h_{\text{squeeze}}(t) + |\eta(t)|) < \Delta h_{\text{free}} = 9.0\text{ mm}$ alongside zero buckling and zero slip.

---

## 3. Complete Simulation Parameter Tables / 完整仿真参数表

### 3.1 Vehicle & Zero-Ring 1.0 Parameters (`VehicleParams`, `DriverParams`, `ZeroRingControllerParams`)

| Symbol / 符号 | Parameter / 参数说明 | Value / 数值 | Unit / 单位 |
| :--- | :--- | :---: | :---: |
| $m$ | Vehicle total mass (sprung 4WD EV prototype) | `1420.0` | $\text{kg}$ |
| $I_z$ | Yaw moment of inertia | `2180.0` | $\text{kg}\cdot\text{m}^2$ |
| $l_f / l_r$ | CG to front / rear axle ($L = 2.75\text{ m}$) | `1.32 / 1.43` | $\text{m}$ |
| $t_f / t_r$ | Front / rear track width | `1.64 / 1.64` | $\text{m}$ |
| $h_{\text{cg}}$ | Center of gravity height | `0.44` | $\text{m}$ |
| $R_w / J_w$ | Wheel rolling radius / rotational inertia | `0.33 / 1.25` | $\text{m} / \text{kg}\cdot\text{m}^2$ |
| $C_d A / C_L A$ | Aerodynamic drag / downforce area | `0.68 / 1.25` | $\text{m}^2$ |
| $A_{f,\text{ref}} / C_{Y,\max} / x_{\text{cp}}$ | Crosswind reference area / side coeff. / CP offset | `2.05 / 1.28 / 0.24` | $\text{m}^2 / - / \text{m}$ |
| $B, C, E$ | Combined-slip Pacejka shape parameters | `2.65, 1.40, 0.40` | $-$ |
| $\kappa_p / \alpha_p$ | Peak longitudinal slip / peak slip angle | `0.10 / 0.10` | $- / \text{rad}$ |
| $T_{\max} / \tau_m$ | Per-corner motor torque limit / electrical lag | `850.0 / 0.003` | $\text{N}\cdot\text{m} / \text{s}$ |
| $\tau_{\text{driver}}$ | Human visual-vestibular steering delay (shared A/B) | `0.28` | $\text{s}$ |
| $f_c / \tau_{\text{det}}$ | Zero-Ring 1.0 loop rate / fault confirmation delay | `1000 / 0.003` | $\text{Hz} / \text{s}$ |
| $\eta_{\text{alloc}}$ | Friction-circle allocation safety envelope | `0.94` | $-$ |
| $\rho_{\text{sat}} / m_{\text{sat}} / t_{\text{hold}}$ | Boundary alarm thresholds & debounce window | `0.93 / 0.14 / 0.025` | $- / - / \text{s}$ |

### 3.2 Scenario Boundary Conditions

| Scenario / 工况 | $v_0$ [km/h] | $\mu$ [-] | Crosswind $v_{w,Y}$ [m/s] | Fault Event |
| :--- | :---: | :---: | :---: | :--- |
| **Scenario 1: Jiading (Ch. 87)** | `160.0` | `0.32` | `-3.5` (steady) | FR blowout & shaft snap @ `t = 0.50 s` |
| **Scenario 2: Finland (Ch. 80)** | `140.0` | `0.14` | `-5.0` base + `-15.5` gale gust | FR blowout & shaft snap @ `t = 0.50 s` |

### 3.3 Cup #37 & Bionic Hand Parameters (`Cup37Parameters`)

| Symbol / 符号 | Parameter / 参数说明 | Value / 数值 | Unit / 单位 |
| :--- | :--- | :---: | :---: |
| $m_c / m_w$ | Empty paper cup / warm water mass (9/10 of 250 mL) | `0.005 / 0.225` | $\text{kg}$ |
| $H / \Delta h_{\text{free}} / R_c$ | Cup height / 9/10 freeboard / grip radius | `90.0 / 9.0 / 36.0` | $\text{mm}$ |
| $\mu_f$ | Silicone pad vs. warm paper friction coefficient | `0.58` | $-$ |
| $F_{\text{buckle}} / \delta_{\text{crit}}$ | Critical shell buckling force / crease indentation | `2.78 / 2.55` | $\text{N} / \text{mm}$ |
| $F_{\text{target}}$ | Closed-loop nominal clamping setpoint | `2.42` | $\text{N}$ |
| $f_{\text{tremor}} / A_{\text{tremor}}$ | Forearm tremor frequencies / displacement amplitude | `4.8, 7.3 / 0.24` | $\text{Hz} / \text{mm}$ |
| $d_{\text{jolt1}} / d_{\text{jolt2}}$ | Transient shoulder micro-jolts @ `3.20 s` & `4.65 s` | `+0.32 / -0.28` | $\text{mm}$ |
| $M_d / B_d / K_d$ | Virtual admittance inertia / damping / stiffness | `0.008 / 6.0 / 3.5` | $\text{kg} / \text{N}\cdot\text{s/m} / \text{N/m}$ |
| $K_p / K_i / K_{df}$ | Impedance force-loop gains (1000 Hz) | `1.50 / 90.0 / 0.002` | $- / \text{s}^{-1} / \text{s}$ |
| $f_s / \zeta_s$ | Fundamental cylindrical slosh frequency / damping | `3.56 / 0.045` | $\text{Hz} / -$ |

---

## 4. Simulation Results & Engineering Analysis / 仿真结果分析

All numerical results below are directly reproduced via `python scripts/run_all.py` and verified automatically via `pytest`.

### 4.1 Scenario 1 — Chapter 87 Jiading 160 km/h Comparison ($\mu = 0.32$)

![Fig 01: Jiading 160 km/h Comparison](../figures/fig01_jiading_160kph_comparison.png)

| Metric / 指标 | Zero-Ring 1.0 Active (1000 Hz) | No Zero-Ring Baseline (Human Only) |
| :--- | :---: | :---: |
| Peak Lateral Deviation $\max\|Y\|$ | **`0.1793 m`** (`~0.18 m`) | `2.1757 m` (**Lane Departed**) |
| Final Lateral Deviation $\|Y(4.5\text{ s})\|$ | **`0.1079 m`** (converging) | `2.0244 m` |
| Peak Yaw Rate $\max\|r\|$ | **`0.0395 rad/s`** | `0.1737 rad/s` (4.4× higher) |
| Peak Sideslip Angle $\max\|\beta\|$ | **`0.718 deg`** | `2.167 deg` |
| Peak Healthy-Wheel Utilization $\max \rho$ | **`0.731`** (strictly inside limit) | `0.923` (FL near saturation) |
| Minimum 3-Wheel Residual Margin | **`35.8%`** | `24.9%` |
| Max Friction-Circle Violation | **`0.00 N`** (`<= mu*Fz`) | `0.00 N` (`<= mu*Fz`) |
| 3.5 m Lane Departure (`|Y| > 1.75 m`) | **`False`** | **`True`** |

**Physical Interpretation**: At $160\text{ km/h}$ ($44.44\text{ m/s}$), a $280\text{ ms}$ human reaction delay covers $12.4\text{ m}$ of uncontrolled travel while FR carcass drag and scrub-radius pull accelerate clockwise yaw. In the unassisted baseline, when the driver belatedly counter-steers, the sole healthy front tire (FL) on $\mu = 0.32$ wet oil-film + crushed ice approaches saturation and the car drifts $2.18\text{ m}$ off centerline, crossing the $1.75\text{ m}$ lane edge. With Zero-Ring 1.0 enabled, $3\text{ ms}$ fault detection immediately commands regenerative braking on FL & RL (`~ -160 to -200 N·m`) paired with positive drive on RR (`~ +250 N·m`), neutralizing the yaw impulse before heading error accumulates and keeping peak lateral deviation at **`0.1793 m`** while preserving `35.8%` friction-circle headroom.

### 4.2 Scenario 2 — Chapter 80 Finland 140 km/h Over-Limit Stress Test ($\mu = 0.14$)

![Fig 02: Finland 140 km/h Friction Circle Saturation](../figures/fig02_finland_140kph_friction_circle.png)

| Metric / 指标 | Observed Value / 实测仿真值 | Physical Meaning / 物理意义 |
| :--- | :---: | :--- |
| Boundary Supervisor State | **`FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST`** | Deterministic over-limit protection (`*`) |
| Alarm Trigger Timestamp | **`t = 0.715 s`** (`215 ms` post-fault) | Debounced 25 ms confirmation |
| Peak 3-Wheel Utilization $(\rho_{\text{FL}}, \rho_{\text{RL}}, \rho_{\text{RR}})$ | **`(1.000, 0.988, 0.894)`** | Healthy tires pinned onto unit circle |
| Min Mean Residual Friction Margin | **`4.16%`** | Adhesion headroom collapsed |
| Max Yaw-Moment Authority Deficit | **`1724.5 N·m`** | Demand physically exceeds 3-wheel polytope |
| Early Deceleration Speed Reduction | **`140.0 -> 122.94 km/h`** | Active longitudinal kinetic-energy shedding |
| Max Friction-Circle Violation | **`0.00 N`** (`-6.444e-7 N`) | Zero violation of $\sqrt{F_x^2+F_y^2} \le \mu F_z$ |

**Physical Interpretation**: On $\mu = 0.14$ black ice, total vertical load across the three healthy corners supports at most $\sim 1.58\text{ kN}$ of combined tire shear force. When the gale crosswind gust ($-20.5\text{ m/s}$ peak) and FR blowout act simultaneously, even infinite control bandwidth cannot manufacture additional adhesion. As shown in Fig. 02(a1)–(a3), FL and RL trace directly onto the crimson unit circle $\rho = 1.00$ without crossing it, opening a `1724.5 N·m` yaw authority deficit (Fig. 02(c)). Zero-Ring 1.0 cleanly recognizes the physical boundary and executes `EARLY_DECEL_REQUEST`, proving quantitatively why **Professor Lin (林教授)** placed the applicability boundary asterisk `*` on this envelope.

### 4.3 Scenario 3 — Volume IV Cup #37 Five-Finger sEMG-Impedance Control

![Fig 03: Cup #37 Force Control](../figures/fig03_cup37_force_control.png)

| Metric / 指标 | Closed-Loop sEMG-Impedance | Open-Loop sEMG Baseline |
| :--- | :---: | :---: |
| Steady-Hold Mean Clamping Force | **`2.4201 N`** | `2.5291 N` |
| Steady-Hold Force Fluctuation (Peak-to-Peak) | **`0.0783 N`** (`< 0.1 N`) | `1.4043 N` |
| Max Absolute Tracking Error $\max\|F - F_{\text{ref}}\|$ | **`0.0339 N`** (`< 0.1 N`) | `0.8407 N` |
| RMS Tracking Error | **`0.0110 N`** | `0.1942 N` |
| Peak Clamping Force (Buckling Limit `2.78 N`) | **`2.4615 N`** (margin `+0.3185 N`) | `2.9716 N` (**Buckled**) |
| Steady / Max Cup Wall Indentation (`< 2.55 mm`) | **`1.76 / 1.80 mm`** (杯壁微凹停住) | `6.85 / 8.42 mm` (Crushed) |
| Peak Rim Water Rise (Freeboard `9.0 mm`) | **`3.55 mm`** (margin `+5.45 mm`) | `34.07 mm` (**Overflowed**) |
| Final Outcome (`Buckled / Slipped / Spilled`) | **`False / False / False`** (零洒水) | **`True / True / True`** |

**Physical Interpretation**: Although causal filtering strips 50 Hz mains hum and motion artifacts from raw sEMG, stochastic MUAP envelope ripple plus forearm/shoulder tremor (`4.8–7.3 Hz`, `0.24–0.32 mm` displacements) still push an open-loop torque-proportional bionic hand straight past $F_{\text{buckle}} = 2.78\text{ N}$, snapping through the collapsed paper wall to `8.42 mm` indentation and overflowing the 9/10 warm water cup. Closing a 1000 Hz tactile-force admittance-impedance loop allows the five fingers to yield compliantly against residual-limb micro-tremors, keeping peak-to-peak contact force ripple to **`0.0783 N` (`< 0.1 N`)** and locking cup wall indentation cleanly at **`1.76 mm`** with zero spill.

---

## 5. 虚构设定与现实物理边界说明 / Fictional Setting vs. Real-World Physical Boundaries

本仓库严格区分《零点（ZERO-POINT）》的文学叙事框架与现实工程物理边界：

1. **车队、人物与场景属于文学虚构（Fictional Canon）**：
   - 景行零点车队（`Jingxing Zero-Point Racing (#77)`）、嘉定第 87 章与芬兰第 80 章实测剧情、第四卷林越与 37 号薄壁纸杯桥段以及 **Professor Lin (林教授)** 审定边界 `*` 均为《零点（ZERO-POINT）》小说设定；本仿真库旨在以严谨的工程力学模型为读者与研究者提供可交互、可验证的物理直觉，而非宣称存在已量产或已通过车规认证的商业控制器。
2. **现实汽车动力学与容错控制的真实物理极限（Real-World Automotive Limits）**：
   - **不可突破摩擦圆**：无论控制频率为 `1000 Hz` 还是更高，轮胎-路面接触斑的最大合力严格受制于 $\sqrt{F_x^2 + F_y^2} \le \mu F_z$。当路面附着系数极低（如黑冰 $\mu \approx 0.10\text{--}0.15$）或侧风/离心载荷过大时，任何扭矩矢量系统都无法凭空创造抓地力，**提前降速（Early Deceleration）**是唯一符合物理定律的安全策略。
   - **建模简化假设**：本库采用平面 3-DOF ＋ 四轮转动 ＋ 准静态载荷转移与各向同性联合滑移魔术公式，未显式建模高阶悬架运动学（弹性运动学 K&C）、轮胎热衰减/冰面水膜相变、转向柱高频非线性迟滞以及真实车载 CAN/FlexRay 通信丢包；实际实车开发还需在六自由度多体模型、硬件在环（HIL）台架与封闭冰面试验场开展充分标定。
   - **附着系数在线估计难点**：仿真中控制器已知路面 $\mu$ 估计值；在现实湿滑油膜与碎冰交替路面，实时高精度估计 $\hat{\mu}$ 与轮胎侧向力 $\hat{F}_y$ 本身即是车辆状态估计领域极具挑战的前沿课题，估计误差会直接缩小可用稳定域（进一步印证林教授标注适用边界 `*` 的工程必要性）。
3. **现实肌电仿生手与精密力控的工程边界（Real-World Prosthetics Limits）**：
   - 现实穿戴式肌电假肢的电极阻抗漂移、出汗导致的肌电信号衰减、接受腔残肢软组织顺应性以及低成本指尖触觉传感器的漂移与滞环，都会显著增加微牛-毫牛级力控的工程实现难度。本模型通过显式引入肌电乘性噪声、50 Hz 工频、残肢震颤、肩部微冲击与触觉传感噪声来体现核心控制矛盾，揭示“为何必须引入高带宽闭环导纳-阻抗力控，而非依赖开环 sEMG 比例控制”，但不代表实际临床假肢硬件可直接套用单一简化参数。

---

*Prepared for the ZERO-POINT (《零点》) Open Simulation Archive — Jingxing Zero-Point Racing (#77) · [https://zp77book.github.io/](https://zp77book.github.io/)*
