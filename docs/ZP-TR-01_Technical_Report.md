# ZP-TR-01 · Zero-Ring 1.0 and Cup 37

**故障后的三轮力矩分配、横风适用边界与肌电夹持控制**

**Three-wheel allocation, crosswind limits and sEMG grasp control**

| 文档 / Document | 版本与入口 / Edition and sources |
| --- | --- |
| Release | [zero-ring-sim v4.0.0](../README.md) · Dual-Core Rust/WASM + PyO3 + Python · Zero-Ring 1.0 |
| Archive | Jingxing Zero-Point Racing (#77) · 景行零点车队 · [数字典藏馆](https://zp77book.github.io/) |
| Boundary review | Academician Zhou (周院士, Ch. 81 Page 1 abstract directive; Lin Yue wrote `适用边界*`) & Professor Lin (林教授, Ch. 79 ward inquiry & Ch. 81 folded boundary page) |
| Computations | [Vehicle notebook](../notebooks/01_zero_ring_vehicle_dynamics.ipynb) · [Cup notebook](../notebooks/02_cup37_semg_impedance.ipynb) · [Numerical results](../figures/simulation_metrics.json) |

## 摘要 / Abstract

嘉定 160 km/h 右前轮失效，控制组横向偏移峰值为 **0.1793 m**。把三条健康轮胎的平均剩余附着当成最吃力单轮的储备，会把 26.93% 高估成 35.81%。在芬兰黑冰工况中，控制器虽于 0.715 s 请求减速，横移仍超出 1.75 m 的车道半宽。吉达 34 m/s 基准风下，三轮分配将峰值横移从 5.2251 m 降至 0.1078 m。把基准风增至 60 m/s，车辆再次越线。

纸杯实验分别检查信号采集、指尖力控与自由液面。抬肩脉冲试验记录到 3.293 ms 快滤波器能量质心延迟。提杯及保持段夹力峰峰值为 0.0783 N。开环越过 9 mm 杯口后继续积分，只用来量化失效程度。

**English abstract.** The first two vehicle experiments integrate wheel rotation and planar motion. The Jeddah model replaces wheel spin with bounded longitudinal traction, couples aerodynamic side force into yaw and replays the post-impact segment inside a 32 km navigation experiment. A paired sweep of 3,528 points distinguishes the occurrence of a deceleration request from recovery attributable to it. Of 250 cases that slow and settle, all 250 also settle in the matched run without additional braking. The separate prosthesis experiment reports front-end timing and force ripple independently, and distinguishes overflow from an unconstrained free-surface estimate. All results are synthetic.

## 1　实验约定 / Reproduction and conventions

在仓库根目录的虚拟环境中执行以下命令。`all` 从头运行全部积分，图表不读取上一次的 PNG 或 JSON。单跑时，`--output-dir` 可以隔离调参结果。

```bash
python -m pip install -e ".[dev,notebooks]"
python scripts/run_all.py --scenario all
pytest -v
```

| 实验 | 入口 | 记录范围 | 关键输入 |
| --- | --- | --- | --- |
| 嘉定 / Jiading | `jiading` | 4.5 s · 1 ms | 160 km/h，μ = 0.32，稳态风 −3.5 m/s |
| 芬兰 / Finland | `finland` | 4.5 s · 1 ms | 140 km/h，μ = 0.14，0.35–0.80 s 内按半余弦从 −5 过渡到 −20.5 m/s |
| 37 号纸杯 / Cup 37 | `cup37` | 6 s · 1 ms | 225 mL，初始干舷 9 mm，目标夹力 2.42 N |
| 吉达 / Jeddah | `jeddah` | 4.5 s · 1 ms，另有 32 km · 10 m | 120 km/h，μ = 0.48，基准风幅 34 或 60 m/s |
| 适用边界 / Envelope | `envelope` | 7,056 次独立状态积分 | 21 个入场速度 × 56 个附着系数 × 3 档风 × 2 种策略 |

随机试验默认种子 77。相图所有格点共享同一条标准化阵风记录，便于比较。数值表在输出时舍入，区域判断使用未舍入的状态。每条曲线上的 1 ms 是仿真采样间隔，程序对实际墙钟耗时没有实时性承诺。

### 1.1　坐标、载荷与运动 / Coordinates and loads

车身向前为 x，向左为 y，向上为 z，左转为正。轮序 FL、FR、RL、RR。车身纵横速度为 u、v，航向为 ψ，横摆角速度为 r。上标 B 表示将轮胎力按前轮转角旋回车身坐标。外力项包含空气作用、滚阻以及相应模型的坡度分量。

```math
\begin{aligned}
m(\dot u-rv)&=\sum_i F^B_{xi}+F_{x,e}\\
m(\dot v+ru)&=\sum_i F^B_{yi}+F_{y,e}\\
I_z\dot r&=\sum_i(x_i F^B_{yi}-y_i F^B_{xi})+M_e\\
\dot X&=u\cos\psi-v\sin\psi,\qquad \dot Y=u\sin\psi+v\cos\psi,\qquad \dot\psi=r
\end{aligned}
```

| 物理参数 / Parameter | 数值 / Value |
| --- | --- |
| 质量 m、横摆惯量 Iz | 1,420 kg，2,180 kg·m² |
| 质心距前、后轴，轴距 | 1.32 m，1.43 m，2.75 m |
| 前、后轮距，质心高，滚动半径 | 1.64 m，1.64 m，0.44 m，0.33 m |
| 轮侧扭矩上限，滚阻系数 | ±850 N·m，0.012 |
| 重力加速度，空气密度 | 9.81 m/s²，1.225 kg/m³ |
| 风阻面积、下压力面积、前轴下压力份额 | 0.68 m²，1.25 m²，45% |
| 侧力参考面积、压力中心前移量 | 2.05 m²，0.24 m |
| 驾驶员反应滞后，转向时间常数 | 280 ms，45 ms |
| 最大转角，转角变化率上限 | 0.22 rad，0.45 rad/s |
| 右前轮故障时刻、车道半宽 | 0.500 s，1.75 m |

全局横风 w 向右为负。把风速转入车身坐标后，定义相对空气速度、动压和下压力。

```math
\begin{aligned}
u_a&=u-w\sin\psi,\qquad v_a=v-w\cos\psi,\qquad U_a=\sqrt{u_a^2+v_a^2}\\
q&=\tfrac12\rho_a U_a^2,\qquad
F_{x,a}=-\tfrac12\rho_a(C_d A) u_a U_a\\
F_{y,a}&=q A_f C_{Y,\max}\sin(2\beta_a),\qquad M_a=x_{cp}F_{y,a}\\
F_d&=\tfrac12\rho_a(C_L A)\max(u_a,0)^2
\end{aligned}
```

嘉定和芬兰用侧力系数峰值 1.28。来流角由 −vₐ 和纵向速度绝对值计算，纵向分母至少 1 m/s。吉达采用独立的侧力标定，见第 4 节。

### 1.2　两个裕度 / Two headroom measures

健康轮集合 H 在右前轮失效后取 FL、RL、RR。对每个采样点使用轮胎坐标中的实际合力，包括执行器滞后和轮胎非线性带来的偏差。

```math
\begin{aligned}
\rho_i(t)&=\frac{\sqrt{F_{xi}^2+F_{yi}^2}}{\mu F_{zi}}\le1\\
m_{\rm avg}&=\min_{t\ge t_f}\left(1-\frac{1}{3}\sum_{i\in H}\rho_i(t)\right)\\
m_{\rm single}&=1-\max_{t\ge t_f,\,i\in H}\rho_i(t)
\end{aligned}
```

- **Min Avg Margin** 对应 `min_avg_margin`。嘉定与芬兰 JSON 保留 v1 的四位小数别名 `min_residual_margin`。
- **Min Single-Wheel Margin** 对应 `min_single_wheel_margin`。它不大于平均裕度的最小值。三个车轮各自的峰值不一定同时发生。
- `max_friction_violation_N` 只记录正超限量。嘉定、芬兰另存 `max_signed_force_excess_N`，保留原先合力减预算的有符号最大值。测试对各采样点使用 10⁻⁸ N 绝对容差。

## 2　嘉定与芬兰 / Combined slip and yaw allocation

[vehicle_dynamics.py](../src/zero_ring_sim/vehicle_dynamics.py) · [图 01](../figures/fig01_jiading_160kph_comparison.png) · [图 02](../figures/fig02_finland_140kph_friction_circle.png)

### 2.1　四轮转动与载荷转移

平面三自由度之外逐轮积分角速度。健康轮转动惯量为 1.25 kg·m²，粘性阻尼系数为 0.12 N·m·s/rad。以轮心速度在轮胎轴上的投影 uᵢ、vᵢ 计算滑移。

```math
\begin{aligned}
J_w\dot\omega_i&=T_i-R F_{xi}-b_w\omega_i\\
\begin{bmatrix}u_i\\v_i\end{bmatrix}
&=\begin{bmatrix}\cos\delta_i&\sin\delta_i\\-\sin\delta_i&\cos\delta_i\end{bmatrix}
\begin{bmatrix}u-r y_i\\v+r x_i\end{bmatrix}\\
\kappa_i&=\frac{R\omega_i-u_i}{\max(|u_i|,2)},\qquad
\alpha_i=-\operatorname{atan2}(v_i,\max(|u_i|,2))
\end{aligned}
```

驱动模型使用 3 ms 等效扭矩滞后。车身状态和轮速使用四阶 Runge–Kutta，每个控制步内保持轮载、风速、转角和更新后的电机力矩不变。纵横加速度经 20 ms 一阶滤波后计算准静态载荷转移。令 L 为轴距、h 为质心高，前轴滚转刚度份额 k = 0.52。左轮取负号，右轮取正号。

```math
\begin{aligned}
F_{zf}&=\tfrac12(mg l_r/L+0.45 F_d-m\bar a_x h/L)\mp k m\bar a_y h/t_f\\
F_{zr}&=\tfrac12(mg l_f/L+0.55 F_d+m\bar a_x h/L)\mp(1-k)m\bar a_y h/t_r
\end{aligned}
```

此处 t 下标 f、r 表示前后轮距。代码逐轮设置 10 N 数值下限，无法据此研究车轮离地。纵向滑移率限在 ±1.5，侧偏角在取正切前限在 ±1.1 rad。归一化组合滑移及 Pacejka 轮胎力为

```math
\begin{aligned}
\mathbf{s}_i&=(\kappa_i/0.10,\tan\alpha_i/\tan(0.10)),\quad s_i=\|\mathbf{s}_i\|\\
f(s)&=\sin\{C\arctan[Bs-E(Bs-\arctan(Bs))]\}\\
\mathbf F_i&=\mu F_{zi}\,f(s_i)\,\mathbf{s}_i/s_i,\quad \mathbf F_i(0)=0
\end{aligned}
```

B = 2.65，C = 1.40，E = 0.40。正弦项限制合力幅值。失效时右前半轴驱动立即断开，轮胎以 15 ms 时间常数转入胎体拖滞模型，残余侧向力为健康模型的 8%，拖滞上限为该轮附着预算的 92%。胎体力再次按摩擦圆限制。基线与控制组承受相同的转向冲击。

### 2.2　故障隔离与控制分配

故障确认耗时 3 ms。控制器的观测延迟与离线统计的故障起点分开。人类驾驶员的转向输入均取自滞后 280 ms 的状态。未启用控制器时，故障后车辆滑行并依靠转向修正。

零环以 12 ms 一阶观测器估计非分配力矩。进入三轮模式后，反馈与扰动补偿共同给出目标。分配器预留 6% 的合力预算。

```math
\begin{aligned}
M^*&=\operatorname{clip}(-K_r r-K_\psi\psi-K_\beta\beta-K_Y\bar Y-K_v\dot Y-0.65\hat M_d,-4500,4500)\\
L_i&=\min\left(T_{\max}/R,\sqrt{\max(0,(0.94\mu F_{zi})^2-F_{yi}^2)}\right)
\end{aligned}
```

横移反馈限幅 ±2 m。按式中顺序，五项反馈增益为 10,500、31,000、8,200、4,000、1,900，采用 SI 单位。令 fᵢ 是待分配的纵向力，目标是在左右差动力矩、总纵向力和轮胎均衡之间取舍。

```math
\begin{aligned}
\min_{\mathbf f}\ &w_M(-\mathbf y^\top\mathbf f-M^*)^2+
w_F(\mathbf 1^\top\mathbf f-F^*)^2+
w_b\sum_{i\in H}\left(\frac{f_i}{\max(L_i,25)}\right)^2\\
&|f_i|\le L_i,\quad f_{\rm FR}=0
\end{aligned}
```

权重分别为 1、0.04 和 80,000。每步固定 25 轮坐标下降。轮侧扭矩经过滑移率反馈和限幅，故障确认之前的指令无法经断开的右前轴传递。滑移保护在滑移率绝对值超过 0.08 后介入，实际利用率仍可能越过分配器的 0.94 预算线。轮胎实际合力始终由轮胎模型决定。

### 2.3　何时放弃保速 / Boundary supervision

忽略总纵向力目标，令左右轮取最有利的力矩符号，得到当前分配器能提供的乐观上界。它包含安全折减与电机上限。

```math
M_{\rm avail}=\sum_{i\in H}|y_i|L_i,\qquad
\Delta M=\max(0,|M^*|-M_{\rm avail})
```

以下条件任一成立，计时器增加一个步长。全部不成立时，以半速退回到零。累计至 25 ms 后锁存 `FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST`。

1. 峰值利用率至少 0.93，平均剩余裕度不超过 0.14。
2. 至少两轮利用率达到 0.93，且力矩缺口至少 160 N·m。
3. 力矩缺口至少 320 N·m，且峰值利用率不低于 0.88。

告警后纵向加速度目标为 −0.85 μg，反馈优先抑制横摆和侧滑。实际减速度受可用预算限制。

| 数值积分 / Numerical result | 嘉定人工修正 | 嘉定零环 | 芬兰零环 |
| --- | ---: | ---: | ---: |
| 峰值横移绝对值 / m | 2.1757 | 0.1793 | 8.9985 |
| 末态横移绝对值 / m | 2.0244 | 0.1079 | 8.9985 |
| 横摆角速度峰值 / rad·s⁻¹ | 0.1737 | 0.0395 | 0.0480 |
| 健康轮峰值利用率 | 0.922828 | 0.730693 | 1.000000 |
| 三轮平均最小裕度 | 24.86% | 35.81% | 4.16% |
| 最吃力单轮最小裕度 | 7.72% | 26.93% | 约 0% |
| 终速 / km·h⁻¹ | 137.17 | 135.23 | 122.94 |
| 越线 | 是 | 否 | 是 |

芬兰 FL、RL、RR 分别达到 1.0000、0.9884、0.8940。0.715 s 发出告警，力矩缺口峰值 1,724.50 N·m。即使部分轮胎还有余量，轮位与力臂也限制了这些余量能转换出的横摆力矩。

## 3　37 号纸杯 / sEMG, grasp and spill

[cup37_control.py](../src/zero_ring_sim/cup37_control.py) · [图 03](../figures/fig03_cup37_force_control.png) · [Notebook 02](../notebooks/02_cup37_semg_impedance.ipynb)

### 3.1　电极串扰与滤波延迟 / Electrical crosstalk

合成信号采样率 1 kHz。用五次最小急动度曲线调制 25–320 Hz 的带限噪声载波，加入 50 Hz 工频、基线噪声和与两次手臂微动同步的运动伪迹。幅度 1 个单位对应 1 mV。原有开闭环基准共用同一合成记录。

```math
s(t)=a(t)\xi(t)+0.22\sin(100\pi t+0.4)+\epsilon(t)+m_{\rm art}(t)
```

另设同步参考电极。校准时合成 1 s 纯抬肩记录，用参考通道当前值和过去两帧估计三抽头通路。测试时冻结拟合系数。假定参考电极没有自主前臂信号，参考通道噪声为 1 μV RMS。

```math
\begin{aligned}
X_{n,:}&=(x_n,x_{n-1},x_{n-2})\\
\hat h&=\arg\min_h\|Xh-y_{\rm cal}\|_2^2\\
\hat s&=y_{\rm mix}-X_{\rm test}\hat h
\end{aligned}
```

在 3.20 s 附近叠加峰值 180 μV 的串扰。整个记录中，校正信号相对注入前基准的残差峰值为 2.777 μV，幅度抑制 36.23 dB。将校正记录重新送入力控仿真，提杯及保持段夹力峰峰值为 0.07833 N，无溢出。

快通道串联 50 Hz 陷波器（Q = 30）和 20–400 Hz Butterworth 带通（原型阶数 4）。对其单位冲激响应 g 截取 3 s，计算能量质心。随后整流，除以半正态均值因子，再由 4 Hz 二阶低通提取包络。两项延迟的定义不同。

```math
\tau_{\rm fast}=\frac{\sum_n n\,g[n]^2}{f_s\sum_n g[n]^2},\qquad
\tau_{\rm env}(0)=-\frac{1}{f_s}\left.\frac{d\,\arg H_{\rm LP}(e^{j\omega})}{d\omega}\right|_{\omega=0}
```

快通道得到 **3.293 ms**，慢包络低通的直流群延迟为 **56.267 ms**。8 ms 指标仅对应前者。两项均未计入电极硬件、通讯与肌腱执行器的实际延迟。闭环用进一步低通至 1.2 Hz 的信号作不超过 ±0.012 N 的意图修正，快速夹力调节来自触觉反馈。

### 3.2　夹持窗口与薄壁屈曲 / Force window

| 输入 / Input | 数值 / Value |
| --- | --- |
| 空杯与温水质量 | 0.005 kg + 0.225 kg |
| 杯高、干舷、握持区等效半径 | 90 mm、9 mm、36 mm |
| 指腹摩擦系数、目标单侧法向力 | 0.58、2.42 N |
| 屈曲力、临界压入、杯壁阻尼 | 2.78 N、2.55 mm、12 N·s/m |
| 生理震颤频率、位移尺度 | 4.8 Hz、7.3 Hz，0.24 mm |
| 两次机械扰动 | 3.20 s 时 +0.32 mm，4.65 s 时 −0.28 mm |
| 触觉噪声、传感滞后、肌腱时间常数 | 0.004 N RMS、2 ms、4 ms |
| 虚拟质量、阻尼、回中刚度 | 0.008 kg、6.0 N·s/m、3.5 N/m |
| 力反馈比例、积分、测量微分增益 | 1.50、90 s⁻¹、0.002 s |

拇指施加法向力 F，食指至小指按 35%、30%、20%、15% 分担对侧同等合力。双侧总静摩擦上限为 `2 μ_f F`。1.30–2.40 s 将杯子提起 0.14 m，令 u 为这段动作的归一化时间。竖向加速度含附加震颤。

```math
z=0.14(10u^3-15u^4+6u^5),\qquad
F_{\min}=\frac{m\max(0,g+a_z)}{2\mu_f}
```

最不利时防滑下限为 **2.10294 N**，到屈曲力只剩 **0.67706 N**。用临界位移处静态力等于屈曲力、切线刚度为零这两个条件，解出屈曲前的杯壁模型。

```math
F_w=k_1\delta-k_3\delta^3+c\dot\delta,\qquad
k_1=\frac{3 F_b}{2\delta_c},\quad k_3=\frac{k_1}{3\delta_c^2}
```

达到临界压入量或屈曲力就记录不可逆折痕。折后分支使用 0.55 倍屈曲力作基值，增量刚度为初始刚度的 14%，阻尼为原值的 40%。该经验模型不在失去接触时产生拉力。

### 3.3　阻抗与液面 / Impedance and freeboard

误差 e 由参考力减触觉读数得到。测量微分经 3 ms 平滑以减轻参考力突变的影响。先半隐式更新虚拟速度与位移，再叠加平衡压入前馈，肌腱速度限幅为 0.065 m/s。

```math
M_d\ddot x+B_d\dot x+K_d x=K_p e+K_i\int e\,dt-K_{df}\widehat{\dot F}_{\rm meas}
```

液面取等效圆柱的一阶反对称模态，初始水深 81 mm，λ = 1.8412，阻尼比 0.045，固有频率约 3.56 Hz。腕部横向加速度和杯壁冲击激励波峰。压入量 δ 与垂直抬升都用米。

```math
\begin{aligned}
\omega_s^2&=\frac{\lambda g}{R_c}\tanh\left(\frac{\lambda h_0}{R_c}\right)\\
\ddot\eta+2\zeta_s\omega_s\dot\eta+\omega_s^2\eta
&=-\frac{2R_c\omega_s^2}{(\lambda^2-1)g}a_y
 +0.45\operatorname{clip}(\ddot\delta,-2.5,2.5)\\
\Delta h_{\rm eq}&=1.35\delta+3.8\max(0,\delta-\delta_c)+|\eta|
\end{aligned}
```

| 结果 / Result | 闭环 | 开环 |
| --- | ---: | ---: |
| 全程最大单侧夹力 / N | 2.4615 | 2.9716 |
| 最大压入量 / mm | 1.795 | 8.419 |
| 无约束等效抬升 / mm | 3.551 | 34.069 |
| 越过杯沿、屈曲、滑脱 | 均否 | 均是 |

从 1.30 s 到 6.00 s，闭环平均夹力 2.4201 N，峰峰值 0.0783 N，最大跟踪误差 0.0339 N，均方根误差 0.0110 N，平均压入 1.759 mm。闭环杯沿余量为 5.449 mm。

`rim_height_mm` 表示初始液面到杯口的 9.0 mm，`rim_crossed` 直接比较等效抬升与干舷。`spilled` 沿用保守判据，越过杯沿、屈曲或滑脱任一发生都判为失效。模型未扣除已溢出的水，`theoretical_unconstrained_water_rise_mm` 只能衡量超限程度，不能用于推算溢出体积或真实滞留水位。旧字段 `max_water_rise_mm` 与它同值。

## 4　吉达黑风暴 / Wind and impact

[jeddah_storm.py](../src/zero_ring_sim/jeddah_storm.py) · [图 04](../figures/fig04_jeddah_34ms_crosswind.png) · [Notebook 01](../notebooks/01_zero_ring_vehicle_dynamics.ipynb)

### 4.1　阵风、坡度与右前轮失效

第 93–98 章的局部动力学试验抽取末段一段直道。入场速度 120 km/h，沙砾等效附着系数 0.48。车身与转向参数见第 1 节。初始航向和转向角由四轮稳态侧风近似平衡求得，初始全局横向速度为零。比较组使用同一初始条件、相同的人类转向反馈、阵风和冲击。

湍流 ξ 是从零初态开始的离散 Ornstein–Uhlenbeck 过程，相关时间 0.18 s。W 为输入的风速幅值，ε 为独立标准正态扰动。纵坡角和横坡角由相同包络调制，尺度分别为 0.027 和 0.019 rad。

```math
\begin{aligned}
a&=\exp(-\Delta t/0.18),\qquad \xi_k=a\xi_{k-1}+\sqrt{1-a^2}\,\epsilon_k\\
p(t)&=\sin^2(\pi t/4.5),\quad w(t)=-W[1+0.11p(t)\xi(t)]\\
\theta&=0.027p(t)\sin(3.4t),\qquad \phi_c=0.019p(t)\sin(4.1t)
\end{aligned}
```

侧力系数峰值取 1.10。第 1 节的来流角取 atan2(−vₐ, |uₐ|)，应用二倍角公式，动压中的速度平方与三角函数的分母相消。故障点 t₀ = 0.50 s 另加右侧撞击的瞬态力矩，hₜ 为半轮距 0.82 m，有效碰撞质量 10 kg，衰减时间 45 ms，u₀ 用 m/s。

```math
\begin{aligned}
F_{y,a}&=-\rho_a A_f C_{Y,\max}|u_a|v_a,\qquad M_a=0.24F_{y,a}\\
M_{\rm hit}(t)&=-h_t m_{\rm eff}u_0\frac{e^{-(t-t_0)/\tau}}{\tau}\mathbf{1}_{t\ge t_0}
\end{aligned}
```

保留四个接地点。法向载荷取重力在路面法向的投影与下压力，按轴分配，不叠加第 2 节的动态载荷转移。故障后右前角在轮缘上被动承重，驱动力、制动力和侧向力全部归零。对照组失效后切至滑行。模型不推演随后轮毂解体或车身翻滚。

### 4.2　剩余三轮怎样分配正负力矩

吉达采用侧偏饱和曲线与理想限滑牵引伺服，省去独立轮速状态，使每条单车轨迹与批量网格共用同一求解器。令 Cᵢ 为健康轮的附着预算 μ Fz,i，失效角取零。轮胎侧向力优先，余下纵向预算保留 12% 的执行余量。

```math
F_{yi}=C_i\tanh(25\alpha_i),\quad
B_i=\sqrt{\max(0,C_i^2-F_{yi}^2)},\quad
L_i=\min(0.88 B_i,T_{\max}/R)
```

外部侧力包含气动与横坡重力项。以当前附着容量反解期望侧偏，补偿前轮转角，得到偏航修正需求。β 为质心侧偏角，δ 为前轮转角，CF 是前轴可用容量。

```math
\begin{aligned}
F_{\rm req}&=-F_{y,e}-m(2.3Y+2.6\dot Y),\quad C_\Sigma=\sum_i C_i\\
\varphi&=\frac{\operatorname{atanh}[\operatorname{clip}(F_{\rm req}/C_\Sigma,-0.94,0.94)]}{25}
-\delta C_F/C_\Sigma\\
M^*&=I_z[84(\beta+\varphi)-16r]-M_a
-l_f\cos\delta\,(F_{y,FL}+F_{y,FR})+l_r(F_{y,RL}+F_{y,RR})
\end{aligned}
```

左右纵向力分别为 Fᴸ 和 Fᴿ，两侧总预算为 L 和 Rᵦ。忽略分配时的小转角修正，力臂关系给出 D = Fᴿ − Fᴸ。先满足力矩差，再使纵向合力尽量接近保速或减速所需的目标值 F。两个箱约束的交集给出可行左侧力区间。

```math
\begin{aligned}
D&=\operatorname{clip}(M^*/h_t,-L-R_b,L+R_b)\\
a_L&=\max(-L,-R_b-D),\quad b_L=\min(L,R_b-D)\\
F^L&=\operatorname{clip}((F^*-D)/2,a_L,b_L),\qquad F^R=F^L+D
\end{aligned}
```

同侧按各轮预算占比分担。分配频率为 1,000 Hz，0.45 ms 是一阶电流响应的假设时间常数。在指令零阶保持下使用精确离散更新，再依照实时摩擦圆裁限接地力。车身积分保留前轮转角，用完整的轮胎力旋转与力臂更新牛顿–欧拉方程，时间推进采用 1 ms 显式前向步进。

```math
T_{k+1}=T_k+(1-e^{-\Delta t/\tau_I})(T^*_k-T_k),\qquad
F_{xi}=\operatorname{clip}(T_i/R,-B_i,B_i)
```

记录的轮侧扭矩为 R 乘以实际纵向力。失效后，标定组 FL、RL、RR 的范围分别为 −509.63 至 +70.76、−473.77 至 +72.58、+75.43 至 +473.69 N·m，FR 始终为零。负号表示再生方向，不计电池回收效率。

### 4.3　监控与越界反例 / Limits

若逐时刻最大轮胎利用率持续 40 个采样点达到 0.95，监督器锁存减速请求，净纵向轮胎力目标改为 −0.40 μmg。减速能否实现取决于分配后剩下的纵向力。用有能量量纲的李雅普诺夫候选函数记录瞬态。对惯性系 Y 方向另算外力缺口 Dᵧ。

```math
\begin{aligned}
V&=\tfrac12[m(\dot Y^2+(1.4Y)^2)+I_zr^2]\\
D_Y&=\max(0,|F_{x,e}\sin\psi+F_{y,e}\cos\psi|-\sum_i C_i)
\end{aligned}
```

外力含气动、滚阻及坡度分量。Dᵧ 为正时，即使各健康轮把整个摩擦圆预算用于抵消横向外力，此刻也无法维持零横向加速度。它与实际轮胎力超限是两种量。受持续风扰时 V 允许回升，末态衰减只用于有限时间判据，不构成全局稳定性证明。

| 指标 / Metric | 人工修正 34 m/s | 零环 34 m/s | 零环 60 m/s |
| --- | ---: | ---: | ---: |
| 阵风峰值 / m·s⁻¹ | 43.82 | 43.82 | 77.33 |
| 气动侧力峰值 / N | 3,700.38 | 3,885.34 | 6,398.66 |
| 气动偏航力矩峰值 / N·m | 888.09 | 932.48 | 1,535.68 |
| 最大横移绝对值 / m | 5.2251 | 0.1078 | 7.2414 |
| 末态横移绝对值 / m | 5.2251 | 0.0118 | 7.2414 |
| 横摆角速度峰值 / rad·s⁻¹ | 0.16309 | 0.07151 | 0.09087 |
| 末态横摆角速度绝对值 / rad·s⁻¹ | 0.00761 | 0.00053 | 0.04738 |
| V 峰值 → 末态 / J | 39,074.87 → 39,074.87 | 38.31 → 0.349 | 78,833.40 → 78,833.40 |
| 外力缺口峰值 / N | 0 | 0 | 1,022.14 |
| 越线 | 是 | 否 | 是 |

34 m/s 零环工况的峰值利用率为 0.94798，最吃力单轮尚余 5.20%。60 m/s 工况在 **0.540 s** 触发告警，终速降到 100.73 km/h，仍然越线。不同策略改变了车身姿态与相对来流，所以同一条风速记录可以产生不同的气动力峰值。

## 5　断联航位推算 / Dead reckoning and the 14.2 km fix

### 5.1　两类观测与误差状态

32 km 合成路线每 10 m 一步。这个试验估计沿路和横向的位置误差，单独保留第 4 节车辆相对局部道路中心的真实位移。两者单位相同，但参考系与含义不同。

采用五维误差状态，依次为纵向误差、横向误差、等效轮径比例偏差、小角度航向偏差及阵风状态。设步长 d = 10 m，步时 Δt = d/u。忽略更高阶的侧偏与尺度耦合，阵风造成的位移系数由半个加速度乘以步时平方得到。

```math
\begin{aligned}
x&=(e_\parallel,e_\perp,b_s,b_\psi,\xi)^\top,\quad x_{k+1}=A_kx_k+\nu_k\\
A_k&=\begin{bmatrix}
1&0&d&0&0\\
0&1&0&d&c_w\\
0&0&1&0&0\\
0&0&0&1&0\\
0&0&0&0&e^{-\Delta t/0.18}
\end{bmatrix}\\
c_w&=-0.5\,\rho_a A_f C_{Y,\max}\,u\,(0.11 W)\Delta t^2/m
\end{aligned}
```

| 建模假设 | 里程计与惯导 | 齿啸与路书节拍 |
| --- | ---: | ---: |
| 初始尺度偏差 | 0.070 | 0.001 |
| 初始航向偏差 / rad | 0.016 | −0.001 |
| 尺度、航向先验标准差 | 0.080，0.022 | 0.020，0.009 |
| 每步纵横位移噪声标准差 / m | 0.31，0.15 | 0.16，0.08 |
| 每步尺度、航向随机游走标准差 | 0.00014，0.00008 | 0.00006，0.00004 |

纯漂移组只使用第一列。节拍组将两路估计以 0.55 和 0.45 的权重融合，假定独立误差方差按权重平方相加。齿啸与路书提供的第二路里程和航向信息以偏差与噪声建模，未从录音解调转速。这两项权重是仿真输入。仅用表中的初始偏差，每百米的合成纵、横向偏差分别为 3.895 m 和 0.835 m，合计约 3.98 m。每次试验独立生成传感器噪声、地标观测误差和背景风，三种推算方案共用同一次试验的随机记录。

**耦合窗口。** 从距终点 2,600 m 处开始，按第 4 节控制组实际纵向车速积分，插值得到每个完整 10 m 区间的起止时刻。每步用实际气动侧力减去稳态侧风估计后积分，替换该步的随机风位移，避免同一阵风叠加两次。协方差保留风扰先验，按实际步时缩放位移系数。

```math
\int_{t_0}^{T}u(t)\,dt=d,\qquad
\Delta e_\perp=\int_{t_0}^{T}(T-t)\frac{F_{y,a}(t)+\rho_a A_f C_{Y,\max}u(t) W}{m}\,dt
```

默认工况重放 **29.400–29.520 km** 的 12 个完整区间，共 3.8042 s，平均车速 31.544 m/s，这些步的侧风残差贡献合计 −0.0287 m。其余路段继续按随机误差模型积分。4.5 s 车辆模型没有外推成全程实车轨迹。

### 5.2　定锚的假设 / What the pulse can tell us

单独一条气象预警无法提供二维位置。这里显式假设超窄带报文的独立时间戳能和 **14.2 km 已测绘地标**的通过事件匹配。只有匹配成功才更新一次，缺失该条件时参照未定锚组。观测矩阵 H 取出状态前两项，测量标准差为纵向 2.5 m、横向 1.5 m。用线性方程求增益并按 Joseph 形式更新协方差。

```math
\begin{aligned}
P^-&=A P^+_{\rm prev} A^\top+Q,\quad R=\operatorname{diag}(2.5^2,1.5^2)\\
K&=P^-H^\top(HP^-H^\top+R)^{-1}\\
x^+&=x^-+K(z-Hx^-)\\
P^+&=(I-KH)P^-(I-KH)^\top+KRK^\top
\end{aligned}
```

在仿真误差坐标中 z 只含地标观测误差。位置和偏差之间的互协方差允许这一次观测同时修正漂移趋势。此后没有新的绝对定位，协方差重新增长。

下表取车辆与导航默认种子 77，列出单次运行结果。

| 方案 | 全程二维 RMS / m | 终点二维误差 / m | 终点纵横 1σ / m |
| --- | ---: | ---: | ---: |
| 纯里程与惯导 / Odometry | 1,431.89 | 2,463.11 | 2,564.24 / 709.00 |
| 节拍融合，不定锚 / Cadence | 792.90 | 1,364.23 | 1,439.72 / 411.36 |
| 节拍融合，一次定锚 / Cadence + fix | 230.65 | **18.88** | **49.18 / 28.43** |

在定锚点，纵横标准差从同位置未定锚组的 638.27 / 181.82 m 收缩到 2.50 / 1.50 m。图 04(d) 的阴影是每个样本误差两侧的一倍模型标准差。未定锚融合组每百米增量 RMS 为 **4.315 m**。计算采用 320 个互不重叠的 100 m 区间，取两端误差向量之差。该局部统计不能作为全程绝对定位上界。

**噪声敏感性。** 固定车辆试验的故障窗口，分别用种子 0–15 重跑导航。逐次计算未定锚方案的每百米 RMS，16 次均值为 **4.021 m**，样本标准差为 **0.200 m**。纯里程与惯导的终点误差中位数为 2,268.95 m，节拍融合加一次定锚后为 **52.19 m**。后者在这 16 次对照中均较小。这里保持了相同的初始偏差、融合权重和地标识别条件，未覆盖地标误认或漏收。

## 6　适用边界 / * Operating Envelope

[operating_envelope.py](../src/zero_ring_sim/operating_envelope.py) · [图 05](../figures/fig05_operating_envelope_phase.png)

> **出处 / Provenance.** 第 79 章林教授在病房一角开启对控制律失效边界的追问，并在第 81 章闭门评审旁听席折起非对称收敛边界一页；同场闭门评审中，周院士用红蓝铅笔点在第一页，明确指示将越界曲线从附图前移写入摘要首页，林越随即在摘要上方亲笔写下「适用边界」并打上星号（`*`）。In Ch. 79 Professor Lin opened the ward-corner inquiry into out-of-envelope failure and folded the asymmetric convergence boundary page at the Ch. 81 closed review; at that review Academician Zhou directed that the out-of-bounds failure curve be moved from the appendix onto Page 1 of the abstract, where Lin Yue hand-wrote `"适用边界"` with an asterisk (`*`).

### 6.1　配对设计与分类

入场速度 80–180 km/h，每 5 km/h 一格。附着系数从 0.10 到 0.65，步长 0.01。侧风基准幅值分别为 0、18、34 m/s。每格都施加右前轮失效，使用与吉达单车相同的方程。两次积分都启用力矩矢量分配，唯一区别是是否执行减速请求。这里的对照与图 04 的纯驾驶员基线不同。

回稳判据要求从未越过 ±1.75 m，末态横移绝对值小于 0.25 m、末态横摆角速度绝对值小于 0.025 rad/s、末态最小轮胎裕度大于 10⁻⁸，且末态 V 不超过峰值的 10%。最后一项防止恰好在横摆过零时把振荡当成回稳。

| 编码 / Code | 分类 | 如何判定 |
| --- | --- | --- |
| `0 STABLE` | 绿色，稳定收敛 | 未报警，满足回稳判据，故障后最吃力单轮始终保有裕度 |
| `1 EARLY_DECEL_REQUEST` | 琥珀色，告警后降速回稳 | 触发告警，执行后末速低于入场和同初值对照末速，差值均大于 10⁻⁶ km/h，并满足回稳判据 |
| `2 OUTSIDE` | 红色，超出本试验适用边界 | 其余情况。另查离道、有限时域内未回稳和侧向外力缺口 |

图 05 使用未平滑的逐格分类。`slices[].region_rows` 按附着系数递增排列，每串字符从左至右按速度递增。嘉定、芬兰使用不同的轮胎模型及风速历史，图中空心标记只投影真实速度和 μ，标注各自实际基准风或峰值风。实心吉达点位于 120 km/h、0.48、34 m/s。

### 6.2　全网格实算 / Paired sweep results

| 风速 / m·s⁻¹ | 稳定 | 告警降速回稳 | 超界 | 车辆离道 | 曾出现横向外力缺口 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,158 | 4 | 14 | 0 | 0 |
| 18 | 746 | 138 | 292 | 180 | 243 |
| 34 | 337 | 108 | 731 | 578 | 615 |
| **合计** | **2,241** | **250** | **1,037** | **758** | **858** |

前三列互斥。最后两列属于可重叠的诊断。1,037 个红格中，有 279 个始终没有越线，但未通过全部回稳检查。858 个格点曾出现正侧向外力缺口，最大为 3,553.33 N。单步力不足不自动等于离道，持续时间、车辆惯性和已积累的横向速度同样影响结果。两策略逐轮实际合力最大正超限量均为 0 N。

**减速是否决定了结果？** 250 个琥珀格的对照组也全部回稳。执行请求后，末速相对对照组额外降低的中位数为 11.90 km/h，230 格的末态单轮裕度提高，全部琥珀格的裕度变化中位数为 +4.41 个百分点。本次扫描中，只有执行降速才能通过回稳判据的格点为 **0**。

**反例。** 另有 5 格仅在忽略减速请求时通过回稳判据。以 120 km/h、μ = 0.42、34 m/s 为例，两次均未离道，未额外制动时的末态能量占峰值 9.05%，制动后为 10.20%，略高于 10% 阈值。`counterexamples` 逐项列出坐标、横移与能量。可在 Notebook 01 末尾只改变 μ 复算。该判据对时间窗敏感，无法据此给出现实驾驶中的制动建议。

默认种子下，网格严重程度随车速和风速上升不减，随附着系数增大不升。测试直接检查未插值的数组。这个结论只覆盖本组离散输入。

## 7　双核同源实现与跨端一致校验 / Dual-core Rust/WASM/Python parity

v4.0 引入单一真理源 Rust 求解器 `crates/zero-ring-core`（含按位复现 NumPy `SeedSequence + PCG64 + 256-entry Ziggurat` 的无表随机数引擎与 SciPy 同系数 IIR 滤波器），一套源码同时编译为本地 Python 扩展 `zero_ring_sim._rust_core`（PyO3 `abi3-py310`）与 `113,689` 字节（`111.02 KB`）浏览器 WebAssembly 内核。所有纯 Python 参考代码完整保留（可通过 `backend="python"` 自由切换）。

| 校验项目 / Benchmark | Rust WASM | Rust PyO3 | Pure Python | `|WASM − PyO3|` | 相对误差 `|WASM − Py|` |
| --- | ---: | ---: | ---: | ---: | ---: |
| 嘉定 160 km/h 零环峰值 `|Y|` (m) | `0.17932020` | `0.17932020` | `0.17932020` | `1.11e-16` | `6.19e-16` |
| 芬兰 140 km/h 越界告警时刻 (s) | `0.71500000` | `0.71500000` | `0.71500000` | `0.00e+00` | `0.00e+00` |
| 吉达 34 m/s 零环峰值 `|Y|` (m) | `0.10780553` | `0.10780553` | `0.10780553` | `5.55e-17` | `2.57e-16` |
| 34 m/s 相图 1,176 格分类计数 | `[337, 108, 731]` | `[337, 108, 731]` | `[337, 108, 731]` | 完全一致 | 完全一致 |
| 37 号纸杯稳态夹力波动 P2P (N) | `0.07833090` | `0.07833090` | `0.07833090` | `0.00e+00` | `2.27e-14` |
| 37 号纸杯 180 μV 串扰抑制 (dB) | `36.23384286` | `36.23384286` | `36.23384286` | `0.00e+00` | `4.90e-15` |

**基准实测浮点一致度 vs. 自动化回归容差 / Measured benchmark agreement vs. automated test tolerances.** 上表记录的是默认基准标量在双核同源实算下达到的紧致 IEEE-754 浮点一致度（相对误差 `≤ 2.27e-14`，离散越界告警时刻与 1,176 格相图分类误差为 `0.00e+00`）。为了兼容不同操作系统、CPU 架构（`x86_64` / `aarch64`）、`libm` 数学库实现与 SIMD/FMA 融合乘加舍入差异，自动化回归测试 [`tests/test_rust_python_parity.py`](../tests/test_rust_python_parity.py) 对整段时域轨迹数组及派生指标有意采用更宽的断言容差（轨迹相对误差 `< 1e-4`、串扰衰减 dB 相对误差 `< 1e-3`、告警时刻绝对误差 `< 1e-6 s`）。The table above reports the tight IEEE-754 floating-point agreement measured on the default benchmark scalars (`≤ 2.27e-14` relative error, exact `0.00e+00` match on discrete alarm times and 1,176-cell envelope counts). By design, the automated regression suite [`tests/test_rust_python_parity.py`](../tests/test_rust_python_parity.py) enforces intentionally wider cross-platform assertion tolerances (`rel < 1e-4` on full time-series arrays, `rel < 1e-3` on attenuation dB, `abs < 1e-6 s` on alarm timestamps) so CI stays robust across OS, CPU architecture, `libm`, and FMA rounding variations.

命令行工具同步新增 `--v0`、`--mu`、`--wind`、`--controller`、`--backend` 与 `--export-telemetry` 参数，可将任意 1000 Hz 仿真与自定义控制律（[`controller_template.py`](../src/zero_ring_sim/controller_template.py) 或独立纯标准库示例 [`examples/custom_controller.py`](../examples/custom_controller.py)，均支持复制到仓库外任意路径独立传入 `--controller`）以 `zptel/v1.0` 协议导出为 60 Hz 黑匣子文件，拖入 [https://zp77book.github.io/#lab](https://zp77book.github.io/#lab) 与官方幽灵车同屏对比。

## 8　适用范围 / Scope

景行零点车队、人物与剧情来自《零点（ZERO-POINT）》。车辆采用书中四电机原型车的设定。模型假定可获得附着系数、轮载和风扰等状态，未包含轮胎温度、破损轮毂的三维运动、复杂悬架、通信时延和在线估计偏差。合成肌电与纸杯参数未做个体临床标定。每个场景提供一组可复算的工程假设。

**Reproducibility boundary.** Time histories are synthetic integrations. The 1 kHz control rate and 0.45 ms current time constant are modeled quantities. The navigation update depends on an independent landmark match. The short-window energy test gives no global stability guarantee. The code has no certification for driving, medical devices or clinical decisions.

[Return to the repository](../README.md) · [MIT](../LICENSE) · [Jingxing Zero-Point Racing (#77)](https://zp77book.github.io/)
