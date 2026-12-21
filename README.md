# zero-ring-sim

**《零点（ZERO-POINT）》官方配套开源动力学与控制仿真仓库**  
**Official Open-Source Dynamics & Control Simulation Suite for *ZERO-POINT (《零点》)***

[![License: MIT](https://img.shields.io/badge/License-MIT-FF5A1F.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-58A6FF.svg)](pyproject.toml)
[![Team #77](https://img.shields.io/badge/Team-Jingxing%20Zero--Point%20Racing%20(%2377)-0D1117.svg)](https://zp77book.github.io/)

- **车队 / Team**: Jingxing Zero-Point Racing (#77) / 景行零点车队
- **官方主页 / Official Homepage**: [https://zp77book.github.io/](https://zp77book.github.io/)
- **边界审定致敬 / Boundary Tribute**: Professor Lin (林教授) — Applicability Boundary `*`
- **工程技术报告 / Technical Report**: [docs/ZP-TR-01_Technical_Report.md](docs/ZP-TR-01_Technical_Report.md)

---

## 工程原则 / Engineering Philosophy

**硬核克制、绝不玄学（Hardcore, Restrained, Zero Mysticism）**。  
本仓库使用纯 Python（`NumPy`、`SciPy`、`Matplotlib`）构建可一键复现的非线性动力学与闭环控制仿真，严格遵守轮胎联合滑移摩擦圆极限（$\sqrt{F_x^2 + F_y^2} \le \mu F_z$）与薄壁壳体屈曲力学。当外界扰动超越物理附着极限时，“零环 1.0”绝不违背物理定律，而是确定性触发 `FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST` 边界告警并请求提前减速。

Built with lightweight, reproducible pure Python (`NumPy`, `SciPy`, `Matplotlib`), this repository enforces real combined-slip tire friction-circle limits ($\sqrt{F_x^2 + F_y^2} \le \mu F_z$) and thin-wall shell mechanics. When adhesion limits are exceeded, Zero-Ring 1.0 never invents grip — it deterministically raises `FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST` and commands early speed reduction.

---

## 核心仿真结果一览 / Key Simulation Results

### 1. 嘉定 160 km/h 湿滑油膜碎冰实测复现（第 87 章，$\mu = 0.32$）
**Chapter 87 Jiading Wet Oil-Film & Crushed Ice Benchmark ($v_0 = 160\text{ km/h}, \mu = 0.32$, FR Fault @ $t = 0.50\text{ s}$)**

- **开启零环 1.0（1000 Hz 剩余三轮扭矩矢量分配）**：最大横向偏差 **`0.1793 m`**（稳定收敛至 `0.1079 m`），最大横摆角速度 `0.0395 rad/s`，剩余三轮最大摩擦圆利用率 `0.731`（保留 `35.8%` 附着裕度），零越界。
- **无零环基线（同等 280 ms 人工延迟反打）**：最大横向偏差 **`2.1757 m`**，甩出 3.5 m 标准测试车道（`> 1.75 m` 半宽）。

![Jiading 160 km/h Comparison](figures/fig01_jiading_160kph_comparison.png)

### 2. 芬兰 140 km/h 极低附着强侧风超界压力测试（第 80 章，$\mu = 0.14$）
**Chapter 80 Finland Beyond-Boundary Stress Test ($v_0 = 140\text{ km/h}, \mu = 0.14$ + Strong Crosswind Gust)**

- 剩余三轮（FL/RL/RR）触及物理摩擦圆上限（峰值 $\rho_{\text{FL}} = 1.000, \rho_{\text{RL}} = 0.988, \rho_{\text{RR}} = 0.894$，平均残余裕度跌至 `4.16%`，横摆力矩缺口 `1724.5 N·m`），于 $t = 0.715\text{ s}$ 确定性触发 **`FRICTION_CIRCLE_SATURATED -> EARLY_DECEL_REQUEST`** 并主动减速（`140.0 -> 122.94 km/h`），致敬 **Professor Lin (林教授)** 标出的适用边界 `*`。

![Finland 140 km/h Friction Circle Saturation](figures/fig02_finland_140kph_friction_circle.png)

### 3. 37 号薄壁纸杯五指肌电仿生手阻抗力控闭环（第四卷，九分满温水）
**Volume IV Cup #37 Thin-Wall Paper Cup 5-Finger sEMG-Impedance Control (9/10 Warm Water)**

- 在临界压溃力（`2.78 N`）与动态防滑下限（`~2.09 N`）构成的 `~0.71 N` 极窄窗口内，1000 Hz 导纳-阻抗闭环控制器有效抑制 sEMG 噪声与前臂/肩部微扰动：
  - 稳态接触力峰峰值波动 **`0.0783 N`（`< 0.1 N`）**，最大跟踪误差 `0.0339 N`，RMS `0.0110 N`；
  - 杯壁弹性微凹稳定停住于 **`1.76 mm`**（`< 2.55 mm` 屈曲折痕阈值）；
  - 液面最大抬升 `3.55 mm < 9.0 mm` 自由干舷，实现 **“杯壁微凹停住、零洒水”**；开环 sEMG 基线则压溃纸杯并洒水。

![Cup #37 Force Control](figures/fig03_cup37_force_control.png)

---

## 快速复现 / Quickstart

### 1. 安装依赖 / Install Dependencies

```bash
pip install -r requirements.txt
# Optional editable install:
pip install -e ".[dev]"
```

### 2. 一键运行全部仿真并生成图表 / Run All Benchmarks & Generate Figures

```bash
python scripts/run_all.py
```

生成的 300 dpi 暗色主题论文级图表与指标归档输出至 `figures/`：
- `figures/fig01_jiading_160kph_comparison.png`
- `figures/fig02_finland_140kph_friction_circle.png`
- `figures/fig03_cup37_force_control.png`
- `figures/simulation_metrics.json`

### 3. 运行自动化物理边界单元测试 / Run Unit Tests

```bash
pytest
```

---

## 仓库结构 / Repository Structure

```text
zero-ring-sim/
├── docs/
│   └── ZP-TR-01_Technical_Report.md          # ZP-TR-01 中英双语摘要＋公式推导＋边界说明报告
├── figures/
│   ├── fig01_jiading_160kph_comparison.png   # 嘉定 160 km/h 轨迹/横摆/扭矩矢量对比图
│   ├── fig02_finland_140kph_friction_circle.png  # 芬兰 140 km/h 三轮摩擦圆饱和与越界告警图
│   ├── fig03_cup37_force_control.png         # 37 号纸杯 sEMG-阻抗力控与零洒水验证图
│   └── simulation_metrics.json               # 自动化复现指标归档
├── scripts/
│   └── run_all.py                            # 一键运行全部场景与出图脚本
├── src/
│   └── zero_ring_sim/
│       ├── __init__.py
│       ├── vehicle_dynamics.py               # 模块 A：3-DOF+四轮非线性动力学 & 零环 1.0 容错分配
│       ├── cup37_control.py                  # 模块 B：37 号纸杯 sEMG 滤波与导纳-阻抗力控闭环
│       └── plotting.py                       # 论文级暗色主题出图模块 (#0D1117 / 钛银 / #FF5A1F)
├── tests/
│   └── test_scenarios.py                     # pytest 物理边界与指标断言测试集
├── LICENSE                                   # MIT License
├── pyproject.toml
└── requirements.txt
```

---

## 许可与声明 / License & Disclaimer

Released under the [MIT License](LICENSE). This repository is an open-source educational and companion engineering simulation for the novel *ZERO-POINT (《零点》)* ([https://zp77book.github.io/](https://zp77book.github.io/)). See Section 5 of [`docs/ZP-TR-01_Technical_Report.md`](docs/ZP-TR-01_Technical_Report.md) for a rigorous separation between fictional narrative settings and real-world automotive / prosthetics physical limits.
