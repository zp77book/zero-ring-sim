# zero-ring-sim

[![Simulation CI](https://github.com/zp77book/zero-ring-sim/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/zp77book/zero-ring-sim/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-58A6FF?logo=python&logoColor=white)](pyproject.toml)
[![MIT license](https://img.shields.io/badge/License-MIT-D29922)](LICENSE)
[![DOI](https://zenodo.org/badge/github/1504443027.svg)](https://doi.org/10.5281/zenodo.25485491)
[![Digital museum](https://img.shields.io/badge/ZERO--POINT-Digital_Museum-FF5A1F?labelColor=0D1117)](https://zp77book.github.io/)

**Jingxing Zero-Point Racing (#77) · 景行零点车队**

《零点（ZERO-POINT）》官方开源仿真仓库 · Official engineering companion to *ZERO-POINT*

[English](#english) · [中文](#中文) · [Quickstart](#quickstart) · [Results](#results) · [Notebooks](#notebooks) · [ZP-TR-01](docs/ZP-TR-01_Technical_Report.md) · [JSON](figures/simulation_metrics.json)

## English

After the right front fails, how much force can the other three tires still deliver? How tightly can a prosthetic hand hold a paper cup before the wall buckles? Five numerical experiments explore those limits. Each chart is regenerated from a time integration or a grid of paired integrations.

**Version 4.0 (Dual-Core Digital Twin)** introduces `crates/zero-ring-core`, a single-source-of-truth 1000 Hz Rust physics kernel compiled to **both** a native Python extension (`PyO3` -> `zero_ring_sim._rust_core`) and a `111 KB` WebAssembly module (`wasm32-unknown-unknown`) powering the live F1 SIL laboratory at [zp77book.github.io/#lab](https://zp77book.github.io/#lab). All pure-Python reference implementations remain intact (`backend="python"`), achieving tight IEEE-754 agreement (`≤ 2.3e-14` on reported benchmark scalars; see [ZP-TR-01 §7](docs/ZP-TR-01_Technical_Report.md#7双核同源实现与跨端一致校验--dual-core-rustwasmpython-parity)) against Rust PyO3 and Browser WASM, while automated CI regression tests in `tests/test_rust_python_parity.py` intentionally enforce wider cross-platform assertion tolerances (`rel < 1e-4` on full time-series, `rel < 1e-3` on attenuation dB, `abs < 1e-6 s` on alarm times).

## 中文

右前轮失效后，剩下三条轮胎还有多少抓地力？仿生手要托住一杯温水，防滑和压瘪杯壁之间还差多少牛顿？五组实验保留成功和失败的轨迹，可以从原始状态量重新核算每个结果。

**仓库 v4.0（双核数字孪生架构）** 引入单一真理源 Rust 物理内核 `crates/zero-ring-core`，一套 1000 Hz 代码同时编译为本地 Python 原生扩展（`PyO3` → `zero_ring_sim._rust_core`）与 `111 KB` 浏览器 WebAssembly 引擎（驱动官网 [zp77book.github.io/#lab](https://zp77book.github.io/#lab) 实时四轮极坐标摩擦圆与 2D 边界相图），同时完整保留可读性极高的纯 Python 参考源码（`backend="python"`）：默认基准标量三端实测相对误差 `≤ 2.3e-14`（详见 [ZP-TR-01 第 7 节](docs/ZP-TR-01_Technical_Report.md)），而自动化回归套件 `tests/test_rust_python_parity.py` 为兼容不同平台/架构与数学库舍入差异有意放宽断言容差（全轨迹 `rel < 1e-4`、串扰衰减 dB `rel < 1e-3`、告警时刻 `abs < 1e-6 s`）。

## Architecture · 双核同源架构

```text
                    crates/zero-ring-core (Rust 1000 Hz SSOT)
                    ├── rng.rs      Bit-exact NumPy PCG64 + Ziggurat
                    ├── vehicle.rs  10-state RK4 Pacejka + 3WD WLS Allocator
                    ├── storm.rs    Jeddah 34 m/s Crosswind + 2D Envelope Scanner
                    └── cup37.rs    sEMG IIR + 180 uV Canceller + Impedance Loop
                         │                                     │
          feature="python" (PyO3/maturin)         feature="wasm" (wasm-bindgen + wasm-opt -Oz)
                         ▼                                     ▼
        zero_ring_sim._rust_core (.pyd/.so)        web-museum/src/wasm/ (111 KB .wasm)
        (auto-accelerated; pure Python fallback)   (100% offline #lab & #cup real-time SIL)
                         │                                     ▲
                         └─── CLI --export-telemetry ──────────┘
                              run.zptel.json (zptel/v1.0, 60 Hz)
```

## Mod Your Own Controller & Drag-and-Drop Replay · 40 行魔改控制律与黑匣子回放

只需要将 [`src/zero_ring_sim/controller_template.py`](src/zero_ring_sim/controller_template.py)（或纯标准库独立示例 [`examples/custom_controller.py`](examples/custom_controller.py)）复制到任意目录，修改其中的单个函数 `allocate_wheel_torques(state, params) -> (t_fl, t_fr, t_rl, t_rr)`（约 40 行），即可在仓库外任意路径直接通过 `--controller` 跑出你自己的 1000 Hz 三轮分配算法并拖入官网与官方零环 1.0 幽灵车同屏飙车：

Copy [`src/zero_ring_sim/controller_template.py`](src/zero_ring_sim/controller_template.py) (or the standalone stdlib-only [`examples/custom_controller.py`](examples/custom_controller.py)) anywhere outside the repo, edit `allocate_wheel_torques(state, params)` (~40 lines), and export a `zptel/v1.0` black-box file:

```bash
# 1. Optional: build native Rust PyO3 accelerator (works in pure Python too!)
maturin develop --release --manifest-path crates/zero-ring-core/Cargo.toml --features python

# 2. Run custom wind/speed/grip or your own standalone controller & export 60 Hz telemetry
zero-ring-sim --scenario jeddah --v0 120 --mu 0.48 --wind 40 --export-telemetry examples/jeddah_custom_40ms.zptel.json
zero-ring-sim --scenario jeddah --wind 34 --controller my_controller.py --export-telemetry my_run.zptel.json
# Also callable via module entry point:
python -m zero_ring_sim.cli --scenario jeddah --wind 34 --controller my_controller.py --export-telemetry my_run.zptel.json

# 3. Run Rust vs Pure Python regression parity suite (benchmark scalars <= 2.3e-14; CI uses wider cross-platform tolerances)
pytest -v tests/test_rust_python_parity.py
```

把生成的 `.zptel.json` 直接拖进 [https://zp77book.github.io/#lab](https://zp77book.github.io/#lab) 底部黑匣子区，或点击官网的「启动真 Python 魔改沙盒 (Pyodide)」在浏览器里直接改写 Python 实时对比。

Drag any exported `.zptel.json` into [https://zp77book.github.io/#lab](https://zp77book.github.io/#lab) (100% local, zero upload) — or launch the on-demand Pyodide Live Python Sandbox right in the browser to race against the official Rust/WASM ghost car.

## Quickstart

### Native wheel · 无需安装 Rust

在新的虚拟环境中使用常规 CPython 3.10+。从 [GitHub Releases](https://github.com/zp77book/zero-ring-sim/releases) 选择与系统和 **Python 解释器架构**匹配的 `.whl`，下载到当前目录或复制附件链接。每个包都带有 Python 参考实现和 `zero_ring_sim._rust_core`。安装后默认优先使用 Rust。

Use a fresh virtual environment with standard CPython 3.10+. Choose an asset for your interpreter architecture. Each `cp310-abi3` wheel includes both backends. No Rust compiler or source checkout is needed.

| Platform · 平台 | Wheel filename suffix · 文件名后缀 |
| --- | --- |
| Linux (glibc) | `manylinux…x86_64.whl` or `manylinux…aarch64.whl` |
| Windows x64 | `win_amd64.whl` |
| macOS Intel / Apple Silicon | `macosx…x86_64.whl` / `macosx…arm64.whl` |

安装 [v4.0.1](https://github.com/zp77book/zero-ring-sim/releases/tag/v4.0.1) 时，Windows x64 用户可任选下列一条命令。Linux 和 macOS 用户请复制对应平台的 Wheel 链接。

For v4.0.1 on Windows x64, choose **one** command below. On Linux or macOS, use the matching wheel URL from the release.

```bash
# Local download
python -m pip install --only-binary=:all: ./zero_ring_sim-4.0.1-cp310-abi3-win_amd64.whl

# Direct release URL
python -m pip install --only-binary=:all: "https://github.com/zp77book/zero-ring-sim/releases/download/v4.0.1/zero_ring_sim-4.0.1-cp310-abi3-win_amd64.whl"
```

验证原生后端并运行一次仿真。Verify the native backend and run a scenario.

```bash
python -c "import zero_ring_sim as z; assert z.HAS_RUST_CORE; print(z.__version__, 'Rust enabled')"
zero-ring-sim --scenario cup37 --output-dir figures
```

[Native wheels](.github/workflows/release-wheels.yml) 支持在 Actions 中手动试跑。解压对应平台的 artifact 后安装其中的 `.whl`。只有推送与包版本匹配的 `v*` 标签，且五个平台全部通过安装与对照测试，才会发布到 GitHub Releases。

Manual runs produce downloadable ZIP artifacts only. Extract the wheel before installation. A matching version tag publishes the tested wheels and the native source archive (`.tar.gz`, requires Rust to build) after all five jobs pass.

### From source · 源码安装

在仓库根目录、已激活的 Python 虚拟环境内运行。Run in a virtual environment from the repository root. CI targets Python 3.11 and 3.12.

```bash
python -m pip install -e ".[dev,notebooks]"
python scripts/run_all.py
pytest -v
```

只运行仿真和测试可安装 `.[dev]`。首次出图前请安装中文字体，例如 Windows 的微软雅黑或 Linux 的 `fonts-noto-cjk`。

For a lighter installation, use `.[dev]`. Install a CJK font before rendering the bilingual figures.

可编辑安装默认使用 setuptools，纯 Python 路径无需 Rust。若已安装 Rust，可在同一虚拟环境中编译本地扩展。

The editable install works with Python alone. To build the optional extension from the checkout with Rust installed, run

```bash
python -m pip install "maturin>=1.16,<2"
maturin develop --release --manifest-path crates/zero-ring-core/Cargo.toml --features python
```

```bash
zero-ring-sim --scenario jeddah --output-dir figures
python scripts/run_all.py --scenario cup37
```

`--scenario` accepts `all` (default), `jiading`, `finland`, `cup37`, `jeddah` and `envelope`. The installed CLI defaults to `./figures`. The script defaults to the repository’s `figures/` directory. A single scenario updates its PNG and its own JSON entries. A full run replaces the metrics archive.

## Results

**默认参数下的数值结果 · Simulated results**　[原始指标 / Machine-readable metrics](figures/simulation_metrics.json)

| Experiment · 实验 | Conditions · 输入 | Reference · 对照 | Computed result · 结果 |
| --- | --- | --- | --- |
| [01 Jiading](#01-jiading) | 160 km/h · μ = 0.32 | 人工修正 / driver peak 2.1757 m | 峰值 / peak **0.1793 m**, final 0.1079 m |
| [02 Finland](#02-finland) | 140 km/h · μ = 0.14 | 车道半宽 / half-width 1.75 m | **0.715 s** 告警，降至 122.94 km/h，仍越线 / departed |
| [03 Cup 37](#03-cup-37) | 225 mL · 9 mm freeboard | 开环溢出 / open-loop spill | **0.0783 N** peak-to-peak, 3.551 mm rise, no spill |
| [04 Jeddah](#04-jeddah) | 120 km/h · μ = 0.48 · 34 m/s | 人工修正 / driver peak 5.2251 m | 峰值 / peak **0.1078 m**, final 0.0118 m |
| [05 Operating envelope](#05-operating-envelope) | 3 winds × 56 μ × 21 speeds | 3,528 paired cases | **2,241** stable · **250** decel and settle · **1,037** outside |

### 01 Jiading

嘉定湿滑油膜与碎冰。两组驾驶员均延迟 280 ms。右前轮在 0.50 s 失效后，先求三轮平均再沿时间取最小值得 **35.81%**。最吃力单轮仅剩 **26.93%**。

The minimum three-wheel average and the worst single tire answer different questions. Panel (d) reports both. The single-wheel margin equals 1 − max ρ over healthy wheels after the failure.

![嘉定 160 km/h · Trajectory, excursion, yaw rate and individual wheel torques](figures/fig01_jiading_160kph_comparison.png)

### 02 Finland

芬兰黑冰与阵风。左前轮峰值利用率达到 1.0000，横摆力矩缺口峰值 **1,724.50 N·m**。发出 `EARLY_DECEL_REQUEST` 后，横移仍达到 **8.9985 m**。

The warning requests a speed reduction. Even with that intervention the vehicle leaves the lane. The three peak tire utilizations are 1.0000, 0.9884 and 0.8940, at potentially different instants.

![芬兰 140 km/h · Combined tire forces, remaining margin and yaw deficit](figures/fig02_finland_140kph_friction_circle.png)

### 03 Cup 37

[纸杯源码 / Cup control](src/zero_ring_sim/cup37_control.py) · [交互实验 / Notebook](notebooks/02_cup37_semg_impedance.ipynb)

初始水面距杯沿 9 mm。开环 **34.069 mm** 是忽略溢出后失水的理论等效抬升，杯子已经洒水。闭环试验中，提杯及保持段平均夹力 2.4201 N，最大跟踪误差 0.0339 N。

A calibrated reference electrode reduces a synthetic 180 μV shoulder spike to a 2.777 μV peak residual. The fast filter’s energy-centroid delay is **3.293 ms**. The separate 4 Hz envelope filter has **56.267 ms** DC group delay. The sub-8 ms target applies only to the fast channel.

![37 号纸杯 · Synthetic sEMG, force corridor, wall indentation and freeboard](figures/fig03_cup37_force_control.png)

### 04 Jeddah

吉达 34 m/s 基准横风叠加湍流。4.5 s 窗口内，横摆角速度绝对值从峰值 0.07151 降至 0.00053 rad/s。单独将基准风速提高到 **60 m/s**，系统在 **0.540 s** 告警，横移达到 **7.2414 m**。

固定车辆风扰，改用 16 组导航噪声，未定锚融合方案每百米漂移的均值为 **4.021 m**，样本标准差为 **0.200 m**。32 km 终点误差中位数从纯里程与惯导的 2,268.95 m 降至融合并定锚后的 **52.19 m**。定锚需要辨认已测绘地标，单独收到预警无法定位。

On the default 32 km run (seed 77), unanchored gear and pace-note fusion drifts **4.315 m RMS per 100 m**. One time-stamped warning matched to a surveyed landmark at 14.2 km cuts the final position error from 1,364.23 m to **18.88 m**. Odometry alone ends 2,463.11 m off. The landmark provides the position information.

![吉达黑风暴 · Lane departure, yaw and energy, signed torques and navigation uncertainty](figures/fig04_jeddah_34ms_crosswind.png)

### 05 Operating envelope

对应第 79 章林教授病房一角发问与第 81 章闭门评审折起的非对称收敛边界页，以及周院士当场要求把越界曲线从附图前移至摘要首页、由林越亲笔写下「适用边界 *」的工程准则。80–180 km/h、μ = 0.10–0.65，三档侧风，每格使用相同阵风积分两次。黄色 250 格在告警、降速后回稳。忽略减速请求的对照也全部回稳，其中 230 格执行减速后增大了单轮末态裕度。另有 5 格只有忽略减速请求才通过末态验收。

Grounded in Professor Lin’s Ch. 79 ward-corner inquiry (and the asymmetric convergence boundary page he folded in Ch. 81) alongside Academician Zhou’s Ch. 81 closed-review directive to move the failure curve from the appendix onto Page 1 of the abstract — where Lin Yue hand-wrote `"适用边界*"`. The red cells fail at least one finite-window check. Of 1,037 such cells, **758** cross the lane line. In **858** the instantaneous external lateral load exceeds even the total tire-force budget at some point. Those two counts overlap. Open markers project the original Jiading and Finland cases onto nearby wind slices. The filled Jeddah marker is on its actual slice.

![适用边界 · Paired numerical sweeps at 0, 18 and 34 m/s](figures/fig05_operating_envelope_phase.png)

## Notebooks

两个文件都已嵌入运行结果。Open on GitHub or run `jupyter lab` after the full installation.

- [01 · Vehicle dynamics / 车辆动力学与边界](notebooks/01_zero_ring_vehicle_dynamics.ipynb) — 运行首个代码单元后，末尾沙盒可单独修改 `v0`、`mu`、`wind_ms`。Change the inputs and rerun the last cell for a fresh trajectory.
- [02 · Cup 37 / 肌电与阻抗控制](notebooks/02_cup37_semg_impedance.ipynb) — 调整抬肩尖峰、震颤、注水比例和夹力。Inspect the injection, residual, timing and closed-loop replay.

## Repository

```text
zero-ring-sim/
├── crates/zero-ring-core/      Rust 1000 Hz SSOT (WASM + PyO3)
├── src/zero_ring_sim/
│   ├── _backend.py             Auto Rust/Python backend selector
│   ├── vehicle_dynamics.py     Jiading and Finland · 联合滑移
│   ├── cup37_control.py        sEMG and grasp · 纸杯
│   ├── jeddah_storm.py         Crosswind and navigation · 吉达
│   ├── operating_envelope.py   Paired parameter sweeps · 相图
│   ├── controller_template.py  40-line moddable controller plugin · 魔改模板
│   ├── telemetry.py            zptel/v1.0 black-box protocol · 黑匣子协议
│   ├── plotting.py             300 dpi charts · 出图
│   └── cli.py                  Installed command · 命令行
├── examples/                   custom_controller.py & jeddah_custom_40ms.zptel.json
├── scripts/run_all.py          Source-tree entry point
├── notebooks/                  Executed experiments
├── figures/                    PNGs and simulation_metrics.json
├── docs/                       ZP-TR-01
├── tests/                      Physics, Rust/Python parity, CLI
└── .github/workflows/ci.yml    Rust + Python 3.11/3.12 + Maturin CI
```

## Scope

车队、人物和赛段情境取自小说。输入为建模假设，仿真结果只适用于约定的模型和时间窗。四电机独立驱动属于小说中的原型车设定。模型没有验证真实赛车或医疗器械的安全性。

The team and scenarios are fictional. These simulations use synthetic inputs, idealized sensing and simplified physics. They provide no vehicle certification, clinical validation or guarantee of safe operation. See [assumptions and derivations](docs/ZP-TR-01_Technical_Report.md). Code released under the [MIT License](LICENSE).
