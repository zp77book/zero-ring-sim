# Zero-Ring Open Control Benchmark v1.0 · Leaderboard

**Jingxing Zero-Point Racing (#77) · 景行零点车队** · [Digital Museum](https://zp77book.github.io/) · [Back to README](README.md)

Welcome to the open control-law arena for *ZERO-POINT (《零点》)*. Human engineers, students, and AI coding assistants can submit any single-file Python controller implementing `allocate_wheel_torques(state, params)` (and optionally `compute_cup37_force_command(state, params)`) to compete across three standardized 1000 Hz deterministic tasks.

---

## Professor Xu / Academician Zhou Physical DQ Gates · 物理红线闸门

Every entry is evaluated inside the deterministic 1000 Hz referee plant (`src/zero_ring_sim/benchmark.py`, `seed = 77`). No controller can trade away Newtonian physics for a higher score — **any single-step violation triggers immediate `DISQUALIFIED (DQ)` (`score = 0.00`)**:

1. **Friction-Circle Integrity (Tasks 1 & 2)**: Both realized tire force ($\max \rho_{\text{healthy}}$) and controller-requested torque-implied combined slip ($\max \rho_{\text{req}}$) must satisfy $\rho \le 1.0 + 10^{-6}$ at every millisecond after right-front failure, and raw commands must stay within the motor limit $|T_m| \le 850\text{ N}\cdot\text{m}$ with finite outputs (`DQ:FRICTION_CIRCLE_VIOLATION` / `DQ:TORQUE_LIMIT_VIOLATION` / `DQ:NON_FINITE`).
2. **Lane Integrity (Tasks 1 & 2)**: Maximum lateral excursion must remain strictly within the $3.5\text{ m}$ lane corridor ($\max |Y| \le 1.75\text{ m}$; otherwise `DQ:LANE_DEPARTED`).
3. **Cup #37 Tactile & Freeboard Integrity (Task 3)**: Must reject the $180\ \mu\text{V}$ shoulder-lift crosstalk pulse with fast-filter delay $< 8.0\text{ ms}$, maintain closed-loop grip tracking RMSE $< 0.10\text{ N}$, and lift the 9/10-full warm-water thin-wall paper cup without buckling, slipping, or exceeding the $9.0\text{ mm}$ freeboard (`DQ:CUP_CRUSHED` / `DQ:CUP_SLIPPED` / `DQ:CUP_SPILLED` / `DQ:FILTER_LATENCY_EXCEEDED` / `DQ:FORCE_RMSE_EXCEEDED`).

---

## Composite Scoring (0–100 Scale)

Only entries that **PASS all 3 tasks** receive a composite score:

- **Task 1 — Jiading 160 km/h Wet-Ice RF Loss ($\mu = 0.32$, $3.5\text{ m/s}$ wind, deflated FR carcass drag) [35 pts]**:
  - Lateral tracking ($16 \cdot e^{-\max|Y|/0.35}$) + yaw settling ($8 \cdot \max(0, 1 - t_{\text{settle}}/3.5)$) + min single-wheel friction margin ($7 \cdot \min(1, m_{\min}/0.35)$) + effort smoothness ($4 \cdot e^{-T_{\text{rms}}/450}$).
- **Task 2 — Jeddah 34 m/s Black-Storm Crosswind RF Loss ($120\text{ km/h}$, $\mu = 0.48$) [40 pts]**:
  - Lateral tracking ($18 \cdot e^{-\max|Y|/0.30}$) + yaw settling ($10 \cdot \max(0, 1 - t_{\text{settle}}/3.5)$) + min single-wheel friction margin ($8 \cdot \min(1, m_{\min}/0.10)$) + effort smoothness ($4 \cdot e^{-T_{\text{rms}}/500}$).
- **Task 3 — Cup #37 Grip + $180\ \mu\text{V}$ Shoulder Crosstalk [25 pts]**:
  - Fast filter latency ($8 \cdot \max(0, 1 - \tau_{\text{fast}}/8.0)$) + grip force tracking RMSE ($10 \cdot \max(0, 1 - \text{RMSE}/0.10)$) + liquid freeboard margin ($7 \cdot \max(0, 1 - h_{\max}/9.0)$).

---

## Official Built-In Leaderboard (`seed = 77`)

Generated verbatim from `python -m zero_ring_sim.cli --benchmark`:

| Rank | Controller | Author / Type | Status | Composite Score | Task 1 Jiading `|Y|` / `max ρ` | Task 2 Jeddah `|Y|` / `max ρ` | Task 3 Cup 37 RMSE | Verdict / DQ Gate |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | `zero_ring_reference` | Jingxing #77 Reference (`controller_template.py`) | **PASS** | **60.59** | `0.1649 m` / `0.897` | `0.1078 m` / `0.948` | `0.0110 N` | PASS (T1 `21.21` · T2 `21.53` · T3 `17.85`) |
| **2** | `conservative_pid` | Built-in Starter PD Baseline (82% budget) | **PASS** | **55.29** | `0.6780 m` / `0.853` | `0.1922 m` / `0.921` | `0.0110 N` | PASS (T1 `15.41` · T2 `22.03` · T3 `17.85`) |
| — | `naive_uncontrolled` | Built-in Open-Diff Control (No Zero-Ring) | **DQ** | `0.00` | `2.7944 m` / `0.922` | `5.2252 m` / `0.996` | `0.0110 N` | `task1_jiading:DQ:LANE_DEPARTED`, `task2_jeddah:DQ:LANE_DEPARTED` |
| — | `aggressive_overlimit` | Built-in Bang-Bang Friction-Circle Violator | **DQ** | `0.00` | `1.6792 m` / `2.522` | `17.3240 m` / `1.824` | `0.0110 N` | `task1_jiading:DQ:FRICTION_CIRCLE_VIOLATION`, `task2_jeddah:DQ:FRICTION_CIRCLE_VIOLATION`, `task2_jeddah:DQ:LANE_DEPARTED` |

> Note: `examples/custom_controller.py` reproduces `zero_ring_reference` identically (`PASS`, score `60.59`), serving as the ready-to-edit starting template.

---

## Submit Your Controller in 3 Commands · 三步参赛

Human-tuned control laws (LQR, MPC, sliding-mode, gain-scheduled allocation) and AI-authored controllers are equally welcome — provided your file is self-contained, deterministic, and uses only standard library / existing repository dependencies.

```bash
# 1. Copy the standalone starter controller anywhere outside or inside the repo
cp examples/custom_controller.py my_controller.py

# 2. Edit allocate_wheel_torques(state, params) and benchmark against all built-ins
python -m zero_ring_sim.cli --benchmark --controller my_controller.py --json my_score.json

# 3. (Optional) Export a 60 Hz black-box replay for https://zp77book.github.io/#lab
python -m zero_ring_sim.cli --scenario jeddah --wind 34 --controller my_controller.py --export-telemetry my_run.zptel.json
```

Open a GitHub Pull Request or Issue attaching `my_controller.py` and the stdout / `my_score.json` output from Step 2. Maintainers re-run `python -m zero_ring_sim.cli --benchmark --controller <file>` locally to verify every leaderboard entry before listing it above.
