# 77 号战车的工程勘误与计算手记 / Behind the Math of Car No. 77

**作者手记 · Author's Engineering & Errata Notes — 大硕鼠 (Dashuoshu)**  
**Jingxing Zero-Point Racing (#77) · 景行零点车队** · [Digital Museum](https://zp77book.github.io/) · [Repository README](../README.md) · [ZP-TR-01 Technical Report](ZP-TR-01_Technical_Report.md)

---

## 缘起：为什么要为一部小说写开源仿真仓库 / Why Build an Open Simulation Companion for a Novel?

写《零点（ZERO-POINT）》之前，我一直很偏爱硬科幻与工程文学里的一个老传统：安迪·威尔（Andy Weir）在写《火星救援》之前，先自己写了一套计算霍曼转移与低推力轨道的程序；格雷格·伊根（Greg Egan）在写《正交》（*Orthogonal*）三部曲时，在正文之外把完整的物理推导、黎曼几何图示和开源说明直接摆在读者面前。

这么做不是为了把小说写得像教科书——恰恰相反，**正文应该把空间留给人的体温、呼吸、犹疑与赛段节奏**，而所有经得起推敲的方程、会撞墙的边界、以及算错又返工的草稿，都应该大大方方地摊在正文外面的桌子上，让任何愿意动手验证的读者、控制工程专业的学生，或者 AI 编程助手，都可以用 `pytest` 亲手把它跑一遍、挑一次刺。

Before writing *ZERO-POINT (《零点》)*, I admired a quiet tradition in hard science fiction: Andy Weir writing an orbital-mechanics simulator for *The Martian*, and Greg Egan publishing full companion physics notes and diagrams alongside *Orthogonal*. The point is never to turn a novel into a textbook. Rather, the story belongs to human pacing, pressure, and doubt — while the equations, failure envelopes, and messy self-corrections belong on an open table outside the text, where any reader, student, or coding agent can run the math and challenge every assumption.

---

## 一、四次被物理与叙事结构逼出来的真实返工 / Four Real Self-Corrections Driven by Physics & Structure

### 1. 拆掉轮毂电机，改回簧上独立四电机 / Dismantling In-Wheel Hub Motors → Sprung Independent Four-Motors

最早的初稿里，我一度想给 77 号原型车装最酷的「四轮轮毂电机」——字面上看，独立四驱、零传动轴损耗，写起来非常顺手。但真正把沙石和火山玄武岩赛段的垂向冲击算进簧下质量后，这个方案自己先垮了：每一只车轮端多出十几到二十公斤的簧下质量，在高速搓板路和尖锐玄武岩碎石上，避震筒根本拉不住车轮回弹，轮胎一离开地面，控制律算得再快也是对着空气输出扭矩。

于是我们推倒重来，把四台独立电机搬回副车架内部，通过等长半轴驱动四轮——**簧上独立四电机（inboard sprung-mass independent electric drive）**。它既保留了 1000 Hz 独立正/负扭矩矢量分配的能力，也把簧下惯量压回拉力赛段能承受的物理范围，同时还顺理成章地引出了第 87 章与第 96 章右前半轴断裂/失效后该角电机力矩瞬间归零的真实故障链。

An early draft gave Car #77 in-wheel hub motors. Once gravel washboard and volcanic basalt impacts were evaluated against unsprung mass, the layout collapsed: adding heavy motors directly inside the wheel hubs destroys tyre-road contact recovery over jagged bumps, leaving a 1000 Hz controller spinning tyres in mid-air. Moving the four motors inboard onto the sprung subframe via half-shafts preserved independent 1000 Hz torque vectoring while keeping unsprung inertia realistic — and naturally explained why a snapped right-front half-shaft drops that corner's motor torque cleanly to zero.

---

### 2. 删掉砂石赛段「修 ABS」，改写无 ABS 制动力分配与单轮点刹 / Removing Gravel-Stage ABS Repair → No-ABS Brake Bias & Single-Wheel Brake-Tap Assist

早期构思里曾出现过一段在砂石拉力赛段抢修 ABS 模块的戏。回头一查真实拉力赛规则和松散砂石路面物理就立刻脸红：高水平砂石拉力赛里不但禁用传统公路 ABS，而且在松散浮土上，适度锁死车轮在胎前堆起的「砂石楔（gravel wedge）」往往比防抱死点刹减速度更大。

这段情节被彻底删除，改成更符合真实拉力工程的**无 ABS 机械制动力分配（brake bias）调节与受控单轮点刹辅助回正**。写硬核工程故事最怕的不是写得不够炫，而是把公路车常识错安到拉力赛段上。

An early outline included an emergency gravel-stage ABS repair scene. Checking both rally regulations and loose-gravel braking mechanics quickly ruled it out: conventional road ABS is banned in top-tier rally categories, and on loose gravel a brief wheel lock builds a deceleration-aiding gravel wedge. That scene was cut and replaced with mechanical brake-bias adjustment and deliberate single-wheel brake-tap yaw assistance.

---

### 3. 重算吉达 SS14 赛段计时：斯滕伯格 `30:00` → `28:28` 对 77 号 `29:32` / Recalculating Jeddah SS14: Stenberg `28:28` vs. `#77` `29:32`

这一处是全书算得最狠、改得最痛快的一次数学勘误。初版草稿里我随手把对手斯滕伯格（Stenberg）的 SS14 赛段用时估成了大约 `30:00`，让 77 号几乎是「顶着黑风暴反超赢下赛段」。但只要把两辆车的发车间隔（10 分钟）和风暴前沿推进速度摆到同一条时间轴上，就会发现斯滕伯格在 `14:35:00` 发车，前 `22 km` 几乎跑在风暴到来之前的干净路面上，根本不可能慢到 `30:00`！

按真实路段速度重新核账之后，时间表反而变得比初稿更有宿命感：

| 车组 / Crew | 发车时刻 Start | 冲线时刻 Finish | 赛段结构 / Stage Breakdown | SS14 成绩 Stage Time | 与前 13 赛段储蓄核算 / Overall Bank |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **Stenberg（斯滕伯格）** | `14:35:00` | `15:03:28` | `22 km` 晴朗路面（`12:00`）＋ `10 km` 风暴边缘（`16:28`） | **`28:28`** | SS14 追回 **`+64 s`** |
| **Jingxing #77（徐越 / 罗骁）** | `14:45:00` | `15:14:32` | `29 km` 深入风暴核心；`26:38`（距终点 `2,600 m`）右前爆胎，缺气保用/轮毂硬撑 `2,500 m`，`29:29`（距终点 `100 m`）轮毂断裂 | **`29:32`** | SS1–SS13 领先储蓄 `72 s` − SS14 净输 `64 s` ＝ **总成绩险胜 `8 s`** |

这个重算还意外接通了全书首尾最深的一道结构镜像——**第 19 章龙游雨雾赛段**，徐越与罗骁在无视线状态下盲开 `1.8 km` 用时 `1m55s`，赛段净输 `35 s` 才勉强守住 `P2`；到了终点吉达 SS14，77 号同样没有靠「神迹反超」，而是靠前十三赛段攒下的 `72 s` 银行本金，在单段净输 `64 s` 之后，以 `8 s` 的微弱余量把总冠军拖过终点线。

In an early draft I carelessly estimated rival Stenberg's SS14 stage time around `30:00`. Putting the 10-minute start interval (`14:35:00` vs. `14:45:00`) and the advancing storm front on one timeline proved that Stenberg ran the first `22 km` in clean air (`12:00`) and only `10 km` in the storm edge (`16:28`), finishing at `15:03:28` (`28:28`). Car `#77` started into the storm core (`29 km`), suffered a right-front puncture at `26:38` (`2,600 m` from the finish), ran `2,500 m` on run-flat/rim, cracked the rim at `29:29` (`100 m` out), and crossed at `15:14:32` (`29:32`) — losing **`64 s`** on SS14 to win overall by **`8 s`** out of its **`72 s`** SS1–SS13 bank. That recalculation forged a clean structural mirror with Chapter 19 in Longyou (`1.8 km` blind drive in `1m55s`, conceding `35 s` to hold `P2`).

---

### 4. 「无信号 ≠ 零」、首页的失败红区与苏然的信号取证 / "No Signal ≠ Zero", Page-1 Failure Curves, & Su Ran's Signal Forensics

本书中后段（第 78–89 章）的真正转折点，不是徐越又把算法调快了多少，而是整个团队学会了**承认物理边界**：

- 第 79 章徐教授在病房角落追问非对称收敛条件，第 81 章闭门评审会上周院士直接把「越界失稳曲线」从附录前移到报告摘要第一页，徐越亲笔写下「**适用边界 \***」。在本仓库中，[`operating_envelope.py`](../src/zero_ring_sim/operating_envelope.py) 忠实扫描了 3 档侧风 × 56 档附着系数 × 21 档车速共 `3,528` 格（`7,056` 次配对积分），把 **`1,037` 格无法收敛的红色越界区**老老实实画在 [fig05](../figures/fig05_operating_envelope_phase.png) 首页，绝不把「零环」写成违背轮胎摩擦圆 $\sqrt{F_x^2 + F_y^2} \le \mu F_z$ 的魔法。
- 第 84 章雨夜高架钢伸缩缝，苏然查出未做相位补偿的因果低通滤波器在悬架通道上引入约 $100\text{ ms}$ 群延迟，导致 `0.4 s` 误刹车脉冲——车队为此果断作废已被污染的 `8,600 km` 验证里程，改用匹配延迟对齐后完成 `100,000 km` 影子验证（`412` 次有效预警、`0` 次误触发）。
- 第 89 章库姆塔格沙漠 `150 km/h`、`3 °C` 冲入流沙却被误报为「黑冰」：彭驰在 10 条脱敏盲测轨迹上仅靠轮速误判 `4/10`，直到苏然引入悬架行程高频垂向激励（「轮下向上顶力」）与滞后胎肩温度复核，并建立通道冲突降权门控，才把盲测准确率拉到 `10/10` 并阻止了后轴误纠偏冲沟。两场取证现已完整开源在 [`signal_forensics.py`](../src/zero_ring_sim/signal_forensics.py) 与 [Notebook 03](../notebooks/03_suran_signal_forensics.ipynb)。

The real turning point of Chapters 78–89 is not making the controller faster, but respecting where physics refuses to negotiate: Professor Xu's Ch. 79 ward-corner question, Academician Zhou putting the failure curve on Page 1 of the abstract (reflected honestly by the `1,037` red cells in `operating_envelope.py`), and Su Ran's Ch. 84/89 signal forensics (discarding `8,600 km` over a causal filter phase-lag `0.4 s` false brake before `100,000 km` shadow validation with `412` early warnings and `0` false triggers, and resolving Ch. 89's `4/10` wheel-speed-only blind error on `150 km/h`, `3 °C` shifting sand via suspension-travel high-frequency vertical excitation and disagreement-gated torque throttling).

---

## 二、虚构向戏剧妥协的边界 / Where Fiction Bends Physics

诚实的工程附记必须同样写清楚**哪些地方为了戏剧张力把现实 2026 年的工程极限拉宽了一截**：

| 情节或设定 / Narrative Element | 小说中的处理 / In the Novel | 现实 2026 工程边界 / Real-World 2026 Engineering Limit |
| :--- | :--- | :--- |
| **吉达 SS14 玄武岩爆胎硬撑 `2,500 m` 及最后 `3 s` 断轮毂冲线** | 右前胎于 `26:38`（距终点 `2,600 m`）爆胎，缺气保用/轮毂支撑 `2,500 m` 至 `29:29` 轮毂断裂，最后 `100 m`（`3 s`）硬拖过线 | 现实中 `100+ km/h` 强侧风下在尖锐火山玄武岩上缺气保用硬跑 `2.5 km` 极易提前撕裂悬架羊角或卡死制动盘；轮毂彻底断裂后的最后 `3 s` 能否保持车头不扎地翻滚，极大依赖运气的戏剧放大 |
| **近未来 World Cup 开放电控赛例** | 允许四台簧上独立电机以 1000 Hz 主动闭环分配扭矩矢量（Zero-Ring 1.0） | 现行 FIA WRC / Rally1 规则严格禁止主动四轮扭矩矢量与电子稳定干预；小说设定在架空近未来开放电控组别 |
| **在线路面附着估计 $\hat{\mu}$ 与 37 号纸杯指尖传感** | 控制器实时知晓较准确的瞬时附着上限；仿生手在 `180 μV` 抬肩串扰与震颤下维持 `< 0.1 N` 力波动 | 现实黑冰/油膜交替路面的实时高精度 $\hat{\mu}$ 估计仍是控制界难题；真实临床肌电假肢还面临汗液导致电极阻抗漂移、接受腔软组织迟滞与指尖传感器温漂 |

---

## 三、来挑战 77 号的控制律 / Fork, Break, and Challenge the Models

这个仓库最欢迎的事情，就是读者、高校控制课学生和 AI 编程助手把它拆开、改坏、或者写出比默认 `zero_ring_reference` 得分更高的控制律：

- **交互沙盒实验（Notebooks 01–03）**：
  - [01 · 车辆动力学与边界](../notebooks/01_zero_ring_vehicle_dynamics.ipynb)
  - [02 · 37 号纸杯肌电与阻抗控制](../notebooks/02_cup37_semg_impedance.ipynb)
  - [03 · 苏然 1000 Hz 信号取证](../notebooks/03_suran_signal_forensics.ipynb)
- **开放控制律打榜（Zero-Ring Benchmark v1.0）**：复制 [`examples/custom_controller.py`](../examples/custom_controller.py)，写你自己的 `allocate_wheel_torques(state, params)`，执行：
  ```bash
  python -m zero_ring_sim.cli --benchmark --controller my_controller.py
  ```
  只要跨不过徐教授和周院士的物理摩擦圆闸门，裁判程序会毫不留情地打出 `DQ`；只要在物理边界内跑出更小的横向偏移、更快的横摆收敛和更充裕的单轮附着裕度，欢迎把代码和成绩提交到 [`LEADERBOARD.md`](../LEADERBOARD.md)。

*—— 大硕鼠 (Dashuoshu)，与景行零点车队 #77 的所有数字草稿同行。*
