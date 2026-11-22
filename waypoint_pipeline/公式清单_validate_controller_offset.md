# validate_controller_offset.py 公式清单

对应文件：`waypoint_pipeline/validate_controller_offset.py`（1318 行，2026-11-19 晚上增补随机幅值/随机方向/指令整形/倒数）
配套方案：[MILESTONE_20261119.md](MILESTONE_20261119.md) §2（偏移注入 + 控制器恢复验证）

> 行号对应当前 Hermite 版本；改脚本后行号会漂，以函数名/符号为准。

## 0. 结论与计数口径

**本文件共含 54 条带数学含义的表达式**，其中 **29 条是参与状态计算的核心公式**（B–F 与 J 类），
其余 25 条是参数阈值、统计聚合、PASS/FAIL 判据与显示辅助（A、G、H、I 类）。

计数口径（避免歧义，先写清楚）：

1. 在本文件中写出的、产生一个数值或布尔值的独立表达式计 1 条；
2. 同一公式在不同位置的重复调用只计 1 条（如 `lateral_error` 在 L426/L458/L502/L516 共 4 次调用）；
3. 同族聚合式（mean / median / max / percentile 对同一数组的重复使用）合并计 1 条；
4. 纯别名赋值（`DT = config.SIM_DT` 仍计入，因为它定义时间步长）、格式化字符串、绘图样式不计；
5. 由外部模块实现、本文件只调用的公式不计入 47 条，单列于 §11。

| 类别 | 编号 | 条数 | 作用 |
|---|---|---|---|
| A 参数与阈值定义 | F01–F04 | 4 | 时间步长、车道边界、曲线缓冲长度 |
| B 参考线几何 | F05–F08 | 4 | 有符号横向误差、前视弧长、航向误差 |
| C waypoints 合并生成 | F09–F14 | 6 | 6 点 waypoints 的平滑收敛 |
| D 位姿注入 | F15–F19 | 5 | teleport 位姿与方向抽样 |
| E 里程与注入触发 | F20–F23 | 4 | 弧长里程、注入时机 |
| F 恢复窗口与饱和计时 | F24–F29 | 6 | 回线判定、饱和时长、窗口结束 |
| G 统计指标 | F30–F35 | 6 | 成功率、出界占比、分位数 |
| H PASS/FAIL 判据 | F36–F43 | 8 | 7 条断言 + 总体判定 |
| I 辅助表达式 | F44–F47 | 4 | 量化、闪烁、降采样、卡死 |
| J 随机注入/指令整形/倒数 | F48–F54 | 7 | 幅值抽样、变化率限制、倒数、平滑度指标 |
| **合计** | | **54** | 核心 29（B–F 与 J 中的 F48–F51）+ 辅助 25（A/G/H/I 与 J 中的 F52–F54） |

---

## 0.5 关键逻辑伪代码（先读这一节）

> 下面四段伪代码按**真实执行顺序**重写，去掉了 Banner、通知、日志、绘图、参数读写。
> 变量名与文件一致，公式编号（F05 等）对应后文各节，可跳转查定义。

### 0.5.1 每个 tick 的八个阶段

| 阶段 | 代码 | 一句话 |
|---|---|---|
| A 里程 | L535–L546 | 车沿参考线走到哪了 |
| B 预告/倒数/注入 | L549–L641 | 预告 + 5 m 倒数 + 到 50 m 把车挪偏 |
| C waypoints | L644–L663 | 从自车位姿出发，Hermite 收敛回参考线 |
| D 控制 + 指令整形 | L664–L665 | 外部控制器算 steer/throttle → 变化率限制 |
| E 恢复判定 | L693–L715 | 记录这次注入多久/多远回到线内 |
| F 全局饱和 | L717–L723 | 统计全局连续满舵时长 |
| G 推进 | L724–L726 | `env.step` + 时间前进 |
| H 终止 | L765–L783 | 完圈 / 超时 / 碰撞 / 卡死 |

### 0.5.2 主循环

```python
# ---------- 初始化 ----------
config.TARGET_SPEED_KMH = speed_kmh
ctrl = GeometricController(load_params(--params))   # 外部，Pure Pursuit + PID
ref  = ReferencePath(trajectory_expert.json)        # 外部，闭环参考线
env.reset(seed)
odo = 0.0; last_s = None
next_inj = warmup_m          # 默认 100 m：先加速，不注入
inj = None                   # 当前恢复窗口（一次注入一个）
sat_run = sat_run_max = 0    # 全局连续饱和计数（单位 tick）
sim_t = 0.0

while True:
    # ---------- A. 弧长里程（F20 / F21）----------
    ego_xy  = env.agent.position[:2]
    heading = env.agent.heading_theta
    v_ms    = env.agent.speed_km_h / 3.6
    s_now, _ = ref.project(ego_xy)

    if last_s is not None:
        ds = s_now - last_s
        if   ds < -ref.L / 2: ds += ref.L       # 闭环回绕解卷
        elif ds >  ref.L / 2: ds -= ref.L
        if ds > 0: odo += ds                    # 只加正向
    last_s = s_now
    lat_before = lateral_error(ref, ego_xy, s_now)

    # ---------- B. 注入（F15–F19 / F23）----------
    if odo >= next_inj and env.agent.speed_km_h >= 0.85 * speed_kmh:
        inj_count += 1
        sign = +1 if (not alternate or inj_count % 2 == 1) else -1
        teleport_injection(env, ref, s_now, sign,
                           offset_lateral, heading_deg, align_velocity)

        # 关键：注入后必须重读位姿，否则 waypoints 还停在旧位置
        ego_xy  = env.agent.position[:2]
        heading = env.agent.heading_theta
        v_ms    = env.agent.speed_km_h / 3.6
        lat_after = lateral_error(ref, ego_xy, s_now)   # ≈ sign * 3.0

        inj = dict(idx=inj_count, odo=odo, t=sim_t,
                   recovered=False, d_rec=None, t_rec=None,
                   max_lat=abs(lat_after), sat_run=0, sat_max=0.0,
                   complete=False)
        next_inj = odo + inject_every_m                  # F22

    # ---------- C. 6 点 waypoints（F05–F14）----------
    lat_now = lateral_error(ref, ego_xy, s_now)
    if merge_m > 0:
        L_merge = merge_m
    else:
        L_merge = max(10.0, v_ms * sqrt(6 * abs(lat_now) / a_lat_max))

    wp_ego, wp_world, s_k, lat_k = make_wp_merge(
        ref, ego_xy, heading, v_ms, s_now, lat_now, L_merge)

    # ---------- D. 控制器（外部）----------
    steer, thr = ctrl.compute(wp_ego, env.agent.speed_km_h, DT)
    thr = round(thr * 10) / 10        # 0.1 吸附；注意是油门，不是转向

    # ---------- E. 恢复窗口（F24–F29）----------
    offroad, collision = tu.vehicle_status(env, env.agent)   # 状态量，供终止用
    if inj is not None:
        d = odo - inj["odo"]
        inj["max_lat"] = max(inj["max_lat"], abs(lat_now))

        if not inj["recovered"] and abs(lat_now) <= 0.5:     # 只看首次穿越
            inj["recovered"] = True
            inj["d_rec"] = d
            inj["t_rec"] = sim_t - inj["t"]

        if abs(steer) >= 0.55:
            inj["sat_run"] += 1
            inj["sat_max"] = max(inj["sat_max"], inj["sat_run"] * DT)
        else:
            inj["sat_run"] = 0

        if d >= 50:
            inj["complete"] = True
            inj = None                    # 关窗，等下一次注入

    # ---------- F. 全局转向饱和（F28 全局分支）----------
    sat_run = sat_run + 1 if abs(steer) >= 0.55 else 0
    sat_run_max = max(sat_run_max, sat_run)

    # ---------- G. 推进 ----------
    env.step([steer, thr])
    sim_t += DT

    # ---------- H. 终止 ----------
    laps = lap_counter.update(env.agent.position)
    if laps >= 1 and not quick:              break   # 整圈完成
    if sim_t >= max_seconds:                 break   # timeout
    if collision:                            break   # collision
    if 低速持续超过 5 s:                      break   # stuck（t>10s 且 v<2km/h）
```

**变量含义**

| 变量 | 含义 | 单位 |
|---|---|---|
| `s_now` | 本 tick 自车在参考线上的投影弧长 | m |
| `last_s` | 上一 tick 的 `s_now`，用来求 Δs | m |
| `odo` | 沿参考线累计的**前向**弧长（只增不减） | m |
| `next_inj` | 下一次注入的 `odo` 阈值 | m |
| `inj` | 当前恢复窗口；`None` 表示不在窗口内 | — |
| `sat_run` / `sat_run_max` | 全局连续饱和 tick 数 / 历史最大值 | tick |

**为什么必须是这个顺序（6 条）**

1. **先算里程再判注入**：注入当 tick 的 `odo` 已含本 tick 位移，`d = odo - odo_inj` 从 0 起算。
2. **注入后必须重读位姿**：不重读的话，waypoints 仍基于注入前的位置，控制器会把车拉回原处，等于没注入。
3. **waypoints 在注入之后生成**：此时 `lat_now = ±3 m` 且航向偏 $–{\rm 20}^\circ$，由 Hermite 在 `L_merge` 内同时把位置和斜率收敛回参考线。
4. **恢复判定在 `env.step` 之前**：用的是「本 tick 生成控制量时」的位姿，与控制决策同拍；控制效果下一 tick 才评估。
5. **窗口饱和与全局饱和分开**：窗口内只记录（`sat_max`），PASS/FAIL 只看全局 `sat_run_max`。
6. **终止判定在 `env.step` 之后**：`laps`、`collision` 都是推进后的新状态。

### 0.5.3 纯函数 1：`lateral_error`（L142–L148）

```python
p  = ref.point_at(s_car)
th = ref.tangent_at(s_car)[0]
ex, ey = ego_x - p[0], ego_y - p[1]
lat = -ex * sin(th) + ey * cos(th)
return lat, th
```

- `(-sin, cos)` 是参考线的**左法向**，所以 `lat > 0` 表示车在参考线左侧。
- 一行公式：\(e_{lat} = (\mathbf{p}_{ego}-\mathbf{p}_r)\cdot\mathbf{n}_L\)（见 F05）。
- 同一个函数在 4 个位置被调用：注入前 `lat_before`、注入后 `lat_after`、生成 waypoints 用的 `lat_now`、日志 `lat_err`。

### 0.5.4 纯函数 2：`make_wp_merge`（L160–L189，全文最关键）

```python
d   = v_ms * 0.5 * arange(1, 7)        # d_k = 0.5*k*v（沿参考线弧长）
s_k = s_car + d                        # F07
p_k = ref.point_at(s_k)
th  = ref.tangent_at(s_k)
nx, ny = -sin(th), cos(th)             # 左法向

u   = clip(d / L_merge, 0, 1)
h00 = 2*u**3 - 3*u**2 + 1              # 起点位置权重: 1 -> 0
h10 = u**3 - 2*u**2 + u                # 起点斜率权重: 1 -> 0
psi0 = wrap(heading - theta_ref)       # 车头相对参考线的偏角
m0   = heading_blend * tan(clip(psi0, ±1.2))
lat_k = h00 * lat0 + h10 * (L_merge * m0)
wp_world = [p_k.x + lat_k*nx, p_k.y + lat_k*ny]
wp_ego   = world_to_ego(wp_world, ego_xy, heading)
return wp_ego, wp_world, s_k, lat_k
```

- 6 个点对应 \(t+0.5,\ t+1.0,\ \dots,\ t+3.0\) 秒；`d_k` 是**弧长**不是弦长。
- 三次 Hermite 的四个端点条件：`d=0` 处位置 = `lat0`、斜率 = `m0`（即自车航向）；
  `d>=L_merge` 处位置 = 0、斜率 = 0（回到参考线且与它平行）。所以 waypoints **从自车位姿出发**，
  不会在首点跳一下。
- **为什么不能先把车投影到线上再取点**：那样注入后首点瞬时横移 3 m，ego 系里形成 41°
  大折角，`polyline_curvature` 当急弯 → 曲率限速把 56 km/h 砸到 20 km/h（实测）。
- `L_merge` 自动档：\(L=\mathrm{clip}(2 \times \text{look},\ 10,\ 30)\)，`look` 是纯跟踪前视
  （\(6+0.35v\)，56 km/h 约 11.4 m → \(L \approx 22.8\) m）。
  短于 2×前视 → 曲率限速生效、车速被迫降到 30–40 km/h；远长于前视 → 控制器只看得到开头
  一小段、几乎不打方向，回线超过 80 m。实测 20–26 m 是甜区。

### 0.5.5 纯函数 3：`teleport_injection`（L193–L215）

```python
theta_ref = ref.tangent_at(s_car)[0]
p0 = ref.point_at(s_car)
x = p0.x + sign * lateral_m * (-sin(theta_ref))
y = p0.y + sign * lateral_m * ( cos(theta_ref))
heading = wrap_to_pi(theta_ref + sign * radians(heading_deg))

speed_ms = agent.speed_km_h / 3.6
agent.set_position([x, y])
agent.set_heading_theta(heading)
agent.set_angular_velocity(0.0)        # 清掉注入前的横摆率
agent.set_velocity([cos(heading), sin(heading)], speed_ms)
```

- `sign=+1` 左、`-1` 右；方向由 F19 给出，默认每次独立随机。
- 航向偏转与横向偏移**同侧**（在左侧还继续左偏），回线更难，用来暴露控制器能力。
- 幅值先截断到 ±45°，保证车头仍朝前，不需要倒车回线。
- `set_angular_velocity(0)` + 速度方向对齐车头，表示「位姿突变」而不是「横向滑移」。

### 0.5.6 可以整段跳过的代码（约 700 行）

| 行号 | 内容 | 为什么可跳过 |
|---|---|---|
| L105–L136 | `load_params` / `save_params` | 只读写 JSON，不影响计算 |
| L204–L317 | `InjectionBanner` | 屏显文字与 0.2 s 闪烁，全是 UI |
| L303–L316 | `mac_notify` | 调 `osascript` 发通知 |
| L461–L466 | `snap_window` | 注入瞬间截图 |
| L491–L494、L550–L581 | overlay / render | 画 waypoints、前视点、窗口屏显 |
| L636–L720 | `_summarize` 聚合 | 判据已在 §8 列全，不必读实现 |
| L723–L738 | CSV 落盘 | 只是把 `rows` 写文件 |
| L741–L838 | `_plot` 六联图 | 纯 matplotlib |
| L840–L858 | `_print_report` | 控制台打印 |
| L861–L923 | `argparse` | CLI 参数定义 |

**建议阅读顺序**：0.5.2 主循环 → 0.5.4 `make_wp_merge` → §8 判据；其余章节当字典查。

---

## 1. A 类：参数与阈值定义（4 条）

### F01 仿真步长
- 代码：L69 `DT = config.SIM_DT`
- 公式：\(T_{sim} = 0.1\ \mathrm{s}\)，即 \(f_{sim} = 10\ \mathrm{Hz}\)
- 用途：`sim_t += DT`、恢复时间与饱和时长的时间基。

### F02 waypoint 采样间隔
- 代码：L70 `WP_DT = config.WP_DT`
- 公式：\(T_{wp} = 1/f_{wp} = 1/2 = 0.5\ \mathrm{s}\)
- 用途：F06 的前视距离步长；6 点覆盖 3 s 时域。

### F03 几何出界阈值（车道几何推导）
- 代码：L79 `CARRIAGEWAY_EDGE_M = (LANE_NUM - 0.5) * LANE_WIDTH`
- 公式：
  \[ d_{edge} = (N_{lane} - 0.5)\,W_{lane} = (2 - 0.5)\times 3.5 = 5.25\ \mathrm{m} \]
- 含义：参考线是车道中心，朝单侧最多走完 `LANE_NUM - 0.5` 个车道宽即到最外侧路缘。
- 用途：F32 的 `departure` 判据。注意这是**几何**出界，与 MetaDrive 的 `on_lane` 判据不同（后者在地图接缝处会误报，仅作参考量报告）。

### F04 曲线回看缓冲长度
- 代码：L359 `deque(maxlen=max(2, int(round(scope_window / DT))))`
- 公式：
  \[ N_{scope} = \max\!\left(2,\ \mathrm{round}\!\left(\frac{T_{scope}}{T_{sim}}\right)\right) \]
- 含义：默认 `scope_window=10 s` → 100 个 tick。只影响 `--render` 下右下角 steer/throttle 曲线的回看窗口，不参与控制与判据。

---

## 2. B 类：参考线几何（4 条）

### F05 有符号横向误差（左正）
- 代码：L142–L148 `lateral_error()`
- 公式：
  \[ e_{lat} = -e_x \sin\theta_r + e_y \cos\theta_r = (\mathbf{p}_{ego} - \mathbf{p}_r)\cdot \mathbf{n}_L \]
  其中 \(e_x = x_{ego} - x_r\)，\(e_y = y_{ego} - y_r\)，\(\mathbf{n}_L = (-\sin\theta_r,\ \cos\theta_r)\) 为参考线左法向。
- 符号约定：车在参考线左侧 \(e_{lat} > 0\)；右侧 \(e_{lat} < 0\)。
- 用途：`lat_err`、`lat_before/lat_after`、恢复判据 F25、出界判据 F32 全部基于它。

### F06 前视弧长序列
- 代码：L160 `d = v_ms * WP_DT * np.arange(1, config.WP_COUNT + 1)`
- 公式：
  \[ d_k = v \cdot T_{wp} \cdot k = 0.5kv,\qquad k = 1,2,\dots,6 \]
- 注意：\(d_k\) 是**沿参考线的弧长**，不是欧氏弦长；弯道上相邻 waypoint 的实际点距会略小于 \(0.5v\)（曲率越大差越多）。
- 物理含义：第 \(k\) 个点对应“按当前车速匀速行驶 \(0.5k\) 秒后应到达的位置”。

### F07 参考线取点里程
- 代码：L161 `s_k = s_car + d`
- 公式：
  \[ s_k = s_{car} + d_k \pmod{L} \]
- 含义：以自车在参考线上的投影里程 \(s_{car}\) 为起点向前推进；`point_at`/`tangent_at` 内部对 \(L\) 取模，闭环自动回绕。
- 注意：\(s_{car}\) 由注入**前**的位姿投影得到（L398），注入后本 tick 不重新投影。

### F08 航向误差
- 代码：L442（注入记录）、L505（逐 tick 日志）
- 公式：
  \[ \psi_{err} = \mathrm{deg}\!\left(\mathrm{wrap}_{[-\pi,\pi)}(\theta - \theta_r)\right),\qquad
     \mathrm{wrap}(\alpha) = (\alpha + \pi)\bmod 2\pi - \pi \]
- 单位：deg（日志与报告），内部计算用 rad。
- 用途：`injection_log.csv` 的 `heading_err_deg`、`plots.png` 第二行左图、指标 `heading_err_abs_max_deg`。

---

## 3. C 类：waypoints 合并生成（6 条）

`make_wp_merge()`（L160–L189）生成 6 点 waypoints：**从自车位姿（位置 + 航向）出发，用三次
Hermite 在合并长度内收敛到参考线**，而不是像 `make_wp` 那样先把车投影到线上（否则注入后首点
瞬时横移 3 m，`path_from_waypoints` 会把“原点→首点”当成急弯，实测 41° 折角）。

### F09 参考线左法向
- 代码：L179 `nx, ny = -np.sin(th), np.cos(th)`
- 公式：
  \[ \mathbf{n}_k = (-\sin\theta_k,\ \cos\theta_k) \]
- 其中 \(\theta_k = \theta_r(s_k)\) 是第 \(k\) 点的参考线切向角。

### F10 合并进度（归一化）
- 代码：L180 `u = np.clip(d / float(merge_m), 0.0, 1.0)`
- 公式：
  \[ u_k = \mathrm{clip}\!\left(\frac{d_k}{L_{merge}},\ 0,\ 1\right) \]

### F11 Hermite 位置权重 \(h_{00}\)（1 → 0）
- 代码：L181 `h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0`
- 公式：
  \[ h_{00}(u) = 2u^3 - 3u^2 + 1 \]
- 端点：\(h_{00}(0)=1\)、\(h_{00}(1)=0\)、\(h_{00}'(0)=h_{00}'(1)=0\)。

### F12 Hermite 斜率权重 \(h_{10}\)（1 → 0）
- 代码：L182 `h10 = u ** 3 - 2.0 * u ** 2 + u`
- 公式：
  \[ h_{10}(u) = u^3 - 2u^2 + u \]
- 端点：\(h_{10}'(0)=1\)、\(h_{10}'(1)=0\)，所以 `d=0` 处的斜率就是 `L_merge · m0`。

### F13 起点斜率：航向误差折成 tan
- 代码：L183–L184
- 公式：
  \[ \psi_0 = \mathrm{wrap}_{[-\pi,\pi)}(\theta - \theta_r(s_{car})),\qquad
       m_0 = \beta \cdot \tan\!\big(\mathrm{clip}(\psi_0,\ \pm 1.2)\big) \]
- \(\beta\) = `--heading-blend`，默认 1（首段与车头相切，无折角）；\(\beta=0\) 时退化为只混合横向位置。
- clip 到 ±1.2 rad（≈±69°）只为防 tan 爆炸；实际注入不超过 45°。

### F14 逐点横向偏移与 ego 系变换
- 代码：L185–L189
- 公式：
  \[ \ell_k = h_{00}(u_k)\,e_{lat,0} + h_{10}(u_k)\,L_{merge}\,m_0 \]
- 端点性质：\(d=0\) 时 \(\ell=e_{lat,0}\) 且 \(\partial\ell/\partial d=m_0\)（就是自车位姿）；
  \(d\ge L_{merge}\) 时 \(\ell=0\) 且斜率为 0（回到参考线且与它平行）。
- 世界系与 ego 系：
  \[ \mathbf{P}_k = \mathbf{p}(s_k) + \ell_k\,\mathbf{n}_k \]
  \[
  \begin{aligned}
  x^{ego}_k &= \Delta x_k \cos h + \Delta y_k \sin h\\
  y^{ego}_k &= -\Delta x_k \sin h + \Delta y_k \cos h
  \end{aligned}
  \]
  其中 \(\Delta x_k = P_{k,x} - x_{ego}\)，\(\Delta y_k = P_{k,y} - y_{ego}\)，变换由 `make_waypoints.world_to_ego` 提供。
- 注意：法向平移后的曲线不是严格等弧长参数化（内侧压缩），但 \(|\ell|\le 3\ \mathrm{m}\) 远小于最小转弯半径，误差可忽略。

**合并长度 \(L_{merge}\)（自动档）**

- 代码：L505–L511
- 公式：
  \[ L_{merge} = \mathrm{clip}\big(2 \times \text{look},\ 10,\ 30\big),\qquad
       \text{look} = \mathrm{clip}(6 + 0.35v,\ 4,\ 28) \]
- `--merge-m > 0` 时直接用该值，不进入本式。
- 为什么是 2×look（实测，56 km/h、3 m / 20°）：

| \(L_{merge}\) | 回线中位 / 最长 | 车速 | 结论 |
|---|---|---|---|
| 12 m | 25.5 / — | 均值 40.8，43% 时间 <40 km/h | 曲率限速生效，明显拖慢 |
| 16 m | 33.6 / — | 均值 45.1 | 可用 |
| **23 m（自动）** | **34.5 / 34.6** | **均值 46.1，5% 时间 <40 km/h** | **默认** |
| 31 m | 48.0 / 49.9 | 均值 48.2 | 贴 50 m 上限，偶发 FAIL |

- 物理原因：`look` 是纯跟踪能“看见”的距离。合并段远长于 look 时，车头附近那段路径
  几乎是直线，控制器几乎不打方向，横向误差衰减极慢（实测回线要 80 m 以上）。
- 反之合并段太短时路径曲率大，`v\le\sqrt{a_{lat,max}/\kappa}` 把目标速度压到 30–40 km/h。

---

## 4. D 类：位姿注入（5 条）

`teleport_injection()`（L175–L198）：瞬时改物理位姿，不做任何平滑与纠正。

### F15 横向平移后的世界坐标
- 代码：L186–L187
- 公式：
  \[
  \begin{bmatrix} x_{inj} \\ y_{inj} \end{bmatrix}
  = \mathbf{p}(s_{car}) + \sigma\,\Delta_{lat}\,\mathbf{n}_L(\theta_{ref})
  \]
  \(\sigma = +1\) 左、\(-1\) 右；\(\Delta_{lat}\) 为 `--offset-lateral`（默认 3.0 m）。
- 注意：法向在注入前的 \(s_{car}\) 处取，因此注入点相对该点法向是**精确**偏移，坐标不做二次投影。

### F16 注入航向
- 代码：L188
- 公式：
  \[ \theta_{inj} = \mathrm{wrap}_{[-\pi,\pi)}\!\big(\theta_{ref} + \sigma\,\Delta\theta\big) \]
- 幅值先截断：\(\Delta\theta = \min(|\text{--offset-heading-deg}|,\ 45^\circ)\)（L337），
  方向由 \(\sigma\) 决定（与横向偏移同侧，即车头朝“更偏离”的一侧，制造更难的恢复工况）。
- 45° 上限保证车头仍朝前，避免注入后需要倒车才能回线。

### F17 车速单位换算
- 代码：L190（另 L395、L433 同式）
- 公式：
  \[ v = \frac{v_{kmh}}{3.6}\ \mathrm{m/s} \]

### F18 速度矢量与车头对齐
- 代码：L196 `v.set_velocity([cos(h), sin(h)], speed_ms)`
- 公式：
  \[ \vec{v} = v\,(\cos\theta_{inj},\ \sin\theta_{inj}) \]
- 语义：注入的是“偏离的位姿”，不是“横向滑移”；默认 `align_velocity=True` 让速度方向跟车头一致，
  同时 `set_angular_velocity(0)` 清掉注入前的横摆率（L193）。
- `--no-align-velocity` 时保留原速度方向，注入等价于带侧滑的位姿突变。

### F19 方向抽样规则（默认随机）
- 代码：L484–L503 `_plan()`；预告、倒数、注入三处共用同一个 plan
- 公式（`--side-mode random`，默认）：
  \[
  \sigma_k =
  \begin{cases}
  -\sigma, & \text{前 } 3 \text{ 次已全为 } \sigma\ (\texttt{MAX\_SAME\_SIDE\_RUN}=3)\\
  \sigma \sim U\{-1,+1\}, & \text{其他}
  \end{cases}
  \]
  即每个注入点独立抽左/右，但最多连续 3 次同侧（避免纯随机的四连左看起来仍像规律）。
- 可选：`--side-mode alternate`（奇左偶右，即旧行为）、`left` / `right`（固定一侧）；
  `--no-alternate` 仍保留为 `left` 的兼容写法。

---

## 5. E 类：里程与注入触发（4 条）

### F20 弧长增量与回绕解卷
- 代码：L399–L404
- 公式：
  \[
  \Delta s =
  \begin{cases}
  s_{now} - s_{last} + L, & s_{now} - s_{last} < -L/2\\
  s_{now} - s_{last} - L, & s_{now} - s_{last} > +L/2\\
  s_{now} - s_{last}, & \text{otherwise}
  \end{cases}
  \]
- 目的：闭环参考线在 \(s=L\to 0\) 处会跳变，用半圈容差解卷。
- 注意：\(s_{last}\) 只在有上一 tick 时存在，首 tick 不累加（L399）。

### F21 里程累加（只增不减）
- 代码：L405–L406
- 公式：
  \[
  odo_n = odo_{n-1} + \Delta s \cdot \mathbf{1}[\Delta s > 0]
  \]
- 语义：这是**沿参考线的前向弧长里程**，不是欧氏位移模；倒车/抖动会让 \(\Delta s \le 0\)，此时不累加也不回退。
- 所有“每 50 m 注入一次”“注入后 50 m 窗口”都以它为准。

### F22 下一次注入里程
- 代码：L365（初值）、L450（重置）
- 公式：
  \[
  odo_{next,0} = s_{warmup},\qquad odo_{next,n} = odo_n + \Delta s_{inject}
  \]
- 默认 \(s_{warmup}=100\ \mathrm{m}\)（先完成 0 速起步加速段），\(\Delta s_{inject}=50\ \mathrm{m}\)。

### F23 注入触发判据
- 代码：L424–L425
- 公式：
  \[
  \text{trigger}_n = \big(odo_n \ge odo_{next,n-1}\big)\ \wedge\
  \big(v_{kmh} \ge 0.85\,v_{set}\big)
  \]
- \(0.85\) 来自 `SPEED_READY_FRAC`（L88），避免在加速阶段（速度还没起来）就注入。
- 不满足速度条件时 \(odo\) 会继续增长，条件一旦满足立刻注入（里程阈值已被越过，不会补发多次）。

---

## 6. F 类：恢复窗口与转向饱和（6 条）

### F24 注入后行驶距离
- 代码：L517
- 公式：
  \[ d_n = odo_n - odo_{inj} \]
- 单位 m；注入当 tick 为 0（因为注入发生在累加之后，L405–L450 的顺序）。

### F25 回线判据（首次穿越）
- 代码：L519
- 公式：
  \[
  \text{recovered} := \big(|e_{lat}| \le 0.5\ \mathrm{m}\big)
  \]
- `RECOVER_TOL_M = 0.5`（L73）。**只看首次穿越**，不做滞回、不要求连续保持；
  一旦置位就不再改写，即使之后又偏离也算 recovered。
- 若 50 m 窗口内从未满足，窗口结束时记 `recovered=False`（MISS）。

### F26 恢复距离与恢复时间
- 代码：L521–L522
- 公式：
  \[
  d_{rec} = d_n,\qquad t_{rec} = t_n - t_{inj}
  \]
- 仅在首次满足 F25 时写入；单位分别为 m 与 s。

### F27 窗口内最大横向误差
- 代码：L518
- 公式：
  \[
  e_{max} \leftarrow \max\!\big(e_{max},\ |e_{lat,n}|\big)
  \]
- 每 tick 更新，窗口结束写入 `injection_log.csv` 的 `lat_abs_max_m`。
- 注意：该量**只记录不判**，PASS/FAIL 不使用它。

### F28 转向饱和连续时长
- 代码：L526–L529（单窗口）、L540–L544（全局）、L610（换算）
- 公式：
  \[
  n_{sat} =
  \begin{cases}
  n_{sat} + 1, & |a_{steer}| \ge 0.55\\
  0, & \text{otherwise}
  \end{cases}
  \qquad
  t_{sat} = n_{sat}\cdot T_{sim}
  \]
- `STEER_SAT_LEVEL = 0.55`，`STEER_SAT_RUN_MAX_S = 1.0`（L75–L76）。
- 两处用途：
  - 单窗口 `steer_sat_max_s = max(prev, n_sat·DT)`（每注入一条，仅记录）；
  - 全局 `sat_run_max` 取最大连续计数，最终换算成 `steer_sat_run_max_s` 进判据 F41。
- 标定参考：归一化动作上限 `max_steer=0.6`，0.55 相当于 91.7% 满舵，超过 1 s 说明在“硬掰”。

### F29 窗口结束
- 代码：L532（运行中）、L607（循环收尾）
- 公式：
  \[
  \text{complete} := \big(d_n \ge 50\ \mathrm{m}\big)
  \]
- `RECOVER_WINDOW_M = 50.0`。窗口结束后 `inj_cur=None`，等待下一次注入；
  循环因超时/碰撞/卡死提前退出时，用 L607 给未结束的窗口补写 `complete`。
- 56 km/h 下 50 m 约 3.2 s。

---

## 7. G 类：统计指标（6 条）

`_summarize()`（L641–L720），全部只读 `rows` / `inj_records`，不再改状态。

### F30 回线成功率
- 代码：L649–L651
- 公式：
  \[ \text{rate} = \frac{N_{ok}}{N_{done}} \]
- \(N_{done}\) 是 `complete=True` 的窗口数，\(N_{ok}\) 是其中 `recovered=True` 的数量。
- 没有已结束窗口时 `rate = 0.0`（不是 NaN）。

### F31 MetaDrive 出界帧占比（参考量）
- 代码：L655
- 公式：
  \[ r_{off} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\text{offroad}_i] \]
- `offroad = env._is_out_of_road(vehicle)`（`traj_utils.vehicle_status`）。
- 只报告，不判据：地图接缝处会误报（专家同窗口基线由 `expert_offroad_baseline` 给出，也仅报告）。

### F32 几何出界帧占比（判据用）
- 代码：L656、L512
- 公式：
  \[ r_{edge} = \frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\big[|e_{lat,i}| > d_{edge}\big],\qquad d_{edge}=5.25\ \mathrm{m} \]
- 与 F31 的区别：这是纯几何判据，不依赖地图 `on_lane`。

### F33 碰撞帧数
- 代码：L659
- 公式：
  \[ N_{coll} = \sum_{i=1}^{N}\mathbf{1}[\text{collision}_i] \]
- 统计的是**帧数**不是事件数；且碰撞会立即 `aborted="collision"` 终止循环（L589–L591），所以通常只会有 1 帧。

### F34 分位数
- 代码：L661–L662 `_pct()`；调用处 L699–L705
- 公式：
  \[ p_q = \mathrm{percentile}(X,\ q),\qquad q\in\{95\} \]
- 用于：`lat_abs_p95_m`、`dist_p95_m`；配合 `median` 与 `max` 构成恢复距离/横向误差的分布摘要。

### F35 均值/极值聚合族
- 代码：L697–L711
- 公式（同一组数组上的聚合，合并计 1 条）：
  \[
  \begin{aligned}
  \bar{|e_{lat}|} &= \tfrac1N\textstyle\sum|e_{lat,i}|, &
  |\psi|_{max} &= \max_i|\psi_{err,i}|,\\
  \bar{v} &= \tfrac1N\textstyle\sum v_i, &
  v_{min} &= \min_i v_i,\\
  \bar{|a_{steer}|} &= \tfrac1N\textstyle\sum|a_{steer,i}|, &
  |a_{steer}|_{max} &= \max_i|a_{steer,i}|
  \end{aligned}
  \]
- 恢复距离/时间另做 `median / p95 / max`（L697–L704）。
- 注意：`speed_min_kmh` 含 0 速起步帧，通常恒为 0；该量只报告，不进判据。

---

## 8. H 类：PASS/FAIL 判据（8 条）

`_summarize()` 的 `checks` 字典（L664–L682）共 **7 条断言**，外加 1 条总体判定。

### F36 注入次数
\[ N_{inj} \ge 3 \]
（固定阈值，不随 `--quick` 放宽；90 s 冒烟在 56 km/h 下通常有 20 次左右）

### F37 回线成功率
\[ \text{rate} \ge 1 - 10^{-9} \]
即所有已结束窗口都必须在 50 m 内回到 ±0.5 m。

### F38 最长恢复距离
\[ \max(d_{rec}) \le 50\ \mathrm{m} \]
要求至少存在一个已恢复窗口（`len(dists) > 0`），否则 NULL + FAIL。

### F39 碰撞
\[ N_{coll} = 0 \]

### F40 几何出界占比
\[ r_{edge} \le 0.02\quad(2\%) \]

### F41 转向饱和连续时长
\[ t_{sat,max} \le 1.0\ \mathrm{s} \]

### F42 完圈
\[ \text{laps} \ge 1\ \ \vee\ \ \texttt{--quick} \]
quick 模式下该断言直接放行（`ok = laps >= 1 or bool(quick)`），与是否中止无关。

注意不要和 `metrics["completed"]` 混淆：后者在非 quick 时是 `laps >= 1`，在 quick 时是 `aborted is None`（L686），语义更严格。

### F43 总体判定
\[ \text{passed} = \bigwedge_{c\in checks} c.\text{ok} \]
`main()` 以 `passed` 决定进程退出码：PASS → 0，FAIL → 1（L923），可直接进 CI/脚本。

---

## 9. I 类：辅助表达式（4 条）

### F44 油门/刹车量化
- 代码：L490
- 公式：
  \[ a_{thr} \leftarrow \frac{\mathrm{round}(10\,a_{thr})}{10} \]
- 注意：量化的是 `action[1]`（throttle/brake，∈[-1,1]），**不是**转向；与 `validate_controller.py` L415 保持一致，目的是让两次验证的控制量离散网格相同。
- Python 3 的 `round` 是银行家舍入，`0.05 → 0.0`、`0.25 → 0.2` 这类正好落在 0.5 格上的值会“向偶数靠”，最大偏差 0.05，不影响判据。

### F45 Banner 闪烁
- 代码：L287
- 公式：
  \[ k = \left\lfloor \frac{t - t_{fire}}{0.2} \right\rfloor \bmod 2 \]
- `k=0` 红、`k=1` 黄，0.2 s 翻转一次；只影响屏显，不改仿真状态。

### F46 绘图降采样步长
- 代码：L760
- 公式：
  \[ \text{step} = \max\!\left(1,\ \left\lfloor N/4000 \right\rfloor\right) \]
- 参考线最多画 4000 个点，避免整圈 1000+ m、1 m 间距的参考线把 PNG 撑大。

### F47 卡死判据
- 代码：L592–L596
- 公式：
  \[ \big(t > 10\ \mathrm{s}\big)\ \wedge\ \big(v < 2\ \mathrm{km/h}\big)\ \text{持续} > 5\ \mathrm{s} \Rightarrow \text{abort} = \text{"stuck"} \]
- 用于无头批量跑的安全阀：注入后若转向饱和把车顶死，不至于白等 1500 s。

---

## 10. 状态量流转（谁用谁）

```
参考线 + 自车位姿
   ├─ F05 e_lat ──────────────► 日志 / 恢复判据 F25 / 出界 F32
   ├─ F06 d_k ─► F07 s_k ─► F09 n_k ─► F10/F11 u,w ─► F12 ℓ_k ─► F13 P_k
   └─ F20 Δs ─► F21 odo ─► F23 触发 ─► F15/F16/F17/F18 注入
                                   └─► F22 odo_next
odo ─► F24 d ─► F25/F26 恢复记录 ─► F29 窗口结束
steer ─► F28 t_sat ─► F41
rows ─► F30–F35 统计 ─► F36–F43 判据 ─► passed / exit code
```

---

## 11. 外部依赖公式（不计入 47 条）

本文件只调用、未重写的公式。写在这里是为了让判据数值可追溯，改动时知道去哪里查。

| 编号 | 公式 | 位置 | 影响 |
|---|---|---|---|
| E1 | 弧长重采样：\(\Delta s_i=\lVert p_{i+1}-p_i\rVert\)，\(s_i=\sum_{j<i}\Delta s_j\)，\(n=\max(\mathrm{round}(L/\Delta s_{grid}),\,8)\) | `validate_controller.py` L64–L82 | 参考线分辨率（默认 `--spacing 1.0 m`） |
| E2 | 线段投影：\(t=\mathrm{clip}((x-p_x)u_x+(y-p_y)u_y,\,0,\,\ell)\)，\(s=i\Delta s_{grid}+t\) | 同上 L87–L104 | \(s_{car}\)、里程精度 |
| E3 | 世界→ego：\(x_e=\Delta x\cos h+\Delta y\sin h\)，\(y_e=-\Delta x\sin h+\Delta y\cos h\) | `make_waypoints.py` L31–L39 | F13 的 waypoint 坐标系 |
| E4 | Pure Pursuit：\(L_{look}=\mathrm{clip}(L_0+k_vv,L_{min},L_{max})\)，\(\delta=\arctan\frac{2L_{wb}y_l}{l^2}\)，\(a_{steer}=\mathrm{clip}(\delta/\delta_{wheel,max},\ \pm a_{max})\)，\(\delta_{wheel,max}=40^\circ,\ a_{max}=0.6\) | `controllers.py` L92–L123 | 回线快慢、饱和时长 |
| E5 | 三点外接圆曲率 \(\kappa=2A/(abc)\)；弯道限速 \(v_{curve}=\sqrt{a_{lat,max}/\kappa_{max}}\)；\(v_{target}=\min(v_{set},v_{curve})\)；PID \(u=k_p e+k_i\!\int\!e+k_d\dot e\) | `controllers.py` L42–L55、L126–L132、L68–L73 | 与 F14 共用 `lat_acc_max`，保证“合并长度”和“弯道限速”同一套横向加速度上限 |
| E6 | 角度归一化 \(\mathrm{wrap}(\alpha)=(\alpha+\pi)\bmod 2\pi-\pi\) | `traj_utils.py` L240–L241 | F08、F16 |
| E7 | 圈数：\(\text{travel}\mathrel{+}=\lVert\Delta p\rVert\)，回到起点 40 m 内且 `travel ≥ 0.82 L` 记 1 圈 | `simple_track.py` L81–L101 | F42 的 `laps` |

**关键耦合**：E5 的 `lat_acc_max=4.5` 同时决定 F14 的合并长度与控制器过弯限速。
调参时若把 `lat_acc_max` 调小，合并长度会变长（收敛更缓），弯道也会更早减速；
两者会一起改变注入后的恢复表现，比较实验时必须固定同一个参数文件。

---

## 12. 符号与单位

| 符号 | 含义 | 单位 | 出处 |
|---|---|---|---|
| \(T_{sim}\) | 仿真步长 | s | F01 |
| \(T_{wp}\) | waypoint 采样间隔 | s | F02 |
| \(v\) | 自车速度 | m/s | F17 |
| \(v_{set}\) | 命令行目标车速 | km/h | `--speed` |
| \(e_{lat}\) | 有符号横向误差（左正） | m | F05 |
| \(s\) | 沿参考线弧长 | m | F07/F20 |
| \(odo\) | 前向弧长里程（只增） | m | F21 |
| \(d_k\) | 第 k 点前视弧长 | m | F06 |
| \(L_{merge}\) | 横向偏移收敛长度 | m | F14 |
| \(\ell_k\) | 第 k 点横向偏移 | m | F12 |
| \(\theta\) | 航向/切向角 | rad | F08/F16 |
| \(\psi_{err}\) | 航向误差 | deg | F08 |
| \(\sigma\) | 注入方向（+左/−右） | — | F19 |
| \(\Delta_{lat}\) | 横向注入幅值 | m | F15 |
| \(\Delta\theta\) | 航向注入幅值 | deg | F16 |
| \(d_{edge}\) | 几何出界阈值 | m | F03 |
| \(d_{rec}, t_{rec}\) | 恢复距离/时间 | m, s | F26 |
| \(t_{sat}\) | 连续饱和时长 | s | F28 |
| \(r_{off}, r_{edge}\) | 出界帧占比 | 1 | F31/F32 |

量纲自检（最容易写错的几条）：

- F14：\([v]\cdot\sqrt{[m]/[m\cdot s^{-2}]} = (m/s)\cdot s = m\) ✓
- F28：计数 × 0.1 s = s ✓
- F32：布尔数组求均值 = 无量纲占比 ✓
- F35：`steer_abs_mean` 是无量纲归一化动作的均值，不是角度；换算成前轮角需 ×40°（`max_steering_deg`）✓

---

## 13. 实现层面的 8 个注意点

1. **`odo` 不是位移模**：F21 只累加正向弧长，倒车会“丢里程”；因此 F24/F29 的 50 m 是路程而非直线距离。
2. **`lat_after` 用注入前的 `s_car`**：F05 的参考点不重新投影，所以注入瞬间 \(|e_{lat}|\) 精确等于 \(\Delta_{lat}\)（误差仅来自数值投影）；后续 tick 才逐帧重新投影。
3. **`recovered` 无滞回、无驻留**：F25 只看第一次 \(|e_{lat}|\le0.5\)，擦边一次即算成功；若要更严格需加“连续 N tick”或“之后不再超 0.8 m”。
4. **单窗口饱和只记录不判**：`injection_log.csv` 的 `steer_sat_max_s` 不进 `checks`；PASS/FAIL 只看全局 F41。
5. **`action[1]` 是油门**：F44 量化的是纵向控制，不是转向；转向是连续的（除控制器内部 ±0.6 限幅）。
6. **`inj_count >= 3` 是固定阈值**：与 `--inject-every-m`、`--warmup-m`、`--quick` 无联动；把 `--inject-every-m` 调得比 50 大很多时可能凑不满 3 次而 FAIL。
7. **`--offset-heading-deg` 取绝对值后截断**：负号不改变方向，方向只由 F19 的 \(\sigma\) 决定；写 `-20` 与 `20` 等价。
8. **quick 模式的“完成”有两种语义**：判据 F42 在 quick 下恒为 PASS；而 `metrics["completed"]` 在 quick 下是 `aborted is None`（L686）。看报告时以 `checks["inj_completed"]` 为准，看整圈统计时以 `completed` 为准。

---

## 14. 公式 → 代码位置索引

> F01–F47 的行号是 Hermite 版快照；2026-11-19 晚增补 J 类后整体下移
> （如 `lateral_error` 现为 L172、主循环里程段 L535）。以符号/函数名为准，新增条目见 §15。

| 编号 | 符号/名称 | 代码位置 |
|---|---|---|
| F01 | `DT` | L69 |
| F02 | `WP_DT` | L70 |
| F03 | `CARRIAGEWAY_EDGE_M` | L79 |
| F04 | `scope_hist` maxlen | L359 |
| F05 | `lateral_error()` | L151–L158 |
| F06 | `d = v*WP_DT*k` | L174 |
| F07 | `s_k = s_car + d` | L175 |
| F08 | `heading_err_deg` | L466、L533 |
| F09 | 左法向 `nx, ny` | L179 |
| F10 | `u = clip(d/merge_m)` | L180 |
| F11 | Hermite `h00` | L181 |
| F12 | Hermite `h10` | L182 |
| F13 | `psi0 / m0` | L183–L184 |
| F14 | `lat_k` + `wp_world` + `world_to_ego` | L185–L189 |
| F14b | 自动 `merge_len` | L505–L511 |
| F15 | 注入 `x, y` | L203–L204 |
| F16 | 注入 `heading` | L205、L449–L450 |
| F17 | `speed_ms = km/h/3.6` | L207 |
| F18 | `set_velocity` | L213 |
| F19 | `sign` 抽样 | L484–L503 |
| F20 | `ds` 回绕解卷 | L417–L422 |
| F21 | `odo += ds` | L423–L424 |
| F22 | `next_inject_odo` | L396、L474 |
| F23 | 注入触发条件 | L452–L453 |
| F24 | `d = odo - odo_m` | L545 |
| F25 | `recovered` | L547–L548 |
| F26 | `recover_dist_m/time_s` | L549–L550 |
| F27 | `lat_abs_max_m` | L546 |
| F28 | `_sat_run` / `sat_run_max` | L554–L557、L568–L572 |
| F29 | `complete` | L560、L606 |
| F30 | `rate` | L651 |
| F31 | `offroad_ratio` | L655 |
| F32 | `departure_ratio` | L656、L512 |
| F33 | `collisions` | L659 |
| F34 | `_pct()` | L661–L662 |
| F35 | 均值/极值聚合 | L697–L711 |
| F36–F42 | 7 条 checks | L664–L682 |
| F43 | `passed` | L717 |
| F44 | 油门量化 | L490 |
| F45 | Banner 闪烁 | L287 |
| F46 | 绘图降采样 | L760 |
| F47 | 卡死判据 | L592–L596 |

---

## 15. J 类：注入随机化、指令整形与倒数（7 条，2026-11-19 增补）

### F48 注入幅值随机抽样
- 代码：L412–L424 `_sample_offsets()`，由 L463–L469 `_plan()` 调用
- 公式：
  \[ |e_{lat}|_n \sim U\!\left(\ell_{\min},\ \ell_{\max}\right),\qquad
       |\psi|_n \sim U\!\left(\psi_{\min},\ \psi_{\max}\right) \]
- 默认区间：横向 1.5–4.0 m、航向 8–24°；显式给 `--offset-lateral` / `--offset-heading-deg`
  时退化为常数。航向上限再与 `MAX_HEADING_DEG = 45°` 取 min。
- 随机源：`np.random.default_rng(seed)`，同一 seed 的抽样序列完全可复现。
- 实测（整圈 211 次）：|lat| 落在 1.51–3.99 m（均值 2.74），|heading| 落在 8.0–23.9°
  （均值 16.9）——不再固定 3 m / 20°。

### F49 注入方向符号（每次计划）
- 代码：L484–L503 `_plan()`
- 公式（`--side-mode random`，默认）：
  \[ s_n = \begin{cases} -\sigma_n, & s_{n-1}=s_{n-2}=\dots=s_{n-k}=\sigma_n,\ k=3\\ \sigma_n, & \text{其他}\end{cases}\qquad \sigma_n\sim U\{-1,+1\} \]
  即每个点独立抽左右，但最多连续 3 次同侧（`MAX_SAME_SIDE_RUN`），避免纯随机的
  “四个左连在一起”看起来又像规律。另有 `alternate`（奇左偶右）、`left`/`right`（固定）。
- 预告、倒数、注入三处共用同一个 `plan`，所以屏上看到的幅度就是真正执行的幅度。
- 实测（整圈 211 次）：左 109 / 右 102，序列如
  `LLLRRLLRRRLRLLRRLLRLRLLRLRLLL…`，不再严格一左一右。

### F50 steer 变化率限制
- 代码：L280–L286 `CommandLimiter.apply()`（`apply` 入口在 L276）
- 公式：
  \[ \delta_k = \delta_{k-1} + \mathrm{clip}\!\left(\delta^{\rm cmd}_k - \delta_{k-1},
       -\dot\delta_{\max}DT,\ +\dot\delta_{\max}DT\right) \]
- 默认 \(\dot\delta_{\max}=2.0\ \mathrm{s^{-1}}\)，\(DT=0.1\) → 单 tick 最多变 0.2。
  限幅后打 `steer_limited` 标记，用于统计占比。

### F51 throttle/brake 变化率限制 + 制动幅度封顶
- 代码：L278–L279（制动封顶）、L287–L292（变化率）
- 公式：
  \[ u^\ast_k = \max\!\left(u^{\rm cmd}_k,\ -u_{\rm brake}\right),\qquad
       u_k = u_{k-1} + \mathrm{clip}\!\left(u^\ast_k - u_{k-1},
       -\dot u_{\max}DT,\ +\dot u_{\max}DT\right) \]
- 默认 \(\dot u_{\max}=2.5\ \mathrm{s^{-1}}\)（单 tick 最多变 0.25）、
  \(u_{\rm brake}=0.6\)（`--brake-max`，0 = 不封顶）。封顶是为了避免恢复段
  一脚踩死：未封顶时制动 pedal 会直接打到 -1.0。
- 作用对象是先做 0.1 吸附的油门（L716）。实测整圈：
  - 限幅前单 tick 可从 0.30 甩到 -1.00（13 /s），限幅后 **2.50 /s**；
  - 限幅只在 5.9% 的 tick 上生效，正常巡航几乎不动。

### F52 距下次注入的剩余距离
- 代码：L590
- 公式：
  \[ r_k = \max\!\left(odo_{\rm next} - odo_k,\ 0\right) \]
- 用于预告（\(r\le\) `pre_warn_m`）与倒数（\(r\le\) `countdown_m`）两种触发。

### F53 倒数剩余时间（按当前车速换算）
- 代码：L593、L607
- 公式：
  \[ t_{\rm est} = \frac{r_k}{\max(v_k,\ 0.5\ \mathrm{m/s})} \]
- 分母下限 0.5 m/s 防止停车时除零；结果同时显示在 Banner 倒数行、HUD 与
  控制台。倒数进入条件：\(0 < r_k \le \text{countdown\_m}\)（默认 5 m）。

### F54 平滑度指标
- 代码：L894–L907（计算）、L961–L966（判据）
- 公式：
  \[ \dot\delta_k = \frac{|\delta_k-\delta_{k-1}|}{DT},\quad
       \dot u_k = \frac{|u_k-u_{k-1}|}{DT},\quad
       a_k = \frac{v_k-v_{k-1}}{DT},\quad
       j_k = \frac{a_k-a_{k-1}}{DT} \]
- 判据：`cmd_steer_rate_max <= 2.0 /s`、`cmd_throttle_rate_max <= 2.5 /s`、
  `accel_abs_max_mps2 <= 6.5`；另报告 p95 与限幅占比。
- `drive_log.csv` 同时保存整形前原始值 `steer_raw` / `throttle_raw`，用于对比画图
  （`plots.png` 第 3 行灰色虚线 = 原始指令，实线 = 限幅后实际下发值）。
- **加速度判据只统计车身在路面内的 tick**：
  \[ a_k\ \text{计入统计} \iff \max_{|j-k|\le 0.3\,{\rm s}} |e_{lat,j}| \le
     L_{\rm edge} - w_{\rm body} \]
  其中 \(L_{\rm edge}=5.25\ \mathrm{m}\)（参考线到最窄侧路缘）、\(w_{\rm body}=1.0\ \mathrm{m}\)。
  原因：|lat| 大到车身压过路缘时，Bullet 磨擦会在单 tick 吃掉 0.66 m/s 车速
  （油门根本没动），而且突变往往滞后一两拍才出现，那是蹭路缘而不是控制急变。
  带蹭路缘的原始峰值仍作为 `accel_abs_max_mps2` 报告。
- 实测（整圈）：\(\dot\delta_{\max}=2.00\)、\(\dot u_{\max}=2.50\)、
  路内 \(|a|_{\max}=6.24\ \mathrm{m/s^2}\)（原始峰 6.52，来自蹭路缘）；
  限幅前对应为 2.55 / 13.0 / 11.56 / 104.8。