# 2026-11-19 节点纪要：baseline 封版 + 偏移数据 / 影子模式计划

## 0. 今日结论

1. **v1 基座封版**：用「专家沿参考线正常行驶、无任何偏移点」的数据（baseline-v2）
   和现行训练配方，作为第一版基座模型（v1）。数据侧校验 97/97 通过，
   提交 `f0ecdd1`；v1 代码提交 `7fba7b8`（新增 `viewer.py`、`training/train_interleaved.py`，
   `validate_controller.py` 改为 0 速度起步）。
2. **baseline-v2 只读**：后续所有偏移、困难、影子数据都另立数据集与目录，不回改 v2。
3. 今天起进入「让控制器和模型见偏离状态」的阶段，共四步：
   偏移注入验证控制器 → 影子模式采困难样本 → 合并训练 → 两版对比。

四条工作原则：

- 原脚本不动，新功能一律新脚本、平行实现；
- 调控制器参数写新文件，不覆盖 `output/best_geo_params.json`；
- 新数据与 baseline-v2 **格式完全相同**，但目录不同；
- 每一版模型、每一批数据都要能单独复现和对照。

---

## 1. 总体路线

| 步骤 | 目的 | 新文件（计划） | 产物 |
|---|---|---|---|
| 1 偏移注入 | 检验控制器能否从偏离状态拉回 | `validate_controller_offset.py` | 注入日志 + 恢复指标 + 曲线 |
| 2 影子采集 | 模型开车时自动录“偏得厉害”的片段 | `shadow_collect.py` | 新数据集（同格式、新目录） |
| 3 合并训练 | v2 数据 + 影子数据一起训练 | `merge_datasets.py`（或直接在训练 CLI 支持多源） | v2 模型 checkpoint |
| 4 验证对比 | v1 vs v2，离线 + 闭环 | 复用 `predict.py` / `report.py` | `reports/vN` + `ITERATION_LOG` |

---

## 2. 第一步：偏移注入 + 控制器恢复验证

### 2.1 定位

与 `validate_controller.py` **平行**的新脚本 `validate_controller_offset.py`：

- 不改 `validate_controller.py` 的任何逻辑（原脚本继续做“无偏移自证”）；
- 复用同一套组件：`ReferencePath`、`make_wp`、`GeometricController`、`LapCounter`、`traj_utils`；
- 车辆从 **0 速度** 起步（`spawn_velocity=[0,0]`，与当前 `validate_controller.py` 一致），
  加速到巡航速度后开始注入。

### 2.2 注入方式

沿参考线每行驶 **约 50 m** 注入一次，注入内容为：

1. **横向平移**：把 ego 沿参考线法向平移一段距离（默认 3.0 m，约一个车道宽）；
2. **航向偏转**：同时把车头相对参考线切向偏转一个角度（默认 ±20°）；
3. 偏转后车头必须仍然朝前，**角度绝对值不超过 45°**。

注入后不做任何“纠正”，立刻进入正常控制循环：重新生成 6 点 waypoints →
控制器输出 steer/throttle → 车辆自行回线。回线过程就是控制器能力的证据。

**waypoints 必须从自车位姿出发**：直接取参考线上的点会让首点瞬间横移 3 m，
ego 系里形成一个 41° 的大折角，`polyline_curvature` 把它当急弯，曲率限速把
56 km/h 砸到 20 km/h。因此实现里改用三次 Hermite（`make_wp_merge`）：

- d = 0 处的位置和斜率就是自车当前位姿（横向偏移 + 航向误差）；
- d ≥ 合并长度处回到参考线且与参考线平行；
- 合并长度默认 = 2 × 纯跟踪前视距离（56 km/h 约 23 m），短了会触发曲率限速、
  长了控制器看不完（前视只有 11 m）导致回线过慢。

实测（56 km/h, 3 m / 20°）：回线中位 34.5 m、最长 34.6 m，车速只从 55
降到 43 km/h，不再出现 20 km/h 的假急弯刹停。

### 2.3 参数（建议默认值）

| 参数 | 默认 | 范围 | 说明 |
|---|---|---|---|
| `--inject-every-m` | 50 | 20–200 | 按累计里程触发 |
| `--lateral-min` / `--lateral-max` | 1.5 / 4.0 m | 1.0–4.5 | 横向幅值**每个注入点独立均匀随机**（seed 固定可复现） |
| `--heading-min-deg` / `--heading-max-deg` | 8 / 24 | 0–45 | 航向幅值同样区间随机，与横向同侧 |
| `--offset-lateral` | 不填（随机） | 1.0–4.5 | 显式给出则退化为固定横向幅值 |
| `--offset-heading-deg` | 不填（随机） | 0–45 | 显式给出则退化为固定航向幅值 |
| `--side-mode` | `random` | random / alternate / left / right | 默认每点独立抽左/右，但最多连续 3 次同侧；`alternate` 为旧的严格交替；`--no-alternate` = `left` |
| `--speed` | 56 | 40–72 | 巡航速度，可扫描 5 档 |
| `--inject-mode` | `teleport` | teleport / smooth | 默认瞬时位姿注入，可复现；平滑横移作为后续选项 |
| `--merge-m` | 0 | 0–40 | waypoints 合并长度；0 = 2×前视距离自动 |
| `--heading-blend` | 1.0 | 0–1 | 合并曲线贴合航向误差的程度；1 = 首段与车头相切 |
| `--countdown-m` | 5 | 0–20 | 距注入点 ≤ 该距离开始按距离倒数，剩余时间 = 剩余距离 / 当前车速 |
| `--steer-rate-max` | 2.0 | 0=关闭 | steer 变化率上限（归一化 /s），超出的单 tick 增量被截断 |
| `--throttle-rate-max` | 2.5 | 0=关闭 | throttle/brake 变化率上限（归一化 /s） |
| `--brake-max` | 0.6 | 0=不封顶 | 制动踏板幅度上限；封顶后恢复段峰值减速度约 6 m/s² |
| `--params` | 新文件 | — | 见 §2.5 |

指令整形前后对比（整圈，211 次随机注入）：

| 量 | 限幅前（旧日志） | 限幅后（默认参数） |
|---|---|---|
| 单 tick 最大油门变化 | 13.0 /s（0.30 → -1.00） | **2.5 /s** |
| 单 tick 最大转向变化 | 2.55 /s | **2.0 /s** |
| 纵向加速度峰值（路内） | 11.6 m/s² | **6.24 m/s²**（判据 ≤ 6.5；含蹭路缘原始峰 6.52） |
| 加速度 p95 | 8.5 m/s² | **3.9 m/s²** |
| jerk 峰值 | 105 m/s³ | **29.5 m/s³** |

限幅只作用在 1.7%（steer）/ 5.9%（throttle）的 tick 上，正常巡航几乎不受影响；
回线能力未退化：210/210 窗口在 50 m 内回到 ±0.5 m，中位 33.1 m、最长 36.6 m。
方向实测左 109 / 右 102（`side_mode=random`），幅值实测 |lat| 1.51–3.99 m、
|heading| 8.0–23.9°，均值 2.74 m / 16.9°。

> 加速度判据只统计「车身仍在路面内」的 tick（前后 0.3 s 内 |lat| 都 ≤ 5.25−1.0 m）：
> |lat| 大到车身压过路缘时，Bullet 磨擦会在单 tick 吃掉 0.66 m/s 车速（油门根本没动），
> 且突变常滞后一两拍，那是蹭路缘而非控制急变；原始峰值作为参考量照常报告。

### 2.4 可视化提醒

注入时刻在 MetaDrive 窗口内给出**弹窗式 Banner 提示**（显示 3 s，不阻断仿真）：

- 屏幕上方大字闪烁：`OFFSET INJECTION #3`；
- 同时显示本次数值：横向 `+3.0 m`、航向 `-20°`、累计里程 `152.4 m`、距离下次注入 `50 m`；
- 记录到 `injection_log.csv`（时刻、里程、横向、航向、方向）；
- 可选：macOS 系统通知（`osascript`），失败不影响主流程。

**倒数提醒**（2026-11-19 新增）：

- 距注入点 ≤ `--pre-warn-m`（默认 15 m）先出一次 `INCOMING INJECTION #n`，带本次随机幅度；
- 距注入点 ≤ `--countdown-m`（默认 5 m）进入倒数，每 tick 刷新：
  `#n INJECTION IN 3.2 m (~0.21 s)` —— 米数按距离，秒数由**当前车速**换算
  （`t ≈ 剩余距离 / v`，车速越低倒数停留越久）；
- 控制台同步打印：`[offset] 倒数 3.2 m → #7 lateral +2.91 m heading +18.8° 约 0.21 s 后`；
  每跨 1 m 打一行；5 m 在 56 km/h（≈15.5 m/s）下只需 0.32 s，10 Hz 采样一般 3–4 行。

### 2.5 参数文件与产物

- 新参数文件：`output/controller_offset_params.json`；
- 读取顺序：`--params` 指定文件 → 该文件不存在时退回 `config.GEO_PARAMS`；
- **绝不写回** `output/best_geo_params.json`（那是原控制器的调参结果）；
- 产物目录 `output/validate_controller_offset/`：
  - `metrics.json`：注入次数、每次恢复距离/时间、最大横向误差、出界/碰撞、完成圈数；
  - `drive_log.csv`：10 Hz 行驶日志（含注入标记；`steering`/`throttle_brake` 是实际下发值，
    `steer_raw`/`throttle_raw` 是整形前的控制器原始值）；
  - `injection_log.csv`：注入记录；
  - `plots.png`：轨迹（注入点按左/右着色）+ 横向/航向误差 + 速度 + 原始 vs 下发指令 + 变化率与加速度；
  - `inject_random.png`：随机性专图——每次注入的方向与幅值律、横/纵幅值散布图。

### 2.6 验收标准（建议）

| 项 | 判据 |
|---|---|
| 恢复 | 每次注入后 50 m 内横向误差回到 ±0.5 m |
| 安全 | 全程 0 碰撞；出界帧占比 ≤ 2%（与专家基线同量级） |
| 控制 | 转向饱和（\|steer\| ≥ 0.55）连续不超过 1 s |
| 完成 | 至少完整跑 1 圈；5 档速度都可选跑 |

### 2.7 已定与待确认

已定（2026-11-19 晚）:
- 幅值改为随机：|lat| ∈ [1.5, 4.0] m、|heading| ∈ [8, 24]°，每点独立抽取；
- 方向改为随机（`--side-mode random`），最多连续 3 次同侧；严格交替保留为 `alternate`；
- 指令加变化率限制（steer 2.0 /s、throttle 2.5 /s）与制动幅度封顶 0.6。

待确认:
- 4.0 m 已经贴到 5.25 m 路缘，几何出界占比升到 1.48%（仍 ≤ 2%），是否要收到 3.5 m；
- 瞬时平移（teleport）是否可接受，还是必须平滑横移。

---

## 3. 第二步：影子模式困难样本采集

### 3.1 定位

新脚本 `shadow_collect.py`，跑在 MetaDrive 里，同时有两个“驾驶员”：

> `viewer.py` 已经有「模型 → waypoints → 控制器」的完整链路，可直接作为本脚本的骨架。

| 角色 | 内容 |
|---|---|
| 主驾驶 | model-v1：相机图 → waypoints → `GeometricController` → 动作 |
| 影子 | 参考线 → waypoints → `GeometricController`，只计算不进动作 |

两者各自得到一条“本时刻应在的位置 / 期望轨迹”。当主驾驶相对影子的**横向偏差超过 6 m**
时，认为模型已经明显偏离正常走线，进入录制状态。

### 3.2 触发与录制

| 项 | 值 | 说明 |
|---|---|---|
| 触发阈值 | 横向偏差 > 6 m | 连续 5 个 tick（0.5 s）确认，防抖动 |
| 录制窗口 | 触发后连续 10 s | 10 Hz 遥测 = 100 帧 |
| 图像密度 | 2 Hz | 10 s 内 20 张图，与 baseline-v2 一致 |
| 冷却 | 10 s | 一次录制结束后至少 10 s 不再触发，避免重叠 |
| 单次上限 | 10 s | 到点强制结束，车辆继续行驶 |

### 3.3 数据格式与目录

与 baseline-v2 **完全同格式**（18 个 npz 字段 + `_meta.json`），只是目录不同：

```
waypoint_pipeline/output/
├── dataset_waypoints_shadow_v1.npz          # 新数据（同格式）
├── dataset_waypoints_shadow_v1_meta.json
├── images_shadow_v1/                        # 2 Hz 图像
└── shadow_trigger_log.json                  # 每次触发的原因/时刻/偏差
```

`image_path` 仍写相对 npz 所在目录的路径，因此合并训练时 npz 必须放在 `output/` 下，
两个图片目录都在 `output/` 内。

### 3.4 验收标准（建议）

- 一次采集至少触发 3 段，每段 10 s、20 张图；
- 触发日志能对应到具体偏差值与时刻；
- 数据字段与 v2 逐项一致（用同一套 `make_waypoints` 逻辑生成标签）；
- 0 碰撞或碰撞片段单独标注，不混入正常训练段。

### 3.5 待确认

- “两者偏差 6 m”是主驾驶与参考线的**横向误差**，还是两条轨迹的**点距**；
- model-v1 的 checkpoint 路径（本机 `output/training/` 目前只有冒烟产物，正式 ckpt 待训练方给出）；
- 影子侧是否也用 model 的 waypoints，只是控制器不同（当前方案：参考线几何）。

---

## 4. 第三步：合并训练

### 4.1 数据合并

- 新脚本 `merge_datasets.py`（或扩展 `train.py` 支持多 npz）：
  - 输入：`dataset_waypoints_5laps.npz`（v2）+ `dataset_waypoints_shadow_v1.npz`；
  - 输出：`output/dataset_waypoints_merged.npz` + meta；
  - 图像路径保持相对 `output/`，两套图片目录都不动；
  - 打上来源标记 `source`（`baseline` / `shadow`），供划分与统计使用。

### 4.2 划分（必须避免泄漏）

建议：

- baseline：第 1–4 圈训练、第 5 圈验证（保持现行规则）；
- shadow：按“录制段”划分，80% 段进训练、20% 段进验证；
- **验证集必须同时包含 baseline 第 5 圈和 shadow 留出段**，否则测不出偏移场景的泛化；
- 已有 `training/train_interleaved.py` 是另一种“每圈均匀抽帧”的划分思路，
  可作为对照实验，但合并数据仍要按来源分别处理。

### 4.3 训练

```bash
python training/extract_features.py --npz output/dataset_waypoints_merged.npz --device cuda
python training/train.py --npz output/dataset_waypoints_merged.npz --device cuda \
    --out-dir output/training/merged_v2
```

超参、损失、归一化常数全部沿用 v1 配方，不改；只改数据与划分。

---

## 5. 第四步：验证与两版对比

### 5.1 离线

| 模型 | 验证集 A：baseline 第 5 圈 | 验证集 B：shadow 留出段 |
|---|---|---|
| v1 | ADE / FDE / 分点 RMSE | ADE / FDE |
| v2（合并训练） | 同上 | 同上 |

重点看：v2 在 shadow 段是否明显优于 v1，同时在 baseline 第 5 圈不退化。

### 5.2 闭环

- `validate_controller_offset.py`：同一注入点、同一 seed、同一速度，跑 v1 与 v2 各一遍；
  对比恢复距离、恢复时间、最大横向误差、出圈/碰撞；
- `viewer.py`：人工目视两版在同一场景下的表现；
- 速度扫描：40/48/56/64/72 各跑 1 圈。

### 5.3 报告

```bash
python training/report.py --version auto --title "v2 合并数据" \
    --ckpt output/training/merged_v2/dinov3_best.pt
```

- 产出 `reports/vN/summary.png` + `summary_metrics.json`，同步 `latest/`；
- 读图点评追加进 `ITERATION_LOG.md`；
- 对外只交付 `reports/latest/summary.png`。

---

## 6. 文件与目录约定

| 用途 | 路径 | 状态 |
|---|---|---|
| 原控制器验证（不动） | `validate_controller.py` | 已存在 |
| 偏移注入验证 | `validate_controller_offset.py` | 待新建 |
| 新控制器参数 | `output/controller_offset_params.json` | 待生成 |
| 偏移验证产物 | `output/validate_controller_offset/` | 待生成 |
| 影子模式采集 | `shadow_collect.py` | 待新建 |
| 影子数据 | `output/dataset_waypoints_shadow_v1.npz` + `images_shadow_v1/` | 待生成 |
| 合并数据 | `output/dataset_waypoints_merged.npz` | 待生成 |
| v2 模型 | `output/training/merged_v2/dinov3_best.pt` | 待训练 |

---

## 7. 风险与待确认

1. **模型 v1 的 ckpt**：本机 `output/training/` 只有冒烟运行，正式 v1 checkpoint 的位置与版本
   需要在影子模式前确认（训练方给出路径、训练配置、验证 ADE）。
2. **注入是否可接受瞬移**：瞬移会产生物理瞬态（悬架/速度方向），如果影响控制器评估，
   改成 0.5 s 平滑横移。
3. **6 m 阈值**：先用 6 m，若触发过频/过少，按触发日志调整到 4–8 m。
4. **碰撞片段**：影子采集可能包含碰撞；这些片段是否入训，需要先标注、再决定。
5. **数据量**：影子数据是“困难样本”，与 v2 合训时建议控制采样权重，避免把正常走线带偏。

---

## 8. 下一步（按顺序）

1. 写 `validate_controller_offset.py`，先跑 `--quick`（90 s）确认注入与提示正常；
2. 用默认 3.0 m / ±20° 跑整圈，产出首版恢复指标；
3. 调参数（写 `controller_offset_params.json`），直到恢复判据稳定；
4. 接 model-v1，写 `shadow_collect.py`，先采 3 段验证格式；
5. 合并数据、训练 v2、出报告与对比。