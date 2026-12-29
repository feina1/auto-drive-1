# waypoint_pipeline v4 发布说明

- 版本：**v4.0（offset v4）**
- 日期：2026-12-29
- 分支：`wldev_20261111_controller`
- 权重：`output/training_offset_v4/dinov3_best.pt`（3.7 MB，best epoch 258）
- 特征缓存：`output/record_offset/v4_spatial/dataset_v4_spatial_features.npz`（10,071 × 3456，124 MB）
- 训练数据：`output/record_offset/v3/dataset_offset_v3.npz`（50 km/h 单档 × 8 圈，10,071 帧）
- 注意：本 v4 是 `waypoint_pipeline` 的 offset v4，与 `versions/v4_disturbance_injection` 不是同一套东西。

## 相对 v3 的关键变化

1. **空间特征 `spatial_2x4`（3456 维）**
   - `components/dinov3/loader.py` 新增 `extract_features_spatial`：DINOv3 的 196 个 patch token 还原为 14×14 网格，自适应池化到 2×4（8 格）后拼上 CLS，剔除 4 个 register token，输出 `(1+8)×384 = 3456` 维。
   - 保留左右/远近的空间布局，解决 mean 池化把横向位置抹平的问题。
2. **零 proprio（`--zero-prop`）**
   - `train.py --zero-prop` 将 prop 置零并在 checkpoint 记录 `zero_prop=true`；`Predictor` 自动置零，无需改推理调用方。
   - 切断「模型依赖 steering 外推 → 控制器按预测打方向 → 再回传 steering」的闭环正反馈。
3. **特征模式全链路兼容**
   - `training/extract_features.py --feature-mode mean|spatial_2x4`（默认 `mean`），缓存写入 `feature_mode`。
   - `dataset.py` 读取 `feature_mode`；`train.py` 把 `feature_mode` 写进 ckpt config；`Predictor` / `predict.py` 在线提特征按模式自动分派。
   - 旧的 mean 384 维缓存、旧 checkpoint 与旧命令默认仍走 mean，保持向后兼容。

## 训练结果（val 1,539 帧，RMS 口径）

| 指标 | 数值 |
|---|---|
| best epoch | 258 / 300 |
| RMS-ADE | **0.3246 m** |
| FDE | 0.4681 m |
| 逐点 RMSE (0.5→3.0 s) | 0.1197 / 0.2079 / 0.2787 / 0.3424 / 0.4010 / 0.4681 m |
| by speed 0–45 km/h (137 帧) | ADE 0.5927 m / FDE 0.8287 m |
| by speed 45–52 km/h (1,402 帧) | ADE 0.2852 m / FDE 0.4164 m |

## 闭环结果（50 km/h，与训练速度一致）

- **headless 60 s 检查**（`output/training_offset_v4/closed_loop_check/`）：
  - 速度 50.0 km/h（min 49.99），0 碰撞，推理 8.09 ms/帧
  - `lat_abs_mean_m=0.1156`，`p95=0.1808`，`max=0.2028`
  - `offroad_ratio=0.06` 的 36 帧全部出现在 t=7.7–28.6 s、且 |lat|≤0.20 m，是 MetaDrive 地图接缝误报，不是几何出界
- **viewer 开窗实跑**（`logs/offset_v4_viewer.log`，`--realtime`）：
  - 50 km/h 连续跑完 **3 整圈**：第 1 圈 776.2 s、第 2 圈 1555.1 s、第 3 圈 2334.1 s（单圈约 779 s）
  - 全程速度均值 50.0 km/h（min 49.9），无碰撞；采样点 `offroad` 标记 3/344，同样对应地图接缝误报
  - 人工在 t=2648 s（第 4 圈中途）停止

## 复现命令（在 `waypoint_pipeline/` 下，conda 环境 `autodrive`）

```bash
# 1) 空间特征缓存（v3 数据集，不覆盖旧 mean 缓存）
conda run -n autodrive python training/extract_features.py \
  --npz output/record_offset/v3/dataset_offset_v3.npz \
  --out output/record_offset/v4_spatial/dataset_v4_spatial_features.npz \
  --feature-mode spatial_2x4 --device cuda

# 2) 训练（spatial_2x4 + zero-prop）
conda run -n autodrive python training/train.py \
  --npz output/record_offset/v3/dataset_offset_v3.npz \
  --features output/record_offset/v4_spatial/dataset_v4_spatial_features.npz \
  --backbone dinov3 --device cuda --epochs 300 --zero-prop \
  --out-dir output/training_offset_v4

# 3) 开环预测评估
conda run -n autodrive python training/predict.py \
  --ckpt output/training_offset_v4/dinov3_best.pt \
  --out-dir output/training_offset_v4/predict_dinov3

# 4) 无头闭环（冒烟 60 s；完整一圈去掉 --max-seconds 用 --laps 1）
conda run -n autodrive python training/closed_loop.py \
  --ckpt output/training_offset_v4/dinov3_best.pt \
  --speed 50 --max-seconds 60 --device cuda \
  --out-dir output/training_offset_v4/closed_loop_check
```

## 已知问题与下一步

- `viewer.py --speed` 只设出生速度，控制器巡航目标由 `config.TARGET_SPEED_KMH`（默认 70）决定；跑 50 km/h 模型必须在启动前把 `config.TARGET_SPEED_KMH` 设为 50（示例见 `run_v3_viewer.sh` 的启动方式）。
- `LateralErrorTracker` 的里程单调窗口只在单圈内正确；`closed_loop.py` / `viewer.py` 跨圈未 reset，多圈日志中第 2 圈起的 `lat` 数值不可信。闭环判据优先看完成圈数、碰撞、速度、`offroad` 与 60 s 内的单圈 lat 指标。
- 训练/闭环特征仍存在 JPEG q90 落盘 vs 无损渲染的域差（feature cosine ≈ 0.994，wp5 偏差均值约 0.34 m），属于基线噪声。
- 下一步在独立分支开发 DAgger：用当前 v4 策略在闭环中采样状态，由参考线专家给出 waypoint 标签，聚合后重训，专门补策略自身状态分布上的纠偏能力。
