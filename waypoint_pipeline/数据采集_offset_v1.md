# 偏移回线数据采集（record_offset.py）

一句话：上一版采的是"车开得笔直"的数据；这一版采的是"车被掰歪之后怎么自己开回来"的数据。
GT 用**车真实开出来的轨迹**（`wp_actual`），图片只在注入窗口和相邻正常段采，注入 : 正常 = 3 : 7。

## 上一版是怎么采的

`collect_trajectory.py`：专家（Pure Pursuit + PID）无头跑 1–5 圈，每圈一档速度，
10 Hz 记全部遥测，5 Hz 存 640×360 前视 jpg，**全程不停**；过终点后再多跑 6 s，
保证末尾帧也有完整未来。
`make_waypoints.py`：把轨迹变成标签——每个 10 Hz 帧向后取 0.5/1.0/…/3.0 s 共 6 个点，
转到 ego 系（x 前 y 左），得到 `dataset_waypoints_5laps.npz`。

问题：模型只见过"稳稳在线上、速度不同"的画面；一旦车被掰出去，它没学过"这时候该往哪打"。

## 这一版变了什么

1. **采什么帧**：只在"注入窗口"（注入瞬间 → 回线完成后再 1 s，或 50 m 上限）和
   "两次注入之间的正常段"采图，不再全程录。注入瞬间强制先抓一张，之后 0.5 s/张。
   注入前 3 s 的帧不采——那几帧的未来会跨过瞬移点，`wp_actual` 会变成假轨迹。
2. **GT 换成真的**：每帧等 3 s，用车辆真实走过的位置回填 6 个点（`wp_actual`，主标签）；
   同时用参考线 + Hermite 合并算一份理想回线（`wp_ref`）备查。两份都是
   6 点 / 0.5–3.0 s / ego 系，字段同名同形，训练只取 `wp_actual`。
3. **配比 3:7**：注入帧全留，正常帧按 `--recover-ratio 0.3` 反推需要多少张（≈2.33 倍），
   多了等间隔抽掉、少了照实写进 `meta.json`，不偷偷凑数。
4. **切分防泄漏**：按"注入窗口 id"和"正常段 30 s 时间块"整组切 train/val，
   不做按帧随机切（同一窗口相邻帧高度相关）。
5. **数据管理**：一个版本一个目录，`meta.json` 记 git commit + 脚本 sha1 + 全部参数 + 统计；
   没进 npz 的图直接删掉（`frames.jsonl` 里对应 `img` 置空），不留孤儿文件；
   覆盖已有版本必须显式 `--overwrite`。

## 产物

```
output/record_offset/<version>/
  images/s56/f000123_t0011.10.jpg   640×360 jpg，按速度档分子目录
  frames.jsonl                      10 Hz 全量遥测（含没有图的帧，事后查用）
  dataset_offset_<version>.npz      只含有图帧，训练直接用
  meta.json                         版本 / 参数 / git / sha1 / 统计 / GT 口径
  summary.md                        人话小结（这次采了多少、比例多少）
```

npz 字段：`img, frame_id, t, kind, inj_id, speed_kmh, target_speed_kmh, lat_err,
heading_err_deg, steer, throttle, xy, heading, odo_m, wp_actual[N,6,2], wp_ref[N,6,2], split`
（`kind` 0=正常段 1=回线段；`split` 0=train 1=val；图片用 `run_dir / img` 拼路径）。

## 怎么用

```bash
cd ~/下载/wlwork/auto-drive-1/waypoint_pipeline

# 冒烟：3 次注入，约 1 分钟
conda run -n autodrive --no-capture-output python record_offset.py \
    --speeds 56 --version v0_smoke --out-root output/record_offset_smoke \
    --max-injections 3 --inject-every-m 200

# 正式：五档速度 × 每档 20 次注入（约 20–25 分钟，约 2600 张图 / 100 MB）
conda run -n autodrive --no-capture-output python record_offset.py \
    --speeds 40,48,56,64,72 --version v1
```

想肉眼看偏移效果，用 `validate_controller_offset.py --render`（不产训练数据）。

## 版本与数据管理规则

- `output/record_offset/v1`、`v2`…：**一次完整、可训练的采集 = 一个版本**。
  速度档、注入幅度、种子、采集脚本任一变化就开新版本号，绝不覆盖旧版。
- 采集前先把脚本提交：`meta.json` 里的 `git_commit` + `script_sha1` 是这份数据的身份证；
  训练记录里必须写明用的是哪个 dataset 版本，v1/v2 不混训（要做混合实验就单独开版本并写明）。
- 冒烟数据不要占版本号，放 `output/record_offset_smoke/` 这类目录，随时可删。

## 口径与注意

- 6 点 = 0.5/1.0/1.5/2.0/2.5/3.0 s，ego 系 x 前 y 左，单位米；与 5laps 完全一致，训练侧不用改。
- `wp_actual` 是车真实开出来的轨迹（含控制器自己的特性）；`wp_ref` 只是"理想回线"对照。
- 段尾、碰撞前不足 3 s 的帧会被丢弃，数量记在 `meta.dropped_no_future`。
- 拍图数 > 入库数是正常的：`meta.dataset.images_written`（拍）/ `images_kept`（入库，删了 `images_removed` 张）。
  被删的是三类——注入前 3 s 的帧、段尾未来不足 3 s 的帧、3:7 抽样被抽掉的正常帧。
- 跑完自检一行：`images_kept == npz 行数 == images/ 下 jpg 数`，不等就说明产物不完整，别拿去训。
- 默认注入间隔 200 m：间隔太小（如 50 m）正常帧数量不够，实际比例会高于 30%，`meta` 里会写实际值。