"""偏移回线数据采集 (offset recovery dataset, v1).

与 collect_trajectory.py (专家匀速跑整圈, 全程 5 Hz 存图) 的区别:
这里采的是"被偏出去再自己开回来"的样本 —— 每 --inject-every-m 把车沿
参考线法向瞬移 1.5-4 m、车头相对切向偏 8-24°, 控制器自行回线;
只在 "注入窗口" 与 "注入之间的正常巡航段" 存图, 不存全程。

每帧两份 GT (ego 系, x 前 y 左, 6 点 = 未来 0.5/1.0/.../3.0 s):
  wp_actual  车真实开出来的未来轨迹 (主标签; 采集时等 3 s 才能回填)
  wp_ref     参考线经 Hermite 合并得到的理想回线 (备查, 与控制器 waypoints 同源)

产物 (output/record_offset/<version>/):
  images/s56/...jpg                640x360 jpg, 由门控决定存哪些帧
  frames.jsonl                     10 Hz 全量遥测 (含无图帧, 便于事后查)
  dataset_offset_<version>.npz     有图帧 + wp_actual/wp_ref + split, 训练直接用
  meta.json                        版本/参数/git commit/统计/GT 口径
  summary.md                       人话小结

配比: 注入帧全留, 正常帧按 --recover-ratio (默认 0.3) 抽样 ——
      目标 3 注入 : 7 正常; 正常帧不够时保留实际并写进 meta。

用法:
    python3 record_offset.py --speeds 56 --version v1
    python3 record_offset.py --speeds 40,48,56,64,72 --version v1 --max-injections 20
    python3 record_offset.py --speeds 24,32,40,48,56,64,72,80 --version v2 \
        --max-injections 50 --recover-ratio 0.2 --max-seconds-per-speed 1700
    python3 record_offset.py --speeds 50 --laps 8 --version v3 --recover-ratio 0.2
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

import config
import traj_utils as tu
from controllers import GeometricController
from make_waypoints import world_to_ego
from traj_utils import wrap_to_pi
from validate_controller import ReferencePath
from validate_controller_offset import (
    CommandLimiter,
    MAX_SAME_SIDE_RUN,
    MERGE_HEADING_BLEND,
    MERGE_LOOK_GAIN,
    MERGE_MAX_M,
    MERGE_MIN_M,
    RECOVER_TOL_M,
    RECOVER_WINDOW_M,
    SPEED_READY_FRAC,
    lateral_error,
    load_params,
    make_wp_merge,
    teleport_injection,
    _sample_offsets as sample_offsets,
)

DT = config.SIM_DT                    # 0.1 s
WP_COUNT = config.WP_COUNT            # 6
WP_DT = config.WP_DT                  # 0.5 s

DEFAULT_IMG_DT_RECOVER = 0.5          # 注入窗口内 0.5 s 一张
DEFAULT_IMG_DT_CRUISE = 0.5           # 正常段 0.5 s 一张 (与 5laps 一致)
DEFAULT_RECOVER_TAIL_S = 1.0          # 回线后再多采 1 s (之后就是普通巡航帧)
DEFAULT_EVERY_M = 200.0               # 注入间隔 200 m: 天然接近 3:7, 打包再精确抽
DEFAULT_MAX_INJ = 20                  # 每档速度的注入次数
DEFAULT_MAX_S_PER_SPEED = 900.0
DEFAULT_RECOVER_RATIO = 0.3           # 注入帧占最终数据集的比例
DEFAULT_VAL_FRAC = 0.15
GROUP_BLOCK_S = 30.0                  # 正常帧切分: 每 30 s 一块, 避免相邻帧跨集泄漏
MIN_SPEED_KMH = 5.0                   # 废帧门控: 低于此车速 (reset 后静止/卡住) 不采
DEPARTURE_LAT_M = 5.25                # 出界门控: 几何出界 (2-0.5)*3.5 m, 正常段帧不采


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=Path(__file__).parent, capture_output=True,
                             text=True, timeout=3)
        return (out.stdout or "").strip() or None
    except Exception:
        return None


def _script_sha1():
    import hashlib

    return hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]


def _future_wp(hist, t0):
    """回填 t0 起未来 0.5..3.0 s 的 6 个点 (world), 数据不够返回 None。"""
    arr = np.asarray(hist, dtype=float)          # [N,3] = t,x,y
    if len(arr) < 2:
        return None
    ts = t0 + np.arange(1, WP_COUNT + 1) * WP_DT
    if ts[-1] > arr[-1, 0] + 1e-6:
        return None
    if ts[0] < arr[0, 0] - 1e-6:
        return None
    wx = np.interp(ts, arr[:, 0], arr[:, 1])
    wy = np.interp(ts, arr[:, 0], arr[:, 2])
    return np.stack([wx, wy], axis=-1)


def _ref_wp(ref, x, y, heading, v_ms, s_car, lat, ctrl, merge_m):
    """wp_ref: 参考线上按当前车速折算的 6 点 (与控制器同源, ego 系)。"""
    if merge_m > 1e-6:
        merge_len = float(merge_m)
    else:
        look = float(np.clip(ctrl.p["look_base"] + ctrl.p["look_scale"] * v_ms,
                             ctrl.p["look_min"], ctrl.p["look_max"]))
        merge_len = float(np.clip(MERGE_LOOK_GAIN * look, MERGE_MIN_M, MERGE_MAX_M))
    wp_ego, _, _, _ = make_wp_merge(ref, (x, y), heading, v_ms, s_car, lat,
                                    merge_len, MERGE_HEADING_BLEND)
    return np.asarray(wp_ego, dtype=float), merge_len


def record(speeds, version="v1", out_root=None, overwrite=False, seed=0,
           inject_every_m=DEFAULT_EVERY_M, lateral_min=1.5, lateral_max=4.0,
           heading_min_deg=8.0, heading_max_deg=24.0, side_mode="random",
           warmup_m=100.0, img_dt_recover=DEFAULT_IMG_DT_RECOVER,
           img_dt_cruise=DEFAULT_IMG_DT_CRUISE,
           recover_tail_s=DEFAULT_RECOVER_TAIL_S,
           max_injections=DEFAULT_MAX_INJ, max_seconds_per_speed=DEFAULT_MAX_S_PER_SPEED,
           laps=0, merge_m=0.0, steer_rate_max=2.0, throttle_rate_max=2.5, brake_max=0.6,
           recover_ratio=DEFAULT_RECOVER_RATIO, val_frac=DEFAULT_VAL_FRAC,
           verbose=True):
    out_root = Path(out_root or (config.OUT_DIR / "record_offset"))
    run_dir = out_root / str(version)
    if run_dir.exists():
        if not overwrite:
            raise SystemExit(f"[record] {run_dir} 已存在; 换版本号 (--version v2) "
                             f"或加 --overwrite 覆盖")
        import shutil

        shutil.rmtree(run_dir)          # 覆盖时清干净, 避免旧图片残留
    (run_dir / "images").mkdir(parents=True, exist_ok=True)

    ref_x, ref_y, closed = tu.extract_lap_reference(config.OUT_DIR / "trajectory_expert.json")
    ref = ReferencePath(ref_x, ref_y, spacing=1.0)
    params, params_source = load_params(None)
    ctrl = GeometricController(params)
    limiter = CommandLimiter(steer_rate_max, throttle_rate_max, DT, brake_max)
    rng = np.random.default_rng(seed)
    lap_target_m = float(laps) * ref.L if laps and laps > 0 else None

    speeds = [float(s) for s in speeds]
    frames, samples = [], []
    hist = deque(maxlen=int(5.0 / DT))
    pending = deque()
    side_hist = []
    frame_id = 0
    inj_total = 0
    dropped_no_future = 0
    gated_low_speed = 0
    gated_offroad = 0
    aborted = {}
    wall_start = time.time()

    if verbose:
        print(f"[record] 版本 {version} → {run_dir}", flush=True)
        lap_note = f" × {laps} 圈" if lap_target_m is not None else ""
        print(f"[record] 速度档 {speeds} km/h{lap_note}, 每 {inject_every_m:g} m 注入一次, "
              f"|lat| {lateral_min}-{lateral_max} m, |heading| "
              f"{heading_min_deg}-{heading_max_deg}°, side={side_mode}, seed={seed}",
              flush=True)
        print(f"[record] 采图: 注入窗口 {img_dt_recover:g}s/张 (回线后再 +{recover_tail_s:g}s), "
              f"正常段 {img_dt_cruise:g}s/张; 目标配比 {1 - recover_ratio:.0%} 正常帧",
              flush=True)

    for speed in speeds:
        speed_tag = f"s{int(round(speed)):02d}"
        config.TARGET_SPEED_KMH = float(speed)          # 进程内覆盖速度目标
        env = tu.build_headless_env(with_camera=True, spawn_speed_kmh=0.0)
        seg_inj = 0
        seg_abort = None
        try:
            env.reset(seed=seed)
            ctrl.reset()
            limiter.reset()
            ref.reset()
            hist.clear()
            pending.clear()
            sim_t, odo, last_s = 0.0, 0.0, None
            next_inject_odo = float(warmup_m)
            next_img_t = 0.0
            recover_win = None
            tail_until, tail_reason = None, None
            stop = False

            while not stop:
                v = env.agent
                ego_xy = np.array(v.position[:2], dtype=float)
                heading = float(v.heading_theta)
                speed_kmh = float(v.speed_km_h)
                v_ms = speed_kmh / 3.6

                s_now, _ = ref.project(ego_xy)
                if last_s is not None:
                    ds = s_now - last_s
                    if ds < -ref.L / 2:
                        ds += ref.L
                    elif ds > ref.L / 2:
                        ds -= ref.L
                    if ds > 0:
                        odo += ds
                last_s = s_now
                lat, theta_now = lateral_error(ref, ego_xy, s_now)

                # ---- 注入 (幅值/方向与验证脚本同一套抽样规则) ----
                injected = False
                if (odo >= next_inject_odo and tail_until is None
                        and (lap_target_m is None or odo < lap_target_m)
                        and speed_kmh >= SPEED_READY_FRAC * speed):
                    if side_mode == "random":
                        s = int(rng.choice((-1, 1)))
                        if (len(side_hist) >= MAX_SAME_SIDE_RUN
                                and all(x == s for x in side_hist[-MAX_SAME_SIDE_RUN:])):
                            s = -s
                    elif side_mode == "alternate":
                        s = 1 if (inj_total % 2 == 0) else -1
                    else:
                        s = 1 if side_mode == "left" else -1
                    side_hist.append(s)
                    lat_mag, head_mag = sample_offsets(
                        rng, None, None, lateral_min, lateral_max,
                        heading_min_deg, heading_max_deg)
                    inj_total += 1
                    seg_inj += 1
                    teleport_injection(env, ref, s_now, s, lat_mag, head_mag, True)
                    v = env.agent
                    ego_xy = np.array(v.position[:2], dtype=float)
                    heading = float(v.heading_theta)
                    speed_kmh = float(v.speed_km_h)
                    v_ms = speed_kmh / 3.6
                    lat, theta_now = lateral_error(ref, ego_xy, s_now)
                    recover_win = dict(inj_id=inj_total, t0=sim_t, odo0=odo,
                                       settled_t=None,
                                       lateral_cmd=round(s * lat_mag, 3),
                                       heading_cmd=round(s * head_mag, 2),
                                       lat_after=round(lat, 3),
                                       heading_err=round(math.degrees(
                                           wrap_to_pi(heading - theta_now)), 2))
                    next_inject_odo = odo + float(inject_every_m)
                    next_img_t = sim_t          # 注入瞬间立刻抓一张, 不等巡航门控
                    injected = True
                    if verbose:
                        print(f"[record]   INJECT #{inj_total} @ {speed_tag} "
                              f"odo={odo:.0f}m lat={s * lat_mag:+.2f}m "
                              f"heading={s * head_mag:+.1f}° v={speed_kmh:.1f}km/h",
                              flush=True)

                # ---- 注入窗口: 回线后再 tail 秒, 或 50 m 结束 ----
                if recover_win is not None and not injected:
                    if recover_win["settled_t"] is None and abs(lat) <= RECOVER_TOL_M:
                        recover_win["settled_t"] = sim_t
                    done = ((recover_win["settled_t"] is not None
                             and sim_t >= recover_win["settled_t"] + recover_tail_s)
                            or (odo - recover_win["odo0"]) >= RECOVER_WINDOW_M)
                    if done:
                        recover_win = None
                kind = "recover" if recover_win is not None else "cruise"

                # ---- 控制 (与验证脚本一致: merge waypoints → 限幅整形) ----
                lat_now, _ = lateral_error(ref, ego_xy, s_now)
                wp_ego, _, _, _ = make_wp_merge(
                    ref, ego_xy, heading, v_ms, s_now, lat_now,
                    merge_m if merge_m > 0 else _auto_merge(ctrl, v_ms),
                    MERGE_HEADING_BLEND)
                action = ctrl.compute(wp_ego, speed_kmh, DT)
                raw_steer = float(action[0])
                raw_thr = round(float(action[1]) * 10) / 10
                action = limiter.apply(raw_steer, raw_thr)

                # ---- 采图门控 ----
                frame_id += 1
                dt_img = img_dt_recover if kind == "recover" else img_dt_cruise
                rel_img = ""
                want_img = sim_t + 1e-9 >= next_img_t
                if want_img and kind == "cruise":
                    # 未来 3 s 内会撞上注入点 → 这帧的 wp_actual 会含瞬移跳变,  不采
                    remain_m = next_inject_odo - odo
                    if remain_m <= max(v_ms, 1.0) * (config.WP_HORIZON_S + 0.3):
                        want_img = False
                if want_img and speed_kmh < MIN_SPEED_KMH:
                    want_img = False           # 静止/卡住的废帧
                    gated_low_speed += 1
                if want_img and kind == "cruise" and abs(lat) > DEPARTURE_LAT_M:
                    want_img = False           # 正常段冲出路面的脏帧 (recover 帧出界属正常回线过程, 保留)
                    gated_offroad += 1
                if want_img:
                    rel_img = f"images/{speed_tag}/f{frame_id:06d}_t{sim_t:08.2f}.jpg"
                    try:
                        tu.capture_rgb(env, v, run_dir / rel_img)
                        next_img_t = sim_t + dt_img
                    except Exception as exc:
                        print(f"[record] 图片失败 ({type(exc).__name__}: {exc})",
                              flush=True)
                        rel_img = ""

                # ---- 10 Hz 遥测 (全量) ----
                rec = dict(
                    frame_id=frame_id, t=round(sim_t, 3),
                    x=round(float(ego_xy[0]), 4), y=round(float(ego_xy[1]), 4),
                    heading=round(heading, 6), speed_kmh=round(speed_kmh, 3),
                    target_speed_kmh=speed,
                    steer=round(float(action[0]), 5),
                    throttle=round(float(action[1]), 4),
                    steer_raw=round(raw_steer, 5), throttle_raw=raw_thr,
                    lat_err=round(lat, 4),
                    heading_err_deg=round(math.degrees(wrap_to_pi(heading - theta_now)), 3),
                    s_car=round(s_now, 4), odo_m=round(odo, 3),
                    inj_id=(recover_win["inj_id"] if recover_win is not None else -1),
                    kind=kind, img=rel_img,
                )
                frames.append(rec)
                hist.append((sim_t, float(ego_xy[0]), float(ego_xy[1])))
                if rel_img:
                    pending.append(rec)

                # ---- 回填 3 s 前的帧: wp_actual / wp_ref ----
                while pending and sim_t >= pending[0]["t"] + config.WP_HORIZON_S:
                    r = pending.popleft()
                    wp_world = _future_wp(hist, r["t"])
                    if wp_world is None:
                        dropped_no_future += 1
                        continue
                    wp_actual = world_to_ego(wp_world, (r["x"], r["y"]), r["heading"])
                    wp_ref, merge_len = _ref_wp(ref, r["x"], r["y"], r["heading"],
                                                max(r["speed_kmh"], 0.0) / 3.6,
                                                r["s_car"], r["lat_err"], ctrl, merge_m)
                    samples.append(dict(r, wp_actual=wp_actual, wp_ref=wp_ref,
                                        merge_len=merge_len))

                env.step(action)
                sim_t += DT

                if bool(getattr(v, "crash_vehicle", False)):
                    seg_abort = "collision"
                    stop = True
                elif tail_until is None:
                    # 到点后再跑 3.5 s, 给最后几帧留出未来 3 s 的 GT
                    if lap_target_m is not None:
                        if odo >= lap_target_m:
                            tail_until, tail_reason = sim_t + config.WP_HORIZON_S + 0.5, "max_laps"
                    elif seg_inj >= max_injections:
                        tail_until, tail_reason = sim_t + config.WP_HORIZON_S + 0.5, "max_injections"
                    elif sim_t >= max_seconds_per_speed:
                        tail_until, tail_reason = sim_t + config.WP_HORIZON_S + 0.5, "timeout"
                elif sim_t >= tail_until:
                    seg_abort = tail_reason
                    stop = True
        finally:
            dropped_no_future += len(pending)
            pending.clear()
            env.close()
            if seg_abort:
                aborted[speed_tag] = seg_abort
            if verbose:
                print(f"[record] {speed_tag} 结束: 注入 {seg_inj} 次, "
                      f"帧 {len(frames)}, 已打包 {len(samples)}, "
                      f"原因 {seg_abort or 'done'}", flush=True)

    meta = _write_outputs(run_dir, version, frames, samples, dict(
        seed=seed, speeds=speeds, inject_every_m=inject_every_m,
        lateral_min=lateral_min, lateral_max=lateral_max,
        heading_min_deg=heading_min_deg, heading_max_deg=heading_max_deg,
        side_mode=side_mode, warmup_m=warmup_m,
        img_dt_recover=img_dt_recover, img_dt_cruise=img_dt_cruise,
        recover_tail_s=recover_tail_s, max_injections=max_injections,
        max_seconds_per_speed=max_seconds_per_speed, laps=laps, merge_m=merge_m,
        steer_rate_max=steer_rate_max, throttle_rate_max=throttle_rate_max,
        brake_max=brake_max, recover_ratio=recover_ratio, val_frac=val_frac,
        params_source=params_source, ref_len_m=round(ref.L, 1),
        ref_closed=bool(closed), inj_total=inj_total,
        dropped_no_future=dropped_no_future, aborted=aborted,
        gated_low_speed=gated_low_speed, gated_offroad=gated_offroad,
        min_speed_kmh=MIN_SPEED_KMH, departure_lat_m=DEPARTURE_LAT_M,
        wall_time_s=round(time.time() - wall_start, 1)))

    if verbose:
        print(f"[record] 完成 {version}: 注入 {meta['injections']} 次, "
              f"帧 {meta['frames_total']} (拍图 {meta['images_written']}), "
              f"打包 {meta['dataset']['total']} 帧 "
              f"(recover {meta['dataset']['recover']} / cruise {meta['dataset']['cruise']}), "
              f"比例 {meta['dataset']['recover_share']:.0%} → {run_dir}", flush=True)
    return run_dir, meta


def _auto_merge(ctrl, v_ms):
    look = float(np.clip(ctrl.p["look_base"] + ctrl.p["look_scale"] * v_ms,
                         ctrl.p["look_min"], ctrl.p["look_max"]))
    return float(np.clip(MERGE_LOOK_GAIN * look, MERGE_MIN_M, MERGE_MAX_M))


def _write_outputs(run_dir, version, frames, samples, cfg):
    """抽 3:7、按窗口分组切 split、落 jsonl/npz/meta/summary。"""
    rec_idx = [i for i, s in enumerate(samples) if s["kind"] == "recover"]
    cru_idx = [i for i, s in enumerate(samples) if s["kind"] == "cruise"]
    target_cru = int(round(len(rec_idx) * (1.0 - cfg["recover_ratio"]) / cfg["recover_ratio"]))
    if target_cru > 0 and len(cru_idx) > target_cru:
        pick = np.unique(np.linspace(0, len(cru_idx) - 1, target_cru).round().astype(int))
        cru_keep = [cru_idx[i] for i in pick]
    else:
        cru_keep = cru_idx
    keep = sorted(set(rec_idx) | set(cru_keep))

    rng = np.random.default_rng(cfg["seed"])
    groups = {}
    for i in keep:
        s = samples[i]
        g = (f"inj{s['inj_id']}" if s["kind"] == "recover"
             else f"cruise{int(s['t'] // GROUP_BLOCK_S)}")
        groups.setdefault(g, []).append(i)
    names = list(groups)
    rng.shuffle(names)
    target_val = int(round(cfg["val_frac"] * len(keep)))
    val_ids, n_val = set(), 0
    for g in names:
        if n_val >= target_val:
            break
        val_ids.update(groups[g])
        n_val += len(groups[g])

    sel = [samples[i] for i in keep]
    n = len(sel)
    array = dict(
        img=np.array([s["img"] for s in sel]),
        frame_id=np.array([s["frame_id"] for s in sel], dtype=np.int32),
        t=np.array([s["t"] for s in sel], dtype=np.float32),
        kind=np.array([0 if s["kind"] == "cruise" else 1 for s in sel], dtype=np.int8),
        inj_id=np.array([s["inj_id"] for s in sel], dtype=np.int32),
        speed_kmh=np.array([s["speed_kmh"] for s in sel], dtype=np.float32),
        target_speed_kmh=np.array([s["target_speed_kmh"] for s in sel], dtype=np.float32),
        lat_err=np.array([s["lat_err"] for s in sel], dtype=np.float32),
        heading_err_deg=np.array([s["heading_err_deg"] for s in sel], dtype=np.float32),
        steer=np.array([s["steer"] for s in sel], dtype=np.float32),
        throttle=np.array([s["throttle"] for s in sel], dtype=np.float32),
        xy=np.array([[s["x"], s["y"]] for s in sel], dtype=np.float64),
        heading=np.array([s["heading"] for s in sel], dtype=np.float64),
        odo_m=np.array([s["odo_m"] for s in sel], dtype=np.float32),
        wp_actual=np.array([s["wp_actual"] for s in sel], dtype=np.float32),
        wp_ref=np.array([s["wp_ref"] for s in sel], dtype=np.float32),
        split=np.array([1 if i in val_ids else 0 for i in keep], dtype=np.int8),
    )
    npz_path = run_dir / f"dataset_offset_{version}.npz"
    np.savez_compressed(npz_path, **array)

    # 没进 NPZ 的图删掉 (配额抽样/未来不足), 避免留下孤儿文件
    written = sum(1 for r in frames if r["img"])
    used = {s["img"] for s in sel}
    removed = 0
    for r in frames:
        if r["img"] and r["img"] not in used:
            try:
                (run_dir / r["img"]).unlink()
                removed += 1
            except OSError:
                pass
            r["img"] = ""

    with open(run_dir / "frames.jsonl", "w", encoding="utf-8") as f:
        for r in frames:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_rec = int((array["kind"] == 1).sum())
    dataset = dict(
        npz=npz_path.name, total=n, recover=n_rec, cruise=n - n_rec,
        recover_share=round(n_rec / n, 4) if n else 0.0,
        train=int((array["split"] == 0).sum()), val=int((array["split"] == 1).sum()),
        cruise_available=len(cru_idx), cruise_target=target_cru,
        images_written=written, images_removed=removed,
        images_kept=sum(1 for r in frames if r["img"]),
        wp_points=WP_COUNT, wp_dt_s=WP_DT, wp_horizon_s=config.WP_HORIZON_S,
        wp_frame="ego (x forward, y left), meters",
        wp_label="wp_actual = 真实未来轨迹 (主标签); wp_ref = 参考线理想回线 (备查)",
    )
    meta = dict(
        version=version, created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        script="record_offset.py", script_sha1=_script_sha1(),
        git_commit=_git_commit(),
        frames_total=len(frames), images_written=written,
        injections=cfg["inj_total"], aborted=cfg["aborted"],
        dropped_no_future=cfg["dropped_no_future"],
        config={k: v for k, v in cfg.items() if k != "aborted"},
        dataset=dataset,
    )
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    lines = [
        f"# 偏移回线数据 {version}", "",
        f"- 时间: {meta['created_at']}  git: {meta['git_commit'] or 'n/a'}",
        f"- 速度档: {cfg['speeds']} km/h" + (f" × {cfg['laps']} 圈" if cfg.get("laps") else "") +
        f", 每 {cfg['inject_every_m']:g} m 注入一次, 共 {cfg['inj_total']} 次注入",
        f"- 注入幅度: 横向 {cfg['lateral_min']}-{cfg['lateral_max']} m, "
        f"航向 {cfg['heading_min_deg']}-{cfg['heading_max_deg']}°, "
        f"方向 {cfg['side_mode']}, seed={cfg['seed']}",
        f"- 帧: 遥测 {len(frames)}, 打包 {n} "
        f"(recover {n_rec} / cruise {n - n_rec}, 实际比例 {dataset['recover_share']:.0%})",
        f"- 图片: 拍 {dataset['images_written']} 张 → 入库 {dataset['images_kept']} 张 "
        f"(配额抽样/未来不足 删掉 {dataset['images_removed']} 张)",
        f"- split: train {dataset['train']} / val {dataset['val']} (按注入窗口/时间块分组)",
        f"- 丢弃(未来不足 3 s): {cfg['dropped_no_future']}",
        "", "GT: 6 点, 未来 0.5-3.0 s, ego 系 (x 前 y 左, m); "
        "训练用 wp_actual (真实开出来的轨迹), wp_ref 只作对照。",
    ]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return meta


def main():
    parser = argparse.ArgumentParser(description="偏移回线数据采集 (图片 + waypoint GT)")
    parser.add_argument("--speeds", type=str, default="56",
                        help="速度档 km/h, 逗号分隔, 如 40,48,56,64,72 (默认 56)")
    parser.add_argument("--version", type=str, default="v1", help="版本目录名 (默认 v1)")
    parser.add_argument("--out-root", type=str, default=None,
                        help="根目录 (默认 output/record_offset)")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已有版本目录")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--inject-every-m", type=float, default=DEFAULT_EVERY_M)
    parser.add_argument("--lateral-min", type=float, default=1.5)
    parser.add_argument("--lateral-max", type=float, default=4.0)
    parser.add_argument("--heading-min-deg", type=float, default=8.0)
    parser.add_argument("--heading-max-deg", type=float, default=24.0)
    parser.add_argument("--side-mode", type=str, default="random",
                        choices=["random", "alternate", "left", "right"])
    parser.add_argument("--warmup-m", type=float, default=100.0)
    parser.add_argument("--img-dt-recover", type=float, default=DEFAULT_IMG_DT_RECOVER)
    parser.add_argument("--img-dt-cruise", type=float, default=DEFAULT_IMG_DT_CRUISE)
    parser.add_argument("--recover-tail-s", type=float, default=DEFAULT_RECOVER_TAIL_S)
    parser.add_argument("--max-injections", type=int, default=DEFAULT_MAX_INJ,
                        help="每档速度的注入次数 (默认 20)")
    parser.add_argument("--max-seconds-per-speed", type=float, default=DEFAULT_MAX_S_PER_SPEED)
    parser.add_argument("--laps", type=int, default=0,
                        help="按圈数停止 (如 8); 设置后忽略 --max-injections / --max-seconds-per-speed")
    parser.add_argument("--merge-m", type=float, default=0.0, help="wp_ref 合并长度, 0=自动")
    parser.add_argument("--steer-rate-max", type=float, default=2.0)
    parser.add_argument("--throttle-rate-max", type=float, default=2.5)
    parser.add_argument("--brake-max", type=float, default=0.6)
    parser.add_argument("--recover-ratio", type=float, default=DEFAULT_RECOVER_RATIO,
                        help="注入帧占比 (默认 0.3 → 3:7)")
    parser.add_argument("--val-frac", type=float, default=DEFAULT_VAL_FRAC)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    speeds = [float(s) for s in str(args.speeds).replace(" ", "").split(",") if s]
    if not speeds:
        raise SystemExit("[record] --speeds 为空")
    if not 0.0 < args.recover_ratio < 1.0:
        raise SystemExit("[record] --recover-ratio 必须在 (0, 1) 内")
    record(speeds, version=args.version, out_root=args.out_root,
           overwrite=args.overwrite, seed=args.seed,
           inject_every_m=args.inject_every_m,
           lateral_min=args.lateral_min, lateral_max=args.lateral_max,
           heading_min_deg=args.heading_min_deg, heading_max_deg=args.heading_max_deg,
           side_mode=args.side_mode, warmup_m=args.warmup_m,
           img_dt_recover=args.img_dt_recover, img_dt_cruise=args.img_dt_cruise,
           recover_tail_s=args.recover_tail_s, max_injections=args.max_injections,
           max_seconds_per_speed=args.max_seconds_per_speed, laps=args.laps,
           merge_m=args.merge_m,
           steer_rate_max=args.steer_rate_max,
           throttle_rate_max=args.throttle_rate_max, brake_max=args.brake_max,
           recover_ratio=args.recover_ratio, val_frac=args.val_frac,
           verbose=not args.quiet)


if __name__ == "__main__":
    main()