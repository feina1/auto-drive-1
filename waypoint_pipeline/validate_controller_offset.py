"""偏移注入 + 控制器恢复验证 (2026-11-19 任务一, 见 MILESTONE_20261119.md §2).

与 validate_controller.py 平行: 原脚本一行不改, 只 import 复用
ReferencePath / build_render_env / SceneOverlay / traj_utils。

流程:
  0 速起步 → 加速到 --speed → 沿参考线每 --inject-every-m:
    把 ego 沿参考线左/右法向平移 |lat|, 车头相对切向偏转 |heading|
    (绝对值 <= 45, 始终朝前); 方向默认每个注入点独立随机 (--side-mode
    random), 也可改为严格交替 alternate 或固定一侧 left/right;
    幅度默认在 --lateral-min/max (1.5–4.0 m)、--heading-min/max-deg
    (8–24°) 区间内均匀随机 (seed 可复现), 显式给 --offset-lateral /
    --offset-heading-deg 时改为固定值;
    注入后不做任何纠正, 立刻重新生成 6 点 waypoints → GeometricController →
    指令整形 → 车辆自行回线。

waypoints 生成 (make_wp_merge, 不是 make_wp):
  直接拿参考线上的点会把首点一下子横移 --offset-lateral, 在 ego 系里形成
  一个大折角, polyline_curvature 当成急弯 → 曲率限速把 56 km/h 砸到 20 km/h。
  所以改为在 (弧长, 横向) 平面里做三次 Hermite: d=0 处的位置和斜率就是
  自车当前位姿, d>=合并长度处回到参考线并与它平行。即 waypoints 从自车位姿
  出发、平滑收敛到参考线; 合并长度默认 2×纯跟踪前视 (~23 m @ 56 km/h)。
  回线过程 (恢复距离/时间/最大横向误差/转向饱和) 就是控制器能力的证据。

指令整形 (CommandLimiter):
  控制器原始输出在 10 Hz 下会出现单 tick 油门 0.30 → -1.00 (13 /s)、纵向减速
  冲上 11.6 m/s²、转向 2.6 /s 的阶跃, 正常行驶不该有。脚本对 steer / throttle
  各加一阶变化率限制 (默认 2.0 / 2.5 每秒), 并把制动踏板幅度封顶在 0.6
  (--brake-max, 避免恢复段一脚踩死), 限幅后的指令才是真正下发的动作;
  metrics 里同时报告实测最大变化率、最大加速度与被限幅的 tick 占比。
  --steer-rate-max / --throttle-rate-max / --brake-max 置 0 可关闭对应限制。
  加速度判据只统计车身仍在路面内的 tick (前后 0.3 s 内 |lat| 都 <= 4.25 m):
  |lat| 大到车身压过路缘时, Bullet 磨擦会在单 tick 吃掉 0.66 m/s 车速
  (油门根本没动), 且突变常常滞后一两拍, 那是蹭路缘而不是控制急变;
  含蹭路缘的原始峰仍作为参考量报告。

产物 (默认 output/validate_controller_offset/):
  metrics.json       注入次数 / 每次恢复距离与时间 / 横向与航向误差 / 碰撞 / 出界 / 圈数
  drive_log.csv      10 Hz 行驶日志 (带注入编号)
  injection_log.csv  每次注入的数值与恢复结果
  plots.png          轨迹 / 横向误差 / 航向误差 / 速度 / steer / throttle
  inject_random.png  随机性专图: 每次注入的方向与幅值 / 幅值散布
  topdown_10x10.png  10x10 俯视图拼图: 一次注入占一格, 参考线居中, 每次覆盖保存

窗口提示 (--render; 屏显英文, 控制台中文):
  距下次注入 <= --pre-warn-m 先出 "INCOMING INJECTION #n" (带本次随机幅度);
  距注入点 <= --countdown-m (默认 5 m) 开始倒数: 每 tick 显示还剩多少米, 以及
  按当前车速换算的剩余时间 t ≈ 剩余距离 / v, 屏显与控制台各一份;
  注入瞬间出 "OFFSET INJECTION #n" + 横向/航向/里程, 保持 --banner-seconds 秒;
  --notify 额外发 macOS 系统通知 (失败不影响主流程)。

判据 (方案 §2.6):
  * 每次注入后 50 m 内 |lat| 回到 0.5 m;
  * 全程 0 碰撞; 几何出界帧占比 <= 2%
    (几何出界 = |lat| > 5.25 m, 实测参考线到最窄侧路缘的距离;
     MetaDrive 的 on_lane 在地图接缝处会误报——专家同窗口也有 2.44% 误报且 |lat|=0,
     所以只作为参考量报告, 不做判据);
  * |steer| >= 0.55 的连续时长不超过 1 s;
  * 至少完整跑 1 圈 (quick 只要未中止)。

用法:
  python3 validate_controller_offset.py --quick --render   # 90s 冒烟, 看弹窗与注入
  python3 validate_controller_offset.py --quick --render --countdown-m 5  # 看 5 m 倒数
  python3 validate_controller_offset.py --quick            # 90s 无头
  python3 validate_controller_offset.py --speed 56         # 整圈 56 km/h
  python3 validate_controller_offset.py --merge-m 30       # 固定合并长度 (自动=2×前视)
  python3 validate_controller_offset.py --params output/best_geo_params.json  # 用旧调参做对照
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

import config
import traj_utils as tu
from controllers import GeometricController, path_from_waypoints, point_at_arc
from make_waypoints import world_to_ego
from simple_track import LANE_NUM, LANE_WIDTH
from traj_utils import wrap_to_pi
from validate_controller import (
    SCOPE_WINDOW_S,
    ReferencePath,
    SceneOverlay,
    build_render_env,
    ego_to_world,
    expert_offroad_baseline,
    snap_window,
)

DT = config.SIM_DT               # 0.1 s
WP_DT = config.WP_DT             # 0.5 s

# ---- 判据阈值 (MILESTONE_20261119.md §2.6) ----
RECOVER_TOL_M = 0.5              # 回线判据 |lat| <= 0.5 m
RECOVER_WINDOW_M = 50.0          # 注入后观察窗口 50 m
STEER_SAT_LEVEL = 0.55           # 转向饱和判据 |steer| >= 0.55
STEER_SAT_RUN_MAX_S = 1.0        # 连续饱和上限 1 s
MAX_HEADING_DEG = 45.0           # 航向偏转绝对值上限 (必须朝前)
# 几何出界: 参考线车道中心 → 相邻车道外边缘。实测最窄侧约 5.25 m (2 车道, 3.5 m/道)。
CARRIAGEWAY_EDGE_M = (LANE_NUM - 0.5) * LANE_WIDTH
DEPARTURE_RATIO_MAX = 0.02       # 几何出界帧占比上限 (与专家基线同量级)

# ---- 注入默认值 (§2.3) ----
DEFAULT_SPEED_KMH = 56.0
DEFAULT_EVERY_M = 50.0
DEFAULT_LATERAL_MIN = 1.5        # 随机横向幅度下限 m
DEFAULT_LATERAL_MAX = 4.0        # 随机横向幅度上限 m
DEFAULT_HEADING_MIN_DEG = 8.0    # 随机航向幅度下限 deg
DEFAULT_HEADING_MAX_DEG = 24.0   # 随机航向幅度上限 deg
DEFAULT_SIDE_MODE = "random"     # 方向: random=每点独立随机, alternate=严格交替, left/right=固定
MAX_SAME_SIDE_RUN = 3            # random 模式下最多连续同侧次数 (避免连着 4 次都是左)
DEFAULT_WARMUP_M = 100.0         # 0 速起步后的加速段, 不注入
SPEED_READY_FRAC = 0.85          # 达到 85% 目标速度后才允许第一次注入
DEFAULT_PRE_WARN_M = 15.0        # 距注入点这么远时先出 "即将注入" 提醒
DEFAULT_COUNTDOWN_M = 5.0        # 距注入点 <= 该距离时按距离/时间倒数
DEFAULT_BANNER_S = 3.0

# ---- 指令整形 (执行器平滑) ----
DEFAULT_STEER_RATE_MAX = 2.0     # steer 变化率上限 (归一化单位 /s)
DEFAULT_THROTTLE_RATE_MAX = 2.5  # throttle/brake 变化率上限 (归一化单位 /s)
DEFAULT_BRAKE_MAX = 0.6          # 制动踏板幅度上限 (|throttle|); 0=不限制
# 纵向加速度判据。峰值有两个来源: 真实制动 与 蹭路缘 (|lat| 大到车身出路面后
# Bullet 磨擦突然吃掉车速, 单 tick 掉 0.66 m/s 而油门没动)。所以判据只统计
# 车身仍在路面内的 tick; 带蹭路缘的原始峰值仍然报告出来作参考。
ACCEL_ABS_MAX_MPS2 = 6.5         # 纵向加速度判据上限 m/s^2 (未限幅前实测 11.6)
BODY_HALF_WIDTH_M = 1.0          # 车身半宽留白: |lat| <= 路缘 - 该值 才算车在路面上
ACCEL_NEAR_EDGE_S = 0.3          # 贴边判定前后窗口: 蹭上去/弹开那一瞬的速度突变都排除
DEFAULT_MERGE_M = 0.0            # waypoints 从自车收敛到参考线的长度; 0=按前视距离自动
MERGE_MIN_M = 10.0               # 自动合并长度的下限
MERGE_MAX_M = 30.0               # 自动合并长度的上限
MERGE_LOOK_GAIN = 2.0            # 合并长度 = gain × 纯跟踪前视距离 (短了会触发曲率限速砸车速, 长了回线慢)
MERGE_HEADING_BLEND = 1.0        # 合并曲线贴合航向误差的程度 (1=首段与车头相切, 0=只混合横向)

INJ_FIELDS = [
    "idx", "t", "odo_m", "s_car_m", "lateral_cmd_m", "heading_cmd_deg",
    "lat_before_m", "lat_after_m", "heading_err_deg", "speed_kmh",
    "x", "y", "recovered", "recover_dist_m", "recover_time_s",
    "lat_abs_max_m", "steer_sat_max_s", "complete",
]


# ============================================================
# 参数
# ============================================================
def load_params(path):
    """控制器参数: --params 指定文件 → 不存在则退回 config.GEO_PARAMS.

    只读, 不写。best_geo_params.json 可以被显式 --params 读取, 但永不写入。
    """
    if not path:
        return None, "config.GEO_PARAMS"
    p = Path(path)
    if not p.exists():
        print(f"[offset] 参数文件不存在: {p} → 退回 config.GEO_PARAMS", flush=True)
        return None, "config.GEO_PARAMS"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[offset] 参数文件解析失败: {p} ({type(exc).__name__}: {exc}) → 退回 config.GEO_PARAMS",
              flush=True)
        return None, "config.GEO_PARAMS"
    if not isinstance(data, dict):
        print(f"[offset] 参数文件不是 dict: {p} → 退回 config.GEO_PARAMS", flush=True)
        return None, "config.GEO_PARAMS"
    return data, str(p)


def save_params(path, params):
    """把本次生效参数写到新文件; 明确拒绝覆盖 best_geo_params.json。"""
    p = Path(path)
    blocked = (config.OUT_DIR / "best_geo_params.json").resolve()
    if p.resolve() == blocked:
        raise SystemExit(f"[offset] 拒绝写入 {p}: 那是原控制器的调参结果, 请换新文件")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(params, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[offset] 生效参数已写入 {p}", flush=True)


# ============================================================
# 几何
# ============================================================
def lateral_error(ref: ReferencePath, ego_xy, s_car):
    """ego 相对参考线在 s_car 处的有符号横向误差 (左正, m) 与切向角 (rad)."""
    p = ref.point_at(s_car)
    th = float(ref.tangent_at(s_car)[0])
    ex = float(ego_xy[0]) - float(p[0])
    ey = float(ego_xy[1]) - float(p[1])
    return -ex * math.sin(th) + ey * math.cos(th), th


def make_wp_merge(ref: ReferencePath, ego_xy, heading, v_ms, s_car, lat0, merge_m,
                  heading_blend=MERGE_HEADING_BLEND):
    """6 点 waypoints: 从自车位姿出发, 三次 Hermite 收敛到参考线.

    在 (沿参考线弧长 d, 横向 lat) 平面内:
        lat(d) = h00(u)·lat0 + h10(u)·L·m0,   u = clip(d/L, 0, 1)
        m0 = heading_blend · tan(车头相对参考线切向的偏角)
    端点条件: d=0 处的位置与斜率就是自车当前位姿; d>=L 处 lat=0 且与参考线
    平行。因此 ego 系里首段方向≈车头方向, path_from_waypoints 补的
    "原点→首点" 不会再形成折角。

    与 make_wp 的区别: 不把 ego 投影到线上再取点 —— 否则注入后首点瞬间横移
    lat0, polyline_curvature 会把那段当成急弯, 曲率限速把车速砸下来。
    """
    d = v_ms * WP_DT * np.arange(1, config.WP_COUNT + 1)
    s_k = s_car + d
    p = ref.point_at(s_k)
    th = ref.tangent_at(s_k)
    nx, ny = -np.sin(th), np.cos(th)                        # 参考线左法向
    if merge_m > 1e-6:
        u = np.clip(d / float(merge_m), 0.0, 1.0)
        h00 = 2.0 * u ** 3 - 3.0 * u ** 2 + 1.0             # 起点位置权重: 1 → 0
        h10 = u ** 3 - 2.0 * u ** 2 + u                     # 起点斜率权重: 1 → 0
        psi0 = wrap_to_pi(heading - float(ref.tangent_at(s_car)[0]))
        m0 = float(heading_blend) * math.tan(float(np.clip(psi0, -1.2, 1.2)))
        lat_k = h00 * float(lat0) + h10 * (float(merge_m) * m0)
    else:
        lat_k = np.full_like(d, float(lat0))                # 不合并: 保持当前横移
    wp_world = np.stack([p[:, 0] + lat_k * nx, p[:, 1] + lat_k * ny], axis=-1)
    return world_to_ego(wp_world, ego_xy, heading), wp_world, s_k, lat_k


def teleport_injection(env, ref: ReferencePath, s_car, sign, lateral_m, heading_deg,
                       align_velocity=True):
    """沿参考线法向平移 + 车头切向偏转 (瞬时位姿注入).

    sign=+1 左, -1 右; heading 正=左偏。|heading_deg| <= 45 保证车头仍朝前。
    返回注入后的位姿信息。
    """
    v = env.agent
    theta_ref = float(ref.tangent_at(s_car)[0])
    p0 = ref.point_at(s_car)
    nx, ny = -math.sin(theta_ref), math.cos(theta_ref)      # 参考线左法向
    x = float(p0[0]) + sign * lateral_m * nx
    y = float(p0[1]) + sign * lateral_m * ny
    heading = wrap_to_pi(theta_ref + sign * math.radians(heading_deg))

    speed_ms = float(v.speed_km_h) / 3.6
    v.set_position([x, y])                                  # origin 即刚体节点, 直接改物理位姿
    v.set_heading_theta(float(heading))
    v.set_angular_velocity(0.0)                             # 清掉注入前的横摆率
    if align_velocity:
        # 让速度方向跟车头一致: 注入的是"偏离的位姿", 不是"横向滑移"
        v.set_velocity([math.cos(heading), math.sin(heading)], speed_ms)
    return dict(x=x, y=y, heading=float(heading), theta_ref=theta_ref,
                speed_ms=speed_ms)


# ============================================================
# 指令整形 (执行器平滑)
# ============================================================
class CommandLimiter:
    """对控制器输出做一阶变化率限制 (slew rate), 模拟执行器的物理惯性。

    实测原始指令在 10 Hz 下会出现: 油门单 tick 0.30 → -1.00 (13 /s), 纵向减
    速度冲到 11.6 m/s², 转向 2.6 /s —— 正常行驶不该有这种阶跃。
    这里限制每个 tick 的最大增量 (rate_max × DT), 超出的部分截断并打标,
    便于在 metrics 里统计限幅占比。rate<=0 表示该通道不限制。
    brake_max>0 时还会把制动踏板幅度封顶 (throttle >= -brake_max)。
    """

    def __init__(self, steer_rate_max=DEFAULT_STEER_RATE_MAX,
                 throttle_rate_max=DEFAULT_THROTTLE_RATE_MAX, dt=DT,
                 brake_max=DEFAULT_BRAKE_MAX):
        self.s_step = max(float(steer_rate_max), 0.0) * float(dt)
        self.t_step = max(float(throttle_rate_max), 0.0) * float(dt)
        self.brake_max = max(float(brake_max), 0.0)
        self.reset()

    def reset(self):
        self.steer = 0.0
        self.throttle = 0.0
        self.s_limited_now = False
        self.t_limited_now = False

    def apply(self, steer, throttle):
        raw_s, raw_t = float(steer), float(throttle)
        if self.brake_max > 0:
            raw_t = max(raw_t, -self.brake_max)      # 制动踏板幅度封顶: 避免恢复段一脚踩死
        if self.s_step > 0:
            self.steer += float(np.clip(raw_s - self.steer, -self.s_step, self.s_step))
            self.s_limited_now = abs(raw_s - self.steer) > 1e-9
        else:
            self.steer = raw_s
            self.s_limited_now = False
        if self.t_step > 0:
            self.throttle += float(np.clip(raw_t - self.throttle, -self.t_step, self.t_step))
            self.t_limited_now = abs(raw_t - self.throttle) > 1e-9
        else:
            self.throttle = raw_t
            self.t_limited_now = False
        return [self.steer, self.throttle]


# ============================================================
# 窗口提示 (弹窗式 Banner, 不阻断仿真)
# ============================================================
class InjectionBanner:
    """MetaDrive 窗口内的大字 Banner + 左上角常驻状态行.

    文字用英文: Panda3D 默认字体没有中文字形, 控制台仍打印中文。
    只建一次节点, 每次 setText/setFg; 3 s 后自动清空, 不阻断仿真。
    """

    FLASH_S = 0.2

    def __init__(self, env, hold_s=DEFAULT_BANNER_S):
        self.hold = float(hold_s)
        self.t_fire = -1e9
        self.mode = None
        self._last_flash = None
        self.ok = False
        try:
            from direct.gui.OnscreenText import OnscreenText
            from panda3d.core import TextNode

            eng = env.engine
            self.ws = float(getattr(eng, "w_scale", 1.0))
            self.hs = float(getattr(eng, "h_scale", 1.0))
            common = dict(parent=eng.aspect2d, align=TextNode.ACenter, mayChange=True)
            self.l1 = OnscreenText(text="", pos=(0.0, 0.80 * self.hs), scale=0.100,
                                   fg=(1.0, 0.25, 0.10, 1.0), shadow=(0, 0, 0, 0.85),
                                   **common)
            self.l2 = OnscreenText(text="", pos=(0.0, 0.685 * self.hs), scale=0.055,
                                   fg=(1.0, 0.95, 0.30, 1.0), shadow=(0, 0, 0, 0.85),
                                   **common)
            self.hud = OnscreenText(text="", pos=(-0.97 * self.ws, 0.93 * self.hs),
                                    scale=0.038, fg=(0.95, 0.95, 0.95, 0.9),
                                    shadow=(0, 0, 0, 0.8), parent=eng.aspect2d,
                                    align=TextNode.ALeft, mayChange=True)
            self.ok = True
        except Exception as exc:   # 渲染栈异常不影响主流程
            print(f"[offset] Banner 不可用, 仅控制台输出 ({type(exc).__name__}: {exc})", flush=True)

    # ---- 即将注入 ----
    def pre_warn(self, idx, dist_m, lateral_m, heading_deg, t_est=None):
        if not self.ok:
            return
        self.mode = "pre"
        self.l1.setFg((1.0, 0.60, 0.10, 1.0))
        self.l1.setText(f"INCOMING INJECTION #{idx}")
        side = "LEFT" if lateral_m >= 0 else "RIGHT"
        eta = "" if t_est is None else f"  (~{t_est:0.2f} s)"
        self.l2.setText(f"in {dist_m:5.1f} m{eta}   lateral {lateral_m:+.1f} m ({side})   "
                        f"heading {heading_deg:+.0f} deg")

    # ---- 距离倒数 (剩 <= countdown_m 时每 tick 刷新) ----
    def countdown(self, idx, dist_m, t_est, lateral_m, heading_deg):
        if not self.ok:
            return
        self.mode = "pre"
        self.l1.setFg((1.0, 0.20, 0.10, 1.0))
        self.l1.setText(f"#{idx} INJECTION IN {dist_m:0.1f} m  (~{t_est:0.2f} s)")
        side = "LEFT" if lateral_m >= 0 else "RIGHT"
        self.l2.setText(f"lateral {lateral_m:+.1f} m ({side})   heading {heading_deg:+.0f} deg")

    # ---- 注入瞬间 ----
    def fire(self, idx, lateral_m, heading_deg, odo_m, next_m):
        if not self.ok:
            return
        self.mode = "fire"
        self.t_fire = -1.0
        side = "LEFT" if lateral_m >= 0 else "RIGHT"
        self.l1.setText(f"OFFSET INJECTION #{idx}")
        self.l2.setText(f"lateral {lateral_m:+.2f} m ({side})   heading {heading_deg:+.1f} deg   "
                        f"odo {odo_m:.1f} m   next in {next_m:.0f} m")

    def clear(self):
        if not self.ok:
            return
        self.mode = None
        self.l1.setText("")
        self.l2.setText("")

    # ---- 每 tick ----
    def tick(self, now_t, hud_text=None):
        if not self.ok:
            return
        if hud_text is not None:
            self.hud.setText(hud_text)
        if self.mode != "fire":
            return
        if self.t_fire < 0:                       # fire() 之后第一个 tick 记时
            self.t_fire = float(now_t)
        dt = float(now_t) - self.t_fire
        if dt > self.hold:
            self.l1.setText("")
            self.l2.setText("")
            self.mode = None
            self._last_flash = None
            return
        k = int(dt / self.FLASH_S) % 2            # 0.2 s 闪烁
        if k != self._last_flash:
            self._last_flash = k
            self.l1.setFg((1.0, 0.20, 0.10, 1.0) if k == 0 else (1.0, 0.95, 0.20, 1.0))

    def close(self):
        if not self.ok:
            return
        for node in (self.l1, self.l2, self.hud):
            try:
                node.destroy()
            except Exception:
                pass
        self.ok = False


def mac_notify(title, message):
    """macOS 系统通知 (可选); 失败静默, 不影响主流程。"""
    import subprocess
    import sys as _sys

    if _sys.platform != "darwin":
        return
    try:
        script = (f"display notification {json.dumps(message)} "
                  f"with title {json.dumps(title)}")
        subprocess.Popen(["osascript", "-e", script],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


# ============================================================
# 主流程
# ============================================================
def _sample_offsets(rng, fixed_lateral, fixed_heading,
                    lateral_min, lateral_max, heading_min, heading_max):
    """本次注入的 |横向| 与 |航向|: 固定值优先, 否则区间内均匀随机。"""
    if fixed_lateral is not None:
        lat_m = abs(float(fixed_lateral))
    else:
        lat_m = float(rng.uniform(lateral_min, lateral_max))
    if fixed_heading is not None:
        head_deg = min(abs(float(fixed_heading)), MAX_HEADING_DEG)
    else:
        head_deg = min(float(rng.uniform(heading_min, heading_max)), MAX_HEADING_DEG)
    return lat_m, head_deg


def run(quick=False, render=False, speed_kmh=DEFAULT_SPEED_KMH,
        inject_every_m=DEFAULT_EVERY_M, offset_lateral=None,
        offset_heading_deg=None, side_mode=DEFAULT_SIDE_MODE,
        lateral_min=DEFAULT_LATERAL_MIN, lateral_max=DEFAULT_LATERAL_MAX,
        heading_min_deg=DEFAULT_HEADING_MIN_DEG, heading_max_deg=DEFAULT_HEADING_MAX_DEG,
        warmup_m=DEFAULT_WARMUP_M, params_path=None, save_params_path=None,
        out_dir=None, spacing=1.0, seed=0, max_seconds=None, overlay=True,
        scope_window=SCOPE_WINDOW_S, render_fps=None,
        banner_seconds=DEFAULT_BANNER_S, pre_warn_m=DEFAULT_PRE_WARN_M,
        countdown_m=DEFAULT_COUNTDOWN_M,
        steer_rate_max=DEFAULT_STEER_RATE_MAX,
        throttle_rate_max=DEFAULT_THROTTLE_RATE_MAX,
        brake_max=DEFAULT_BRAKE_MAX,
        align_velocity=True, notify=False, inject_mode="teleport", snap_on_inject=False,
        snap_on_countdown=False, topdown=True,
        merge_m=DEFAULT_MERGE_M, heading_blend=MERGE_HEADING_BLEND, verbose=True):
    if inject_mode != "teleport":
        raise SystemExit(f"[offset] --inject-mode {inject_mode} 尚未实现; 当前只支持 teleport")
    if offset_lateral is not None and offset_lateral < 0:
        raise SystemExit("[offset] --offset-lateral 必须 >= 0")
    if merge_m < 0:
        raise SystemExit("[offset] --merge-m 必须 >= 0 (0=按前视距离自动)")
    if countdown_m < 0:
        raise SystemExit("[offset] --countdown-m 必须 >= 0 (0=关闭倒数)")
    if side_mode not in ("random", "alternate", "left", "right"):
        raise SystemExit(f"[offset] --side-mode {side_mode} 无效; "
                         "可选 random / alternate / left / right")
    heading_blend = float(np.clip(heading_blend, 0.0, 1.0))
    lateral_min, lateral_max = sorted((abs(float(lateral_min)), abs(float(lateral_max))))
    heading_min_deg, heading_max_deg = sorted((min(abs(float(heading_min_deg)), MAX_HEADING_DEG),
                                               min(abs(float(heading_max_deg)), MAX_HEADING_DEG)))
    if offset_heading_deg is not None and abs(float(offset_heading_deg)) > MAX_HEADING_DEG:
        print(f"[offset] --offset-heading-deg {offset_heading_deg:g} 超过 ±{MAX_HEADING_DEG:g}, "
              f"已截断为 {MAX_HEADING_DEG:g}", flush=True)
    lat_cap = abs(float(offset_lateral)) if offset_lateral is not None else lateral_max
    if lat_cap > CARRIAGEWAY_EDGE_M:
        print(f"[offset] 注意: 横向幅度 {lat_cap:g} m 已超过路缘 "
              f"{CARRIAGEWAY_EDGE_M:g} m, 可能触发几何出界判据", flush=True)

    # 注入幅值抽样: seed 固定 → 序列可复现; 预告/倒数/注入都用同一个 plan
    rng = np.random.default_rng(int(seed))
    side_hist = []                       # random 模式下的方向历史

    def _plan(idx):
        """下一次注入的计划: 左右方向 + 随机抽到的幅值。

        side_mode=random: 每个注入点独立取左/右, 但最多连续 MAX_SAME_SIDE_RUN
        次同侧 (纯随机会出现四个左连在一起, 看起来仍像有规律);
        alternate: 奇左偶右;  left/right: 固定一侧。
        """
        if side_mode == "random":
            s = int(rng.choice((-1, 1)))
            if len(side_hist) >= MAX_SAME_SIDE_RUN and \
                    all(x == s for x in side_hist[-MAX_SAME_SIDE_RUN:]):
                s = -s
            side_hist.append(s)
        elif side_mode == "alternate":
            s = 1 if idx % 2 == 1 else -1
        else:
            s = 1 if side_mode == "left" else -1
        lat_mag, head_mag = _sample_offsets(
            rng, offset_lateral, offset_heading_deg,
            lateral_min, lateral_max, heading_min_deg, heading_max_deg)
        return dict(idx=idx, sign=s, lateral=lat_mag, heading=head_mag)

    next_plan = _plan(1)

    from simple_track import LapCounter

    out_dir = Path(out_dir or (config.OUT_DIR / "validate_controller_offset"))
    out_dir.mkdir(parents=True, exist_ok=True)

    config.TARGET_SPEED_KMH = float(speed_kmh)          # 控制器速度目标 (进程内覆盖)
    params, params_source = load_params(params_path)
    ctrl = GeometricController(params)
    limiter = CommandLimiter(steer_rate_max, throttle_rate_max, DT, brake_max)
    if save_params_path:
        save_params(save_params_path, ctrl.p)

    ref_x, ref_y, closed = tu.extract_lap_reference(config.OUT_DIR / "trajectory_expert.json")
    ref = ReferencePath(ref_x, ref_y, spacing=spacing)

    env = build_render_env(fps=render_fps) if render else tu.build_headless_env(spawn_speed_kmh=0.0)
    rows, inj_records = [], []
    scope_hist = deque(maxlen=max(2, int(round(scope_window / DT))))
    overlay_np, banner = None, None
    montage = TopdownMontage(out_dir, seed=seed) if topdown else None
    wall_start = time.time()

    odo = 0.0
    last_s = None
    next_inject_odo = float(warmup_m)
    inj_count = 0
    inj_cur = None
    pre_warn_idx = -1                # -1: 第一次注入也要能预告 (#1)
    countdown_step = None            # 倒数已播报到的整米台阶
    cd_snapped = False               # 本次注入的倒数截图是否已存
    sat_run = sat_run_max = 0
    try:
        env.reset(seed=seed)
        ctrl.reset()
        limiter.reset()
        ref.reset()
        origin = np.array(env.agent.position[:2], dtype=float)
        lap_counter = LapCounter(origin)
        sim_t, laps, aborted = 0.0, 0, None
        if max_seconds is None:
            max_seconds = config.QUICK_SECONDS if quick else 1500.0
        low_speed_since = None
        if verbose:
            print(f"[offset] 开始 {'quick' if quick else '整圈'} 10Hz, render={render}, "
                  f"目标 {speed_kmh:g} km/h, 参考线长 {ref.L:.0f} m, 闭环={closed}", flush=True)
            print(f"[offset] 注入: 每 {inject_every_m:g} m, "
                  f"{'固定 ±%.2f m' % abs(offset_lateral) if offset_lateral is not None else '随机 |lat| ∈ [%.2f, %.2f] m' % (lateral_min, lateral_max)}, "
                  f"{'固定 ±%.1f°' % abs(offset_heading_deg) if offset_heading_deg is not None else '随机 |heading| ∈ [%.1f, %.1f]°' % (heading_min_deg, heading_max_deg)}, "
                  f"side={side_mode}, seed={seed}, "
                  f"mode={inject_mode}, align_velocity={align_velocity}", flush=True)
            print(f"[offset] 指令整形: steer ≤ {steer_rate_max:g}/s, "
                  f"throttle ≤ {throttle_rate_max:g}/s (0=关闭), "
                  f"制动 ≤ {brake_max:g} (0=不封顶), "
                  f"倒数 {countdown_m:g} m", flush=True)
            print(f"[offset] waypoints: 首点取自车位姿, 合并长度 "
                  f"{'auto (%.1f×前视)' % MERGE_LOOK_GAIN if merge_m <= 0 else f'{merge_m:g} m'}",
                  flush=True)
            print(f"[offset] 参数来源: {params_source} → {ctrl.p}", flush=True)

        while True:
            v = env.agent
            ego_xy = np.array(v.position[:2], dtype=float)
            heading = float(v.heading_theta)
            v_ms = float(v.speed_km_h) / 3.6

            # ---- 参考线里程 (注入按弧长触发, 不用欧氏位移) ----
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

            lat_before, _ = lateral_error(ref, ego_xy, s_now)

            # ---- 注入预告 + 距离/时间倒数 ----
            # 预告: 距注入点 <= pre_warn_m 时报一次, 显示本次随机抽到的幅度;
            # 倒数: 距注入点 <= countdown_m 时每 tick 刷新, 剩余时间按当前车速换算
            #       (t ≈ 剩余距离 / v, 车速越低倒数看得越久)。
            remaining = max(next_inject_odo - odo, 0.0)
            if (pre_warn_m > 0 and pre_warn_idx != inj_count
                    and 0.0 < remaining <= pre_warn_m):
                t_est = remaining / max(v_ms, 0.5)
                if banner is not None:
                    banner.pre_warn(next_plan["idx"], remaining,
                                    next_plan["sign"] * next_plan["lateral"],
                                    next_plan["sign"] * next_plan["heading"], t_est)
                pre_warn_idx = inj_count
                if verbose:
                    print(f"[offset] 即将注入 #{next_plan['idx']}: 距 {remaining:.1f} m "
                          f"(约 {t_est:.2f} s) lateral "
                          f"{next_plan['sign'] * next_plan['lateral']:+.2f} m "
                          f"heading {next_plan['sign'] * next_plan['heading']:+.1f}°",
                          flush=True)

            if countdown_m > 0 and 0.0 < remaining <= countdown_m:
                t_est = remaining / max(v_ms, 0.5)
                step = int(math.ceil(remaining))
                if verbose and step != countdown_step:     # 每过 1 m 控制台报一次
                    print(f"[offset] 倒数 {remaining:4.1f} m → #{next_plan['idx']} "
                          f"lateral {next_plan['sign'] * next_plan['lateral']:+.2f} m "
                          f"heading {next_plan['sign'] * next_plan['heading']:+.1f}° "
                          f"约 {t_est:.2f} s 后", flush=True)
                countdown_step = step
                if banner is not None:
                    banner.countdown(next_plan["idx"], remaining, t_est,
                                     next_plan["sign"] * next_plan["lateral"],
                                     next_plan["sign"] * next_plan["heading"])
                # 截图放在 banner 更新之后, 拍到的是倒数行而不是旧的预告行
                if snap_on_countdown and not cd_snapped and render:
                    cd_snapped = True
                    try:
                        p = snap_window(env, out_dir, sim_t)
                        if p:                      # 改名区分注入截图与倒数截图
                            dst = Path(out_dir) / f"countdown_t{sim_t:07.1f}.jpg"
                            p.replace(dst)
                            if verbose:
                                print(f"[offset]   倒数截图 {dst}", flush=True)
                    except Exception as exc:
                        print(f"[offset]   倒数截图失败 ({type(exc).__name__}: {exc})", flush=True)
            else:
                countdown_step = None
            # ---- 注入触发 (幅度来自 plan(), 与预告/倒数显示的一致) ----
            if (odo >= next_inject_odo
                    and float(v.speed_km_h) >= SPEED_READY_FRAC * speed_kmh):
                inj_count += 1
                plan = next_plan
                # 上一窗口若还在跑, 先结掉: 新注入点必定在 >= 观察窗口处,
                # 否则下一条记录会把还没标 complete 的那条覆盖掉。
                if inj_cur is not None:
                    inj_cur["complete"] = (odo - inj_cur["odo_m"]) >= RECOVER_WINDOW_M
                    if not inj_cur["recovered"] and verbose:
                        print(f"[offset]   #{inj_cur['idx']} 窗口被下一次注入截断", flush=True)
                    inj_cur = None
                sign = plan["sign"]
                info = teleport_injection(env, ref, s_now, sign,
                                          plan["lateral"], plan["heading"], align_velocity)
                # 注入后重新读位姿 (waypoints 必须基于新位姿生成)
                ego_xy = np.array(env.agent.position[:2], dtype=float)
                heading = float(env.agent.heading_theta)
                v_ms = float(env.agent.speed_km_h) / 3.6
                lat_after, theta_ref = lateral_error(ref, ego_xy, s_now)
                inj_cur = dict(
                    idx=inj_count, t=round(sim_t, 3), odo_m=round(odo, 3),
                    s_car_m=round(float(s_now), 3),
                    lateral_cmd_m=round(sign * plan["lateral"], 3),
                    heading_cmd_deg=round(sign * plan["heading"], 2),
                    lat_before_m=round(lat_before, 4),
                    lat_after_m=round(lat_after, 4),
                    heading_err_deg=round(math.degrees(wrap_to_pi(heading - theta_ref)), 3),
                    speed_kmh=round(float(v.speed_km_h), 2),
                    x=round(float(ego_xy[0]), 3), y=round(float(ego_xy[1]), 3),
                    recovered=False, recover_dist_m=None, recover_time_s=None,
                    lat_abs_max_m=round(abs(lat_after), 4), steer_sat_max_s=0.0,
                    complete=False, _sat_run=0,
                )
                inj_records.append(inj_cur)
                if montage is not None:
                    try:
                        p = montage.add(ref, ego_xy, heading, inj_cur)
                        if verbose:
                            print(f"[offset]   俯视图 {p}", flush=True)
                    except Exception as exc:
                        print(f"[offset]   俯视图失败 ({type(exc).__name__}: {exc})", flush=True)
                next_inject_odo = odo + float(inject_every_m)
                next_plan = _plan(inj_count + 1)      # 下一颗子弹: 重新抽幅值
                countdown_step = None
                cd_snapped = False
                if banner is not None:
                    banner.fire(inj_count, inj_cur["lateral_cmd_m"],
                                inj_cur["heading_err_deg"], odo,
                                float(inject_every_m))
                if notify:
                    side = "LEFT" if sign > 0 else "RIGHT"
                    mac_notify(f"Offset injection #{inj_count}",
                               f"{side} {plan['lateral']:.2f} m, "
                               f"heading {sign * plan['heading']:+.1f} deg, odo {odo:.0f} m")
                if snap_on_inject:
                    try:
                        p = snap_window(env, out_dir, sim_t)
                        if p and verbose:
                            print(f"[offset]   截图 {p}", flush=True)
                    except Exception as exc:
                        print(f"[offset]   截图失败 ({type(exc).__name__}: {exc})", flush=True)
                if verbose:
                    print(f"[offset] INJECT #{inj_count} t={sim_t:6.2f}s odo={odo:7.1f}m "
                          f"lateral={inj_cur['lateral_cmd_m']:+.2f}m "
                          f"heading={inj_cur['heading_err_deg']:+.1f}° "
                          f"speed={inj_cur['speed_kmh']:.1f}km/h", flush=True)

            # ---- 参考线 → 6 点 waypoints → 控制器 ----
            # 首点必须从自车当前位置出发: lat_now / psi_now 是注入后的真实位姿误差,
            # make_wp_merge 用三次 Hermite 在 merge_len 内把它收敛到参考线。
            # 若像 make_wp 那样先把车投影到线上再取点, 首点会瞬间横移 lat_now,
            # path_from_waypoints 把 "原点→首点" 当急弯 → 曲率限速猛刹。
            lat_now, _ = lateral_error(ref, ego_xy, s_now)
            if merge_m > 0:
                merge_len = float(merge_m)
            else:
                # 合并长度跟纯跟踪前视挂钩: 前视只看得到 look 米, 合并段比它长
                # 太多时路径在车头附近几乎是直线, 控制器几乎不打方向 → 回线很慢。
                look = float(np.clip(
                    ctrl.p["look_base"] + ctrl.p["look_scale"] * v_ms,
                    ctrl.p["look_min"], ctrl.p["look_max"]))
                merge_len = float(np.clip(MERGE_LOOK_GAIN * look,
                                          MERGE_MIN_M, MERGE_MAX_M))
            wp_ego, wp_world, s_k, _lat_k = make_wp_merge(
                ref, ego_xy, heading, v_ms, s_now, lat_now, merge_len, heading_blend)
            s_car = s_now
            lat, theta_now = lateral_error(ref, ego_xy, s_car)
            action = ctrl.compute(wp_ego, float(v.speed_km_h), DT)
            # 指令整形: 先按 0.1 吸附油门 (与 validate_controller 一致), 再限变 化率
            raw_steer, raw_thr = float(action[0]), round(action[1] * 10) / 10
            action = limiter.apply(raw_steer, raw_thr)
            if render and banner is None:
                banner = InjectionBanner(env, hold_s=banner_seconds)
            if render and overlay_np is None and overlay:
                overlay_np = SceneOverlay(env, scope_window=scope_window)
            if overlay_np is not None:
                scope_hist.append((sim_t, float(action[0]), float(action[1])))

            # ---- 记录 (本 tick 生成 waypoints 所用位姿) ----
            offroad, collision = tu.vehicle_status(env, v)
            rows.append(dict(
                t=round(sim_t, 3), x=float(ego_xy[0]), y=float(ego_xy[1]),
                heading=round(heading, 5), speed_kmh=round(float(v.speed_km_h), 3),
                steering=round(float(action[0]), 5), throttle_brake=float(action[1]),
                steer_raw=round(raw_steer, 5), throttle_raw=raw_thr,
                steer_limited=bool(limiter.s_limited_now),
                throttle_limited=bool(limiter.t_limited_now),
                lat_err=round(lat, 4),
                heading_err_deg=round(math.degrees(wrap_to_pi(heading - theta_now)), 3),
                odo_m=round(odo, 3), s_car=round(s_car, 3),
                merge_m=round(float(merge_len), 3),
                wp0_x=round(float(wp_ego[0, 0]), 3),
                wp0_y=round(float(wp_ego[0, 1]), 3),
                inj_id=(inj_cur["idx"] if inj_cur is not None else -1),
                offroad=bool(offroad), collision=bool(collision),
                departure=bool(abs(lat) > CARRIAGEWAY_EDGE_M),
            ))

            # ---- 恢复窗口 (注入后 50 m) ----
            if inj_cur is not None:
                d = odo - inj_cur["odo_m"]
                inj_cur["lat_abs_max_m"] = round(max(inj_cur["lat_abs_max_m"], abs(lat)), 4)
                if (not inj_cur["recovered"]) and abs(lat) <= RECOVER_TOL_M:
                    inj_cur["recovered"] = True
                    inj_cur["recover_dist_m"] = round(d, 3)
                    inj_cur["recover_time_s"] = round(sim_t - inj_cur["t"], 3)
                    if verbose:
                        print(f"[offset]   #{inj_cur['idx']} 回线: {d:.1f} m / "
                              f"{sim_t - inj_cur['t']:.2f} s", flush=True)
                if abs(float(action[0])) >= STEER_SAT_LEVEL:
                    inj_cur["_sat_run"] += 1
                    inj_cur["steer_sat_max_s"] = round(
                        max(inj_cur["steer_sat_max_s"], inj_cur["_sat_run"] * DT), 3)
                else:
                    inj_cur["_sat_run"] = 0
                if d >= RECOVER_WINDOW_M:
                    inj_cur["complete"] = True
                    if not inj_cur["recovered"] and verbose:
                        print(f"[offset]   #{inj_cur['idx']} 未在 {RECOVER_WINDOW_M:g} m 内回线 "
                              f"(last |lat|={abs(lat):.2f} m)", flush=True)
                    inj_cur = None

            # 全局转向饱和连续时长
            if abs(float(action[0])) >= STEER_SAT_LEVEL:
                sat_run += 1
                sat_run_max = max(sat_run_max, sat_run)
            else:
                sat_run = 0

            env.step(action)
            sim_t += DT
            v = env.agent

            if overlay_np is not None:
                try:
                    look_xy = None
                    if ctrl.last_info:
                        pts, arc = path_from_waypoints(wp_ego)
                        tgt = point_at_arc(pts, arc, float(ctrl.last_info["lookahead"]))
                        look_xy = ego_to_world(
                            np.array([[float(tgt[0]), float(tgt[1])]], dtype=float),
                            ego_xy, heading)[0]
                    overlay_np.draw_waypoints(wp_world, look_xy)
                    overlay_np.draw_scopes(scope_hist, sim_t)
                except Exception as exc:
                    print(f"[offset] 叠加层绘制异常, 已关闭叠加层 "
                          f"({type(exc).__name__}: {exc})", flush=True)
                    overlay_np.close()
                    overlay_np = None

            if render:
                rem_r = max(next_inject_odo - odo, 0.0)
                eta_r = rem_r / max(float(v.speed_km_h) / 3.6, 0.5)
                env.render({
                    "t": f"{sim_t:6.1f} s",
                    "speed": f"{v.speed_km_h:5.1f} km/h",
                    "lat_err": f"{lat:+.3f} m",
                    "steer / throttle": f"{rows[-1]['steering']:+.3f} / "
                                        f"{rows[-1]['throttle_brake']:+.3f}",
                    "laps": f"{laps}",
                    "inject": f"#{inj_count}  next in {rem_r:5.1f} m (~{eta_r:4.1f} s)",
                })
            if banner is not None:
                rem_hud = max(next_inject_odo - odo, 0.0)
                eta_hud = rem_hud / max(float(v.speed_km_h) / 3.6, 0.5)
                banner.tick(sim_t, hud_text=(
                    f"inj {inj_count} | odo {odo:7.1f} m | "
                    f"next {rem_hud:5.1f} m (~{eta_hud:4.1f} s) | "
                    f"lat {lat:+.2f} m | v {v.speed_km_h:5.1f} km/h"))

            laps = lap_counter.update(v.position)
            if laps >= 1 and not quick:
                break
            if sim_t >= max_seconds:
                aborted = "timeout"
                break
            if collision:
                aborted = "collision"
                break
            if sim_t > 10.0 and v.speed_km_h < 2.0:
                low_speed_since = sim_t if low_speed_since is None else low_speed_since
                if sim_t - low_speed_since > 5.0:
                    aborted = "stuck"
                    break
            else:
                low_speed_since = None
            if render and not getattr(env, "running", True):
                aborted = "user_exit"
                break
            if verbose and len(rows) % 1000 == 0:
                print(f"[offset] t={sim_t:7.1f}s speed={v.speed_km_h:5.1f}km/h "
                      f"lat={lat:+5.2f}m laps={laps} inj={inj_count}", flush=True)

        if inj_cur is not None:
            inj_cur["complete"] = (odo - inj_cur["odo_m"]) >= RECOVER_WINDOW_M

        metrics = _summarize(rows, inj_records, ref, laps, quick, aborted, ctrl.p,
                             params_source, sim_t, sat_run_max * DT,
                             dict(speed_kmh=speed_kmh, inject_every_m=inject_every_m,
                                  offset_lateral=offset_lateral,
                                  offset_heading_deg=offset_heading_deg,
                                  lateral_min=lateral_min, lateral_max=lateral_max,
                                  heading_min_deg=heading_min_deg,
                                  heading_max_deg=heading_max_deg,
                                  side_mode=side_mode, warmup_m=warmup_m,
                                  inject_mode=inject_mode, align_velocity=align_velocity,
                                  merge_m=merge_m, heading_blend=heading_blend,
                                  countdown_m=countdown_m,
                                  steer_rate_max=steer_rate_max,
                                  throttle_rate_max=throttle_rate_max,
                                  brake_max=brake_max,
                                  spacing=spacing, seed=seed))
        metrics["wall_time_s"] = round(time.time() - wall_start, 1)
        metrics["render"] = bool(render)
        metrics["ref_length_m"] = round(ref.L, 1)
        (out_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        _save_csv(out_dir / "drive_log.csv", rows)
        _save_injections(out_dir / "injection_log.csv", inj_records)
        _plot(out_dir, rows, inj_records, metrics, ref_x, ref_y)
        _plot_inject_random(out_dir, inj_records, metrics)

        if verbose:
            _print_report(metrics, inj_records, out_dir)
        return metrics, out_dir
    finally:
        if overlay_np is not None:
            overlay_np.close()
        if banner is not None:
            banner.close()
        if montage is not None:
            montage.close()
        env.close()


def _check(name, value, threshold, ok, desc):
    return name, dict(value=round(float(value), 6) if np.isfinite(value) else None,
                      threshold=threshold, ok=bool(ok), desc=desc)


def _summarize(rows, inj_records, ref, laps, quick, aborted, params, params_source,
               duration_s, steer_sat_max_s, cfg):
    t = np.array([r["t"] for r in rows])
    lat = np.array([r["lat_err"] for r in rows])
    speed = np.array([r["speed_kmh"] for r in rows])
    steer = np.array([r["steering"] for r in rows])
    thr = np.array([r["throttle_brake"] for r in rows])
    n = len(rows)

    # ---- 指令平滑度 (10 Hz 有限差分) ----
    steer_rate = np.abs(np.diff(steer)) / DT
    thr_rate = np.abs(np.diff(thr)) / DT
    accel = np.diff(speed / 3.6) / DT
    jerk = np.diff(accel) / DT if len(accel) > 1 else np.zeros(1)
    # 蹭路缘会长出一根假峰: 车身越过路缘后 Bullet 磨擦骤增, 一个 tick 吃掉
    # 0.66 m/s 车速而油门根本没动; 而且车速突变往往滞后一两拍 (蹭上去时没掉,
    # 弹回路内后才掉), 所以按 ±ACCEL_NEAR_EDGE_S 窗口内是否贴边来剔除。
    abs_lat = np.abs(lat)
    near_edge = abs_lat.copy()
    reach = max(1, int(round(ACCEL_NEAR_EDGE_S / DT)))
    for k in range(1, reach + 1):
        near_edge[k:] = np.maximum(near_edge[k:], abs_lat[:-k])
        near_edge[:-k] = np.maximum(near_edge[:-k], abs_lat[k:])
    onroad_accel = accel[near_edge[:-1] <= CARRIAGEWAY_EDGE_M - BODY_HALF_WIDTH_M]
    accel_peak_raw = float(np.max(np.abs(accel))) if len(accel) else 0.0
    accel_peak_on = float(np.max(np.abs(onroad_accel))) if len(onroad_accel) else 0.0
    steer_lim_ratio = float(np.mean([bool(r.get("steer_limited", False)) for r in rows]))
    thr_lim_ratio = float(np.mean([bool(r.get("throttle_limited", False)) for r in rows]))
    ctrl_rate_max = max(abs(float(cfg.get("steer_rate_max", 0.0))), 0.0)
    ctrl_thr_max = max(abs(float(cfg.get("throttle_rate_max", 0.0))), 0.0)

    done = [r for r in inj_records if r["complete"]]
    ok = [r for r in done if r["recovered"]]
    rate = (len(ok) / len(done)) if done else 0.0
    dists = np.array([r["recover_dist_m"] for r in ok], dtype=float)
    times = np.array([r["recover_time_s"] for r in ok], dtype=float)
    lat_mags = np.abs([r["lateral_cmd_m"] for r in inj_records])
    head_mags = np.abs([r["heading_cmd_deg"] for r in inj_records])
    left_n = int(sum(1 for r in inj_records if r["lateral_cmd_m"] >= 0))

    offroad_ratio = float(np.mean([r["offroad"] for r in rows])) if rows else 0.0
    departure_ratio = float(np.mean([r["departure"] for r in rows])) if rows else 0.0
    expert_off = expert_offroad_baseline(config.OUT_DIR / "trajectory_expert.json",
                                        rows[-1]["t"] if rows else 0.0)
    collisions = int(sum(r["collision"] for r in rows))

    def _pct(a, q):
        return float(np.percentile(a, q)) if len(a) else float("nan")

    checks = dict([
        _check("inj_count", float(len(inj_records)), ">= 3", len(inj_records) >= 3,
               "实际注入次数"),
        _check("inj_recover_rate", rate, "== 1.0", rate >= 1.0 - 1e-9,
               f"{RECOVER_WINDOW_M:g} m 内回到 ±{RECOVER_TOL_M:g} m 的窗口占比 (仅统计已结束窗口)"),
        _check("inj_recover_dist_max_m", float(dists.max()) if len(dists) else float("nan"),
               f"<= {RECOVER_WINDOW_M:g}",
               bool(len(dists)) and float(dists.max()) <= RECOVER_WINDOW_M,
               "最长恢复距离"),
        _check("inj_collision_frames", float(collisions), "== 0", collisions == 0, "碰撞帧"),
        _check("inj_geom_departure_ratio", departure_ratio, f"<= {DEPARTURE_RATIO_MAX}",
               departure_ratio <= DEPARTURE_RATIO_MAX,
               f"几何出界帧占比 (|lat| > {CARRIAGEWAY_EDGE_M:g} m, 参考线到最窄侧路缘)"),
        _check("inj_steer_sat_run_max_s", float(steer_sat_max_s),
               f"<= {STEER_SAT_RUN_MAX_S}", float(steer_sat_max_s) <= STEER_SAT_RUN_MAX_S,
               f"|steer| >= {STEER_SAT_LEVEL} 的连续时长"),
        _check("inj_completed", float(laps), ">= 1", laps >= 1 or bool(quick),
               "完圈 (quick 只要未中止)"),
    ])
    extra = []
    if ctrl_rate_max > 0:
        extra.append(_check("cmd_steer_rate_max", float(steer_rate.max()) if len(steer_rate) else 0.0,
                            f"<= {ctrl_rate_max:g} /s",
                            bool(len(steer_rate)) and float(steer_rate.max()) <= ctrl_rate_max + 1e-6,
                            "steer 变化率上限 (指令整形后)"))
    if ctrl_thr_max > 0:
        extra.append(_check("cmd_throttle_rate_max", float(thr_rate.max()) if len(thr_rate) else 0.0,
                            f"<= {ctrl_thr_max:g} /s",
                            bool(len(thr_rate)) and float(thr_rate.max()) <= ctrl_thr_max + 1e-6,
                            "throttle/brake 变化率上限 (指令整形后)"))
    extra.append(_check("accel_abs_max_mps2",
                        accel_peak_on,
                        f"<= {ACCEL_ABS_MAX_MPS2:g}",
                        accel_peak_on <= ACCEL_ABS_MAX_MPS2,
                        f"纵向加速度绝对值上限 (只统计 前后 {ACCEL_NEAR_EDGE_S:g} s 内 |lat| 都 <= "
                        f"{CARRIAGEWAY_EDGE_M - BODY_HALF_WIDTH_M:g} m 的 tick; "
                        f"含蹭路缘的原始峰值 {accel_peak_raw:.2f} 仅作参考)"))
    checks.update(dict(extra))

    return dict(
        mode="validate_controller_offset", quick=bool(quick), aborted=aborted,
        completed=bool(laps >= 1) if not quick else aborted is None,
        laps=int(laps), duration_s=round(float(duration_s), 2), num_ticks=n,
        params=params, params_source=params_source,
        inject=dict(
            count=len(inj_records), every_m=cfg["inject_every_m"],
            lateral_m=cfg["offset_lateral"],
            lateral_min_m=cfg["lateral_min"], lateral_max_m=cfg["lateral_max"],
            lateral_abs_min_m=(round(float(lat_mags.min()), 3) if len(lat_mags) else None),
            lateral_abs_mean_m=(round(float(lat_mags.mean()), 3) if len(lat_mags) else None),
            lateral_abs_max_m=(round(float(lat_mags.max()), 3) if len(lat_mags) else None),
            heading_deg=cfg["offset_heading_deg"],
            heading_min_deg=cfg["heading_min_deg"], heading_max_deg=cfg["heading_max_deg"],
            heading_abs_min_deg=(round(float(head_mags.min()), 2) if len(head_mags) else None),
            heading_abs_mean_deg=(round(float(head_mags.mean()), 2) if len(head_mags) else None),
            heading_abs_max_deg=(round(float(head_mags.max()), 2) if len(head_mags) else None),
            side_mode=cfg["side_mode"],
            alternate=(cfg["side_mode"] == "alternate"),
            left_count=left_n, right_count=len(inj_records) - left_n,
            warmup_m=cfg["warmup_m"],
            mode=cfg["inject_mode"], align_velocity=bool(cfg["align_velocity"]),
            speed_kmh=cfg["speed_kmh"], seed=int(cfg["seed"]),
            merge_m=cfg.get("merge_m", 0.0), heading_blend=cfg.get("heading_blend", 0.0),
            spacing_m=cfg["spacing"],
        ),
        recovery=dict(
            windows_done=len(done), success=len(ok), rate=rate,
            dist_median_m=float(np.median(dists)) if len(dists) else None,
            dist_p95_m=_pct(dists, 95) if len(dists) else None,
            dist_max_m=float(dists.max()) if len(dists) else None,
            time_median_s=float(np.median(times)) if len(times) else None,
            time_max_s=float(times.max()) if len(times) else None,
        ),
        lat_abs_mean_m=float(np.mean(np.abs(lat))), lat_abs_p95_m=_pct(np.abs(lat), 95),
        lat_abs_max_m=float(np.max(np.abs(lat))),
        heading_err_abs_max_deg=float(np.max(np.abs(
            [r["heading_err_deg"] for r in rows]))),
        speed_mean_kmh=float(np.mean(speed)), speed_min_kmh=float(np.min(speed)),
        steer_abs_mean=float(np.mean(np.abs(steer))),
        steer_abs_max=float(np.max(np.abs(steer))),
        steer_sat_run_max_s=float(steer_sat_max_s),
        # 指令平滑度
        steer_rate_max_per_s=float(steer_rate.max()) if len(steer_rate) else 0.0,
        steer_rate_p95_per_s=_pct(steer_rate, 95) if len(steer_rate) else 0.0,
        throttle_rate_max_per_s=float(thr_rate.max()) if len(thr_rate) else 0.0,
        throttle_rate_p95_per_s=_pct(thr_rate, 95) if len(thr_rate) else 0.0,
        accel_abs_max_mps2=accel_peak_raw,
        accel_abs_max_onroad_mps2=accel_peak_on,
        accel_abs_p95_mps2=_pct(np.abs(accel), 95) if len(accel) else 0.0,
        jerk_abs_max_mps3=float(np.max(np.abs(jerk))) if len(jerk) else 0.0,
        steer_rate_limited_ratio=steer_lim_ratio,
        throttle_rate_limited_ratio=thr_lim_ratio,
        steer_rate_max=ctrl_rate_max,
        throttle_rate_max=ctrl_thr_max,
        brake_max=float(cfg.get("brake_max", 0.0)),
        collision_frames=collisions, offroad_ratio_on_lane=offroad_ratio,
        offroad_ratio_expert_same_window=round(float(expert_off), 5),
        geom_departure_ratio=departure_ratio,
        geom_departure_edge_m=round(float(CARRIAGEWAY_EDGE_M), 3),
        passed=all(c["ok"] for c in checks.values()),
        checks=checks,
        injections=[{k: r[k] for k in INJ_FIELDS} for r in inj_records],
    )


def _save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _save_injections(path, records):
    if not records:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=INJ_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)


def _plot(out_dir, rows, inj_records, metrics, ref_x, ref_y):
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    ts = np.array([r["t"] for r in rows])
    odo = np.array([r["odo_m"] for r in rows])
    lat = np.array([r["lat_err"] for r in rows])
    herr = np.array([r["heading_err_deg"] for r in rows])
    speed = np.array([r["speed_kmh"] for r in rows])
    steer = np.array([r["steering"] for r in rows])
    thr = np.array([r["throttle_brake"] for r in rows])
    inj_odo = [r["odo_m"] for r in inj_records]
    inj_xy = [(r["x"], r["y"]) for r in inj_records]

    fig, axes = plt.subplots(4, 2, figsize=(15, 17))

    ax = axes[0][0]
    step = max(1, len(ref_x) // 4000)
    ax.plot(np.asarray(ref_x)[::step], np.asarray(ref_y)[::step], "b-", lw=0.8,
            alpha=0.55, label="reference")
    ax.plot([r["x"] for r in rows], [r["y"] for r in rows], "r-", lw=0.9, label="driven")
    if inj_xy:
        # 按方向着色: 红 x = 左偏, 蓝 x = 右偏 (随机/交替一眼看得出)
        for side, color, tag in ((1, "tab:red", "L"), (-1, "tab:blue", "R")):
            pts = [(r["x"], r["y"]) for r in inj_records
                   if (r["lateral_cmd_m"] >= 0) == (side > 0)]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], "x", color=color, ms=5,
                        label=f"inject {tag} ({len(pts)})")
        ax.plot([], [], "k,", label=f"total injections ({len(inj_xy)})")
    ax.set_aspect("equal")
    ax.set_title("Driven trajectory + injection points")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0][1]
    ax.plot(odo, lat, lw=0.8, label="ego lateral error")
    if "wp0_y" in rows[0]:
        ax.plot(odo, [r["wp0_y"] for r in rows], lw=0.6, alpha=0.7,
                color="tab:cyan", label="wp[0] lateral in ego frame")
    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(RECOVER_TOL_M, color="g", ls="--", lw=0.9, label=f"±{RECOVER_TOL_M} m")
    ax.axhline(-RECOVER_TOL_M, color="g", ls="--", lw=0.9)
    for s0 in inj_odo:
        ax.axvline(s0, color="r", lw=0.6, alpha=0.25)
    ax.set_title(f"Lateral error vs odometer (mean|.|={metrics['lat_abs_mean_m']:.3f} m)")
    ax.set_xlabel("odometer along reference (m)")
    ax.set_ylabel("m")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1][0]
    ax.plot(odo, herr, lw=0.8, color="tab:purple")
    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(MAX_HEADING_DEG, color="r", ls=":", lw=0.8)
    ax.axhline(-MAX_HEADING_DEG, color="r", ls=":", lw=0.8)
    for s0 in inj_odo:
        ax.axvline(s0, color="r", lw=0.6, alpha=0.25)
    ax.set_title(f"Heading error (max|.|={metrics['heading_err_abs_max_deg']:.1f} deg)")
    ax.set_xlabel("odometer along reference (m)")
    ax.set_ylabel("deg")
    ax.grid(alpha=0.3)

    ax = axes[1][1]
    ax.plot(ts, speed, lw=0.7, label="speed")
    ax.axhline(metrics["inject"]["speed_kmh"], color="g", ls="--", lw=0.8, label="target")
    ax.set_title("Speed")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("km/h")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2][0]
    if "steer_raw" in rows[0]:
        ax.plot(ts, [r["steer_raw"] for r in rows], lw=0.5, color="tab:gray", alpha=0.7,
                label="raw (controller)")
    ax.plot(ts, steer, lw=0.8, color="tab:blue", label="applied (after slew limit)")
    ax.axhline(STEER_SAT_LEVEL, color="r", ls="--", lw=0.8, label=f"sat {STEER_SAT_LEVEL}")
    ax.axhline(-STEER_SAT_LEVEL, color="r", ls="--", lw=0.8)
    ax.set_title(f"Steering (sat run max {metrics['steer_sat_run_max_s']:.1f} s)")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("normalized")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)

    ax = axes[2][1]
    if "throttle_raw" in rows[0]:
        ax.plot(ts, [r["throttle_raw"] for r in rows], lw=0.5, color="tab:gray", alpha=0.7,
                label="raw (controller)")
    ax.plot(ts, thr, lw=0.8, color="tab:orange", label="applied (after slew/brake limit)")
    ax.axhline(0, color="k", lw=0.5)
    if metrics.get("brake_max", 0) > 0:
        ax.axhline(-metrics["brake_max"], color="tab:red", ls=":", lw=0.8,
                   label=f"brake cap -{metrics['brake_max']:g}")
    ax.set_title("Throttle (+) / brake (-)")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("normalized")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)

    # 指令变化率: 看指令整形是否兑现 (红色虚线是限幅值)
    ts_d = ts[1:]
    ax = axes[3][0]
    ax.plot(ts_d, np.abs(np.diff(steer)) / DT, lw=0.6, label="|d steer/dt|")
    ax.plot(ts_d, np.abs(np.diff(thr)) / DT, lw=0.6, alpha=0.85,
            color="tab:orange", label="|d throttle/dt|")
    if metrics.get("steer_rate_max", 0) > 0:
        ax.axhline(metrics["steer_rate_max"], color="r", ls="--", lw=0.8,
                   label="steer limit")
    if metrics.get("throttle_rate_max", 0) > 0:
        ax.axhline(metrics["throttle_rate_max"], color="tab:red", ls=":", lw=0.8,
                   label="throttle limit")
    ax.set_title(f"Command rate (clipped: steer "
                 f"{100.0 * metrics['steer_rate_limited_ratio']:.1f}% / throttle "
                 f"{100.0 * metrics['throttle_rate_limited_ratio']:.1f}% of ticks)")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("1/s")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # 纵向加速度: 急刹/急加速的直接证据
    ax = axes[3][1]
    ax.plot(ts_d, np.diff(speed) / 3.6 / DT, lw=0.6, color="tab:green")
    ax.axhline(ACCEL_ABS_MAX_MPS2, color="r", ls="--", lw=0.8)
    ax.axhline(-ACCEL_ABS_MAX_MPS2, color="r", ls="--", lw=0.8,
               label=f"±{ACCEL_ABS_MAX_MPS2:g} m/s²")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"Longitudinal accel (max|.|={metrics['accel_abs_max_onroad_mps2']:.2f} "
                 f"onroad / {metrics['accel_abs_max_mps2']:.2f} raw)")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("m/s²")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    rec = metrics["recovery"]
    fig.suptitle(
        f"Offset injection validation: passed={metrics['passed']} laps={metrics['laps']} "
        f"injections={metrics['inject']['count']} "
        f"recovered={rec['success']}/{rec['windows_done']} "
        f"({100.0 * rec['rate']:.0f}%)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "plots.png", dpi=130)
    plt.close(fig)



def _plot_inject_random(out_dir, inj_records, metrics):
    """随机性专图: 方向序列 / 横向幅值 / 航向幅值一眼看全。"""
    if not inj_records:
        return
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    inj = metrics["inject"]
    idx = np.arange(1, len(inj_records) + 1)
    lat = np.array([r["lateral_cmd_m"] for r in inj_records])
    head = np.array([r["heading_cmd_deg"] for r in inj_records])
    colors = ["tab:red" if v >= 0 else "tab:blue" for v in lat]

    fig, axes = plt.subplots(3, 1, figsize=(13, 10))

    # (1) 带符号横向幅值: 每根柱子就是一次注入, 颜色 = 方向
    ax = axes[0]
    ax.vlines(idx, 0, lat, color=colors, lw=1.6)
    ax.scatter(idx, lat, c=colors, s=16, zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    for y in (inj["lateral_min_m"], inj["lateral_max_m"]):
        ax.axhline(y, color="gray", ls="--", lw=0.8)
        ax.axhline(-y, color="gray", ls="--", lw=0.8)
    ax.set_title(f"Signed lateral offset per injection (L={inj['left_count']} / R={inj['right_count']}, "
                 f"side_mode={inj['side_mode']})")
    ax.set_xlabel("injection #")
    ax.set_ylabel("lateral (m)")
    ax.grid(alpha=0.3)

    # (2) 航向幅值: 与横向同侧, 但幅值独立抽
    ax = axes[1]
    ax.vlines(idx, 0, head, color=colors, lw=1.6)
    ax.scatter(idx, head, c=colors, s=16, zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    for y in (inj["heading_min_deg"], inj["heading_max_deg"]):
        ax.axhline(y, color="gray", ls="--", lw=0.8)
        ax.axhline(-y, color="gray", ls="--", lw=0.8)
    ax.set_title(f"Signed heading offset per injection "
                 f"(|heading| {inj['heading_abs_min_deg']}-{inj['heading_abs_max_deg']} deg, "
                 f"mean {inj['heading_abs_mean_deg']})")
    ax.set_xlabel("injection #")
    ax.set_ylabel("heading (deg)")
    ax.grid(alpha=0.3)

    # (3) 幅值散布: 横/纵幅值互相独立 → 点应均匀铺满矩形
    ax = axes[2]
    ax.scatter(np.abs(lat), np.abs(head), c=colors, s=18, alpha=0.8)
    ax.axvline(inj["lateral_min_m"], color="gray", ls="--", lw=0.8)
    ax.axvline(inj["lateral_max_m"], color="gray", ls="--", lw=0.8)
    ax.set_xlim(0.0, max(inj["lateral_max_m"] + 0.5, float(np.abs(lat).max()) + 0.3))
    ax.set_xlabel("|lateral| (m)")
    ax.set_ylabel("|heading| (deg)")
    ax.set_title("Amplitude scatter (red=L, blue=R): uniform over the allowed box, not a fixed pair")
    ax.grid(alpha=0.3)

    fig.suptitle(f"Injection randomness: {inj['count']} injections, "
                 f"|lat| {inj['lateral_abs_min_m']}-{inj['lateral_abs_max_m']} m "
                 f"(mean {inj['lateral_abs_mean_m']}), seed={inj['seed']}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "inject_random.png", dpi=130)
    plt.close(fig)


class TopdownMontage:
    """10x10 俯视图拼图: 一张图预留 100 个格子, 每次注入填一格并覆盖保存。

    每个小格换到"参考线局部坐标" (x=沿路里程, y=横向偏移, 左正右负):
    参考线固定在 y=0, 正好是格子的水平中线; 红车相对中线偏了几米、车头
    和中线夹角几度, 直接读格子就行, 不用再猜图中心是谁。
    图中: 蓝实线=参考线(格子中线), 灰虚线=车道分隔线(±0.5 车道宽),
    深灰实线=路面边缘(±1.5 车道宽), 红矩形=注入后的自车, 红箭头=车头方向,
    黑点线=横向偏移, 左上角文字=注入编号 / 横向偏差 / 航向误差。
    只用于目视核对, 不参与判据, 也不影响控制。
    产物 <out>/topdown_10x10.png (满 100 格自动开 _p02), 每次覆盖同一个文件。
    """

    N = 10                 # 10 x 10 = 100 格
    HALF_M = 7.5           # 每格显示 ±7.5 m
    CAR_L, CAR_W = 4.5, 1.85

    def __init__(self, out_dir, seed=None):
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle

        self._plt, self._Rectangle = plt, Rectangle
        self.out_dir = Path(out_dir)
        self.seed = seed
        self.page = 0
        self.filled = 0
        self.fig = None
        self._new_page()

    def _new_page(self):
        if self.fig is not None:
            self._plt.close(self.fig)
        self.page += 1
        self.filled = 0
        self.fig, axes = self._plt.subplots(self.N, self.N, figsize=(15.0, 15.0))
        self.axes = axes.ravel()
        for ax in self.axes:                     # 100 个空格先摆好, 填一格画一格
            ax.set_xlim(-self.HALF_M, self.HALF_M)
            ax.set_ylim(-self.HALF_M, self.HALF_M)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("0.88")
        name = "topdown_10x10.png" if self.page == 1 else f"topdown_10x10_p{self.page:02d}.png"
        self.path = self.out_dir / name

    def add(self, ref: ReferencePath, ego_xy, heading, inj):
        """把一次注入画进下一格, 返回拼图路径。"""
        ax = self.axes[self.filled]
        half = self.HALF_M
        s0 = float(inj["s_car_m"])
        p0 = np.asarray(ref.point_at(s0), dtype=float)
        theta0 = float(np.asarray(ref.tangent_at(s0), dtype=float)[0])
        tx, ty = math.cos(theta0), math.sin(theta0)      # x 轴 = 参考线切向
        nx0, ny0 = -ty, tx                              # y 轴 = 左法向

        d = np.arange(-half, half + 0.25, 1.0)
        pts = np.asarray(ref.point_at(s0 + d), dtype=float) - p0
        th = np.asarray(ref.tangent_at(s0 + d), dtype=float)

        ax.set_axis_on()
        for sp in ax.spines.values():
            sp.set_color("black")
        for off_w, style, color, lw in ((0.5, "--", "0.6", 0.6),
                                        (1.5, "-", "0.35", 0.9)):
            for sgn in (-1, 1):
                q = pts + (sgn * off_w * LANE_WIDTH) * np.stack(
                    [-np.sin(th), np.cos(th)], axis=1)
                ax.plot(q[:, 0] * tx + q[:, 1] * ty,               # 投到局部系
                        q[:, 0] * nx0 + q[:, 1] * ny0,
                        style, color=color, lw=lw)
        ax.axhline(0.0, color="tab:blue", lw=1.0)     # 参考线 = 格子水平中线

        ego = np.asarray(ego_xy, dtype=float) - p0
        ex = float(ego[0] * tx + ego[1] * ty)
        ey = float(ego[0] * nx0 + ego[1] * ny0)
        dpsi = float(inj["heading_err_deg"])
        ax.plot([0.0, ex], [0.0, ey], "k:", lw=0.7)
        ax.plot([0.0], [0.0], "o", color="tab:blue", ms=2.0)
        ax.add_patch(self._Rectangle((ex - self.CAR_L / 2, ey - self.CAR_W / 2),
                                     self.CAR_L, self.CAR_W, angle=dpsi,
                                     rotation_point="center", facecolor="tab:red",
                                     edgecolor="darkred", alpha=0.9))
        ang = math.radians(dpsi)
        ax.annotate("", xy=(ex + 4.5 * math.cos(ang), ey + 4.5 * math.sin(ang)),
                    xytext=(ex, ey),
                    arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.0))

        lat_cmd = float(inj["lateral_cmd_m"])
        ax.text(-half + 0.3, half - 0.4,
                f"#{int(inj['idx'])} {lat_cmd:+.1f} m {dpsi:+.0f} deg",
                fontsize=5.5, va="top",
                color="tab:red" if lat_cmd > 0 else "tab:blue")
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        self.filled += 1
        self._save()
        dst = self.path
        if self.filled >= self.N * self.N:            # 满 100 格 → 下一张拼图
            self._new_page()
        return dst

    def _save(self):
        self.fig.suptitle(
            f"Teleport injection, top-down — page {self.page}, {self.filled}/{self.N * self.N} slots"
            + (f"  (seed={self.seed})" if self.seed is not None else "")
            + "\nblue = reference = panel centre | grey dashed / solid = lane divider / road edge | "
              "red = ego right after injection | corner text: red = left of ref, blue = right",
            fontsize=10)
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.945, bottom=0.01,
                                 wspace=0.10, hspace=0.16)
        self.fig.savefig(self.path, dpi=100)

    def close(self):
        if self.fig is not None:
            self._plt.close(self.fig)


def _print_report(metrics, inj_records, out_dir):
    rec = metrics["recovery"]
    print(f"[offset] 完成: laps={metrics['laps']} aborted={metrics['aborted']} "
          f"注入 {metrics['inject']['count']} 次, "
          f"回线 {rec['success']}/{rec['windows_done']} "
          f"({100.0 * rec['rate']:.0f}%), "
          f"恢复距离中位 {rec['dist_median_m']} m, "
          f"mean|lat|={metrics['lat_abs_mean_m']:.3f} m", flush=True)
    print(f"[offset] 注入幅度: |lat| {metrics['inject']['lateral_abs_min_m']}-"
          f"{metrics['inject']['lateral_abs_max_m']} m (均值 "
          f"{metrics['inject']['lateral_abs_mean_m']} m), |heading| "
          f"{metrics['inject']['heading_abs_min_deg']}-"
          f"{metrics['inject']['heading_abs_max_deg']}° (均值 "
          f"{metrics['inject']['heading_abs_mean_deg']}°)", flush=True)
    print(f"[offset] 平滑度: |dsteer/dt|max={metrics['steer_rate_max_per_s']:.2f}/s "
          f"|dthr/dt|max={metrics['throttle_rate_max_per_s']:.2f}/s "
          f"|accel|max={metrics['accel_abs_max_onroad_mps2']:.2f} m/s² "
          f"(含蹭路缘原始峰 {metrics['accel_abs_max_mps2']:.2f}) "
          f"限幅占比 steer {100.0 * metrics['steer_rate_limited_ratio']:.1f}% / "
          f"thr {100.0 * metrics['throttle_rate_limited_ratio']:.1f}%", flush=True)
    for r in inj_records:
        flag = "OK " if r["recovered"] else "MISS"
        print(f"[offset]   #{r['idx']:3d} odo={r['odo_m']:8.1f} m "
              f"lat={r['lat_after_m']:+6.2f} m heading={r['heading_err_deg']:+6.1f}° "
              f"{flag} dist={r['recover_dist_m']} m time={r['recover_time_s']} s "
              f"max|lat|={r['lat_abs_max_m']:.2f} m", flush=True)
    for name, c in metrics["checks"].items():
        print(f"[offset]   {name}: value={c['value']} thr={c['threshold']} "
              f"{'PASS' if c['ok'] else 'FAIL'}", flush=True)
    print(f"[offset] 总体 {'PASS' if metrics['passed'] else 'FAIL'} "
          f"耗时 {metrics['wall_time_s']}s → {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="偏移注入 + 控制器恢复验证")
    parser.add_argument("--quick", action="store_true", help="只跑前 90s")
    parser.add_argument("--render", action="store_true", help="开窗口目视 (屏显英文)")
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED_KMH,
                        help="巡航速度 km/h (40-72)")
    parser.add_argument("--inject-every-m", type=float, default=DEFAULT_EVERY_M,
                        help="每行驶多少米注入一次 (默认 50)")
    parser.add_argument("--offset-lateral", type=float, default=None,
                        help="固定横向幅度 m (不填 = 在 --lateral-min/max 间随机)")
    parser.add_argument("--offset-heading-deg", type=float, default=None,
                        help="固定航向幅度 deg (不填 = 在 --heading-min/max-deg 间随机, <= 45)")
    parser.add_argument("--lateral-min", type=float, default=DEFAULT_LATERAL_MIN,
                        help="随机横向幅度下限 m (默认 1.5)")
    parser.add_argument("--lateral-max", type=float, default=DEFAULT_LATERAL_MAX,
                        help="随机横向幅度上限 m (默认 4.0)")
    parser.add_argument("--heading-min-deg", type=float, default=DEFAULT_HEADING_MIN_DEG,
                        help="随机航向幅度下限 deg (默认 8)")
    parser.add_argument("--heading-max-deg", type=float, default=DEFAULT_HEADING_MAX_DEG,
                        help="随机航向幅度上限 deg (默认 24, <= 45)")
    parser.add_argument("--side-mode", type=str, default=DEFAULT_SIDE_MODE,
                        choices=["random", "alternate", "left", "right"],
                        help="注入方向: random=每点独立随机 (默认), "
                             "alternate=严格左右交替, left/right=固定")
    parser.add_argument("--no-alternate", action="store_true",
                        help="等同 --side-mode left (兼容旧用法)")
    parser.add_argument("--warmup-m", type=float, default=DEFAULT_WARMUP_M,
                        help="0 速起步后的加速段, 不注入 (默认 100 m)")
    parser.add_argument("--inject-mode", type=str, default="teleport",
                        choices=["teleport", "smooth"],
                        help="teleport=瞬时位姿注入 (默认); smooth 尚未实现")
    parser.add_argument("--no-align-velocity", action="store_true",
                        help="注入时保持原速度方向 (默认让速度跟车头一致)")
    parser.add_argument("--params", type=str, default=None,
                        help="控制器参数 json; 不存在则退回 config.GEO_PARAMS")
    parser.add_argument("--save-params", type=str, default=None,
                        help="把本次生效参数写入该文件 (拒绝写 best_geo_params.json)")
    parser.add_argument("--out", type=str, default=None)
    parser.add_argument("--spacing", type=float, default=1.0, help="参考线重采样间距 m")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="仿真时长上限 s (默认 quick=90, 整圈=1500)")
    parser.add_argument("--no-overlay", action="store_true",
                        help="--render 下不画 waypoints / steer-throttle 曲线")
    parser.add_argument("--scope-window", type=float, default=SCOPE_WINDOW_S,
                        help="steer/throttle 曲线回看时长 s")
    parser.add_argument("--render-fps", type=float, default=None,
                        help="--render 下的渲染帧率上限 (默认约 50)")
    parser.add_argument("--banner-seconds", type=float, default=DEFAULT_BANNER_S,
                        help="注入 Banner 显示时长 s (默认 3)")
    parser.add_argument("--pre-warn-m", type=float, default=DEFAULT_PRE_WARN_M,
                        help="距注入点多远先出 '即将注入' 预告 (默认 15 m, 0=关闭)")
    parser.add_argument("--countdown-m", type=float, default=DEFAULT_COUNTDOWN_M,
                        help="距注入点 <= 该距离时按距离/时间倒数 (默认 5 m, 0=关闭)")
    parser.add_argument("--steer-rate-max", type=float, default=DEFAULT_STEER_RATE_MAX,
                        help="steer 变化率上限 (归一化 /s, 默认 2.0, 0=关闭)")
    parser.add_argument("--throttle-rate-max", type=float, default=DEFAULT_THROTTLE_RATE_MAX,
                        help="throttle/brake 变化率上限 (归一化 /s, 默认 2.5, 0=关闭)")
    parser.add_argument("--brake-max", type=float, default=DEFAULT_BRAKE_MAX,
                        help="制动踏板幅度上限 |throttle| (默认 0.6, 0=不封顶); "
                             "封顶后恢复段的峰值纵向减速度约 6 m/s²")
    parser.add_argument("--merge-m", type=float, default=DEFAULT_MERGE_M,
                        help="waypoints 从自车收敛到参考线的长度 m "
                             "(0=按前视距离自动, 默认 0)")
    parser.add_argument("--heading-blend", type=float, default=MERGE_HEADING_BLEND,
                        help="合并曲线贴合航向误差的程度 0-1 "
                             "(1=首段与车头相切, 0=只混合横向; 默认 1)")
    parser.add_argument("--notify", action="store_true",
                        help="注入时额外发 macOS 系统通知")
    parser.add_argument("--snap-on-inject", action="store_true",
                        help="--render 下每次注入存一张截图 (取证 Banner)")
    parser.add_argument("--snap-on-countdown", action="store_true",
                        help="--render 下每次倒数开始时存一张截图 (取证 5 m 倒数)")
    parser.add_argument("--no-topdown", action="store_true",
                        help="不画 10x10 俯视图拼图 (默认存 <out>/topdown_10x10.png)")
    parser.add_argument("--quiet", action="store_true", help="不打印逐次注入明细")
    args = parser.parse_args()

    m, _ = run(
        quick=args.quick, render=args.render, speed_kmh=args.speed,
        inject_every_m=args.inject_every_m, offset_lateral=args.offset_lateral,
        offset_heading_deg=args.offset_heading_deg,
        side_mode=("left" if args.no_alternate else args.side_mode),
        lateral_min=args.lateral_min, lateral_max=args.lateral_max,
        heading_min_deg=args.heading_min_deg, heading_max_deg=args.heading_max_deg,
        warmup_m=args.warmup_m, params_path=args.params,
        save_params_path=args.save_params, out_dir=args.out, spacing=args.spacing,
        seed=args.seed, max_seconds=args.max_seconds, overlay=not args.no_overlay,
        scope_window=args.scope_window, render_fps=args.render_fps,
        banner_seconds=args.banner_seconds, pre_warn_m=args.pre_warn_m,
        countdown_m=args.countdown_m,
        steer_rate_max=args.steer_rate_max,
        throttle_rate_max=args.throttle_rate_max,
        brake_max=args.brake_max,
        align_velocity=not args.no_align_velocity, notify=args.notify,
        inject_mode=args.inject_mode, snap_on_inject=args.snap_on_inject,
        snap_on_countdown=args.snap_on_countdown,
        topdown=not args.no_topdown,
        merge_m=args.merge_m, heading_blend=args.heading_blend, verbose=not args.quiet,
    )
    raise SystemExit(0 if m["passed"] else 1)


if __name__ == "__main__":
    main()