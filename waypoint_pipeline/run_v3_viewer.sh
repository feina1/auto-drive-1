#!/usr/bin/env bash
# 启动 MetaDrive 开窗可视化: offset v3 模型 (50 km/h, 与训练数据同速)
set -euo pipefail

cd "$(dirname "$0")"
export DISPLAY="${DISPLAY:-:0}"

# 清理可能残留的 viewer 进程
pkill -f "dinov3_best.pt.*--speed" 2>/dev/null || true

# 注意: viewer.py 的 --speed 只设 spawn speed,
# 控制器巡航目标由 config.TARGET_SPEED_KMH 控制 (默认 70),
# 这里在进入 viewer 前把它改写成 50, 与 v3 训练速度对齐。
exec conda run --no-capture-output -n autodrive python -c "
import sys, config
config.TARGET_SPEED_KMH = 50.0
import viewer
sys.argv = ['viewer.py',
            '--ckpt', 'output/training_offset_v3/dinov3_best.pt',
            '--speed', '50',
            '--max-seconds', '120',
            '--realtime',
            '--device', 'cuda']
viewer.main()
"
