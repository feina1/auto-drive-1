"""偏移回线 clip 回放器 (单文件 Flask 网页版).

按 "一次偏移一个 clip" 组织 output/record_offset/<version>/:
  - clip 列表: 来源 frames.jsonl 遥测分组 (recover 按 inj_id, cruise 按
    速度档 + 30 s 时间块), 图像以 dataset_offset_<version>.npz 入库帧为准
    (含 split / pose / wp_actual / wp_ref); 无 npz 时退回 frames.jsonl 的 img.
  - 播放: 按原始 t 推进 (10 Hz 遥测做指标与曲线游标, 0.5 s 图做相机帧),
    支持播放/暂停/倍速/逐帧/拖时间轴/循环.
  - 同屏: 相机图 + 当前帧指标 + 4 条曲线 (speed / lat_err / heading_err /
    steer+throttle) + 俯视轨迹 (clip 轨迹 + 车头 + 当前帧 GT/参考 waypoints).

用法:
    python3 clip_viewer.py                              # 默认 root=output/record_offset
    python3 clip_viewer.py --root output/record_offset --port 5001
    python3 clip_viewer.py --root output/record_offset --host 0.0.0.0

浏览器打开 http://127.0.0.1:5001 .
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory

GROUP_BLOCK_S = 30.0
HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / "output" / "record_offset"

app = Flask(__name__)
ROOT = DEFAULT_ROOT
_CACHE = {}
_LOCK = threading.Lock()


def _speed_tag(v) -> str:
    return f"s{int(round(float(v))):02d}"


def _wp_world(wp, pose):
    """ego 系 waypoints -> 世界系 (与 training/closed_loop.py 的 world_to_ego 互逆)."""
    x, y, h = pose
    c, s = math.cos(h), math.sin(h)
    out = []
    for px, py in np.asarray(wp, dtype=float):
        out.append([round(x + c * float(px) - s * float(py), 3),
                    round(y + s * float(px) + c * float(py), 3)])
    return out


def _make_clip(cid, kind, inj_id, tel, img_entries, npz):
    ts = [float(r["t"]) for r in tel]
    lats = [float(r["lat_err"]) for r in tel]
    heads = [float(r["heading_err_deg"]) for r in tel]
    images = []
    for item, idx in img_entries:
        e = dict(item)
        e["url"] = item["img"]
        if idx is not None and npz is not None:
            e["pose"] = [round(float(npz["xy"][idx][0]), 3),
                         round(float(npz["xy"][idx][1]), 3),
                         round(float(npz["heading"][idx]), 5)]
            e["wp_actual"] = _wp_world(npz["wp_actual"][idx], e["pose"])
            e["wp_ref"] = _wp_world(npz["wp_ref"][idx], e["pose"])
        images.append(e)
    images.sort(key=lambda e: e["t"])
    splits = {e.get("split") for e in images if e.get("split") is not None}
    split = None
    if len(splits) == 1:
        split = "val" if 1 in splits else "train"
    elif len(splits) > 1:
        split = "mixed"
    spd = float(tel[0].get("target_speed_kmh", 0.0)) if tel else 0.0
    return {
        "id": cid, "kind": kind, "inj_id": int(inj_id),
        "speed": round(spd, 1), "speed_tag": _speed_tag(spd),
        "t0": round(min(ts), 3), "t1": round(max(ts), 3),
        "n_tel": len(tel), "n_img": len(images),
        "lat0": round(lats[0], 3) if lats else None,
        "head0": round(heads[0], 2) if heads else None,
        "max_abs_lat": round(max(abs(x) for x in lats), 3) if lats else None,
        "max_abs_head": round(max(abs(x) for x in heads), 2) if heads else None,
        "split": split,
        "img0": images[0]["img"] if images else "",
        "_tel": tel, "_images": images,
    }


def _build_version(version, rows, meta, npz):
    inj_rows = defaultdict(list)
    cruise_rows = defaultdict(list)
    for r in rows:
        if int(r.get("inj_id", -1)) >= 0:
            inj_rows[int(r["inj_id"])].append(r)
        elif r.get("kind") == "cruise":
            tag = _speed_tag(r["target_speed_kmh"])
            cruise_rows[(tag, int(float(r["t"]) // GROUP_BLOCK_S))].append(r)

    imgs_inj = defaultdict(list)
    imgs_cruise = defaultdict(list)
    if npz is not None:
        n = len(npz["frame_id"])
        for i in range(n):
            kind = int(npz["kind"][i])
            item = {
                "frame_id": int(npz["frame_id"][i]),
                "t": round(float(npz["t"][i]), 3),
                "img": str(npz["img"][i]),
                "split": int(npz["split"][i]),
            }
            if kind == 1:
                imgs_inj[int(npz["inj_id"][i])].append((item, i))
            else:
                tag = _speed_tag(float(npz["target_speed_kmh"][i]))
                blk = int(float(npz["t"][i]) // GROUP_BLOCK_S)
                imgs_cruise[(tag, blk)].append((item, i))
    else:
        for r in rows:
            if not r.get("img"):
                continue
            item = {"frame_id": int(r["frame_id"]), "t": round(float(r["t"]), 3),
                    "img": r["img"], "split": None}
            if int(r.get("inj_id", -1)) >= 0:
                imgs_inj[int(r["inj_id"])].append((item, None))
            else:
                tag = _speed_tag(r["target_speed_kmh"])
                blk = int(float(r["t"]) // GROUP_BLOCK_S)
                imgs_cruise[(tag, blk)].append((item, None))

    clips = {}
    for inj_id in sorted(inj_rows):
        imgs = imgs_inj.get(inj_id) or []
        if not imgs:
            continue
        cid = f"inj{inj_id}"
        clips[cid] = _make_clip(cid, "recover", inj_id, inj_rows[inj_id], imgs, npz)
    for key in sorted(imgs_cruise):
        tag, blk = key
        imgs = imgs_cruise[key]
        tel = cruise_rows.get(key) or []
        if not tel:
            continue
        cid = f"cruise_{tag}_b{blk}"
        clips[cid] = _make_clip(cid, "cruise", -1, tel, imgs, npz)

    order = sorted(clips, key=lambda cid: (
        clips[cid]["speed"],
        0 if clips[cid]["kind"] == "recover" else 1,
        clips[cid]["t0"],
        clips[cid]["inj_id"] if clips[cid]["inj_id"] >= 0 else 0,
    ))
    speeds = sorted({clips[cid]["speed_tag"] for cid in order},
                    key=lambda t: int(t[1:]))
    return {"version": version, "meta": meta, "clips": clips,
            "clip_order": order, "speeds": speeds, "rows": len(rows)}


def _load_version(version: str):
    if not version or "/" in version or "\\" in version or version in (".", ".."):
        raise FileNotFoundError(f"非法 version: {version!r}")
    vdir = (ROOT / version).resolve()
    if not vdir.is_dir() or vdir.parent != ROOT.resolve():
        raise FileNotFoundError(f"未找到数据目录: {vdir}")
    fj = vdir / "frames.jsonl"
    if not fj.is_file():
        raise FileNotFoundError(f"{version}/frames.jsonl 不存在 (录制未结束?)")
    npz_path = vdir / f"dataset_offset_{version}.npz"
    meta_path = vdir / "meta.json"
    stamp = (fj.stat().st_mtime_ns,
             npz_path.stat().st_mtime_ns if npz_path.is_file() else 0,
             meta_path.stat().st_mtime_ns if meta_path.is_file() else 0)
    with _LOCK:
        ent = _CACHE.get(version)
        if ent and ent["stamp"] == stamp:
            return ent["data"]
    t0 = time.time()
    rows = []
    with open(fj, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    meta = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    npz = None
    if npz_path.is_file():
        with np.load(npz_path, allow_pickle=True) as d:
            npz = {k: d[k] for k in d.files}
    data = _build_version(version, rows, meta, npz)
    data["load_s"] = round(time.time() - t0, 2)
    with _LOCK:
        _CACHE[version] = {"stamp": stamp, "data": data}
    return data


def _clip_summary(c):
    return {k: v for k, v in c.items() if not k.startswith("_")}


def _clip_payload(c):
    tel = c["_tel"]
    keys = [("t", "t"), ("frame_id", "frame_id"), ("speed", "speed_kmh"),
            ("target", "target_speed_kmh"), ("lat", "lat_err"),
            ("head", "heading_err_deg"), ("steer", "steer"),
            ("throttle", "throttle"), ("x", "x"), ("y", "y"),
            ("heading", "heading"), ("odo", "odo_m")]
    tel_out = {j: [r[k] for r in tel] for j, k in keys}
    images = [{k: v for k, v in e.items() if k != "img"} for e in c["_images"]]
    payload = _clip_summary(c)
    payload["tel"] = tel_out
    payload["images"] = images
    return payload


def _versions():
    if not ROOT.is_dir():
        return []
    out = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir():
            continue
        fj = d / "frames.jsonl"
        if not fj.is_file():
            continue
        info = {"version": d.name, "mtime": fj.stat().st_mtime,
                "has_npz": any(d.glob("dataset_offset_*.npz"))}
        mp = d / "meta.json"
        if mp.is_file():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                info.update({
                    "injections": m.get("injections"),
                    "frames_total": m.get("frames_total"),
                    "images_written": m.get("images_written"),
                    "created_at": m.get("created_at"),
                    "speeds": (m.get("config") or {}).get("speeds") or [],
                    "dataset": m.get("dataset") or {},
                })
            except Exception:
                pass
        out.append(info)
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


@app.get("/")
def index():
    return Response(PAGE_HTML, content_type="text/html; charset=utf-8")


@app.get("/favicon.ico")
def favicon():
    return ("", 204)


@app.get("/api/versions")
def api_versions():
    return jsonify({"root": str(ROOT), "versions": _versions()})


@app.get("/api/clips")
def api_clips():
    version = request.args.get("version", "")
    try:
        vd = _load_version(version)
    except Exception as exc:
        return jsonify({"error": str(exc), "clips": []}), 404
    kind = request.args.get("kind", "")
    speed = request.args.get("speed", "")
    clips = []
    for cid in vd["clip_order"]:
        c = vd["clips"][cid]
        if kind and c["kind"] != kind:
            continue
        if speed and c["speed_tag"] != speed:
            continue
        clips.append(_clip_summary(c))
    return jsonify({"version": version, "speeds": vd["speeds"],
                    "total": len(clips), "clips": clips,
                    "load_s": vd["load_s"], "rows": vd["rows"]})


@app.get("/api/clip")
def api_clip():
    version = request.args.get("version", "")
    cid = request.args.get("id", "")
    try:
        vd = _load_version(version)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 404
    c = vd["clips"].get(cid)
    if c is None:
        return jsonify({"error": f"clip not found: {cid}"}), 404
    return jsonify(_clip_payload(c))


@app.get("/img/<version>/<path:rel>")
def img(version, rel):
    if not version or "/" in version or "\\" in version or version in (".", ".."):
        return ("", 400)
    return send_from_directory(str(ROOT / version), rel)


PAGE_HTML = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Offset Clip Viewer</title>
<style>
:root{--bg:#0f1216;--panel:#161b22;--line:#263040;--fg:#e6edf3;--muted:#8b949e;--accent:#58a6ff;}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:13px/1.45 -apple-system,"Segoe UI",Roboto,"PingFang SC","Microsoft YaHei",sans-serif;}
header{display:flex;flex-wrap:wrap;align-items:center;gap:10px;padding:8px 12px;border-bottom:1px solid var(--line);background:#11161d;position:sticky;top:0;z-index:5}
.brand{font-weight:600;color:var(--accent);margin-right:6px}
label{color:var(--muted);display:inline-flex;align-items:center;gap:5px}
select,button,input[type=range]{background:var(--panel);color:var(--fg);border:1px solid var(--line);border-radius:5px;padding:3px 6px;font-size:13px}
button{cursor:pointer}
button:hover{border-color:#4b5563}
button.primary{background:#1f6feb;border-color:#1f6feb}
main{display:grid;grid-template-columns:minmax(0,1fr) 430px;gap:12px;padding:12px;align-items:start}
@media (max-width:1050px){main{grid-template-columns:1fr}}
.left{display:flex;flex-direction:column;gap:8px;min-width:0}
.stage{position:relative;background:#000;border:1px solid var(--line);border-radius:8px;overflow:hidden;display:flex;align-items:center;justify-content:center;min-height:360px}
#cam{width:100%;max-height:480px;object-fit:contain;display:block;cursor:zoom-in}
.missing{position:absolute;color:#f87171;font-size:16px;display:none}
.hud{position:absolute;top:8px;left:8px;background:rgba(0,0,0,.55);padding:4px 8px;border-radius:5px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;pointer-events:none;white-space:pre}
.transport{display:flex;align-items:center;gap:8px;flex-wrap:wrap;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 8px}
#scrub{flex:1;min-width:160px;accent-color:var(--accent)}
.chartsWrap{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:4px}
#charts{width:100%;height:430px;display:block}
.right{display:flex;flex-direction:column;gap:10px;min-width:0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px}
.card h3{margin:0 0 6px;font-size:13px;font-weight:600;color:var(--fg);display:flex;justify-content:space-between;align-items:center}
.mini{font-weight:400;font-size:12px}
.kv{display:grid;grid-template-columns:auto 1fr;column-gap:10px;row-gap:2px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
.kv .k{color:var(--muted)}
.kv .v{text-align:right;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#bev{width:100%;height:300px;display:block;background:#0b0f14;border-radius:6px}
.legend{display:flex;gap:12px;flex-wrap:wrap;color:var(--muted);font-size:11px;margin-top:4px}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:4px}
.muted{color:var(--muted)}
#selClip{max-width:330px}
</style>
</head>
<body>
<header>
  <span class="brand">Offset Clip Viewer</span>
  <label>数据 <select id="selVersion"></select></label>
  <label>类型
    <select id="selKind">
      <option value="recover">偏移 recover</option>
      <option value="cruise">正常 cruise</option>
      <option value="">全部</option>
    </select>
  </label>
  <label>速度 <select id="selSpeed"><option value="">全部</option></select></label>
  <label>Clip <select id="selClip"></select></label>
  <button id="btnPrev" title="上一个 (↑)">◀</button>
  <button id="btnNext" title="下一个 (↓)">▶</button>
  <span id="clipCounter" class="muted"></span>
</header>
<main>
  <section class="left">
    <div class="stage">
      <img id="cam" alt="">
      <div id="imgMissing" class="missing">无图 / 图片缺失</div>
      <div class="hud" id="hud"></div>
    </div>
    <div class="transport">
      <button id="btnPlay">▶ 播放</button>
      <button id="btnRestart" title="回到开头 (R)">↺</button>
      <label>倍速
        <select id="selRate">
          <option value="0.25">0.25x</option>
          <option value="0.5">0.5x</option>
          <option value="1" selected>1x</option>
          <option value="2">2x</option>
          <option value="4">4x</option>
        </select>
      </label>
      <input id="scrub" type="range" min="0" max="1000" value="0">
      <span id="timeLabel" class="muted">0.00 / 0.00 s</span>
      <label><input type="checkbox" id="chkLoop"> 循环</label>
    </div>
    <div class="chartsWrap">
      <canvas id="charts"></canvas>
    </div>
  </section>
  <aside class="right">
    <div class="card">
      <h3>Clip 信息</h3>
      <div id="clipMeta" class="kv"><span class="muted">加载中…</span></div>
    </div>
    <div class="card">
      <h3>当前帧</h3>
      <div id="frameInfo" class="kv"></div>
    </div>
    <div class="card">
      <h3>俯视轨迹 <label class="mini"><input type="checkbox" id="chkGt" checked> GT / 参考 waypoints</label></h3>
      <canvas id="bev"></canvas>
      <div class="legend">
        <span><i style="background:#58a6ff"></i>轨迹</span>
        <span><i style="background:#4ade80"></i>车辆</span>
        <span><i style="background:#fb923c"></i>wp_actual</span>
        <span><i style="background:#38bdf8"></i>wp_ref</span>
      </div>
    </div>
  </aside>
</main>
<script>
const $ = id => document.getElementById(id);
const state = {
  version: '', kind: 'recover', speed: '',
  clips: [], clipIdx: -1, clip: null,
  curT: 0, playing: false, rate: 1, loop: false,
  imgIdx: -1, lastImgUrl: '', telIdx: 0,
  clipCache: new Map(), lastTs: 0, frameSig: '',
};

function fmt(x, d = 2) {
  if (x === null || x === undefined || Number.isNaN(+x)) return '-';
  return (+x).toFixed(d);
}
function signed(x, d = 2) {
  if (x === null || x === undefined || Number.isNaN(+x)) return '-';
  return (+x >= 0 ? '+' : '') + (+x).toFixed(d);
}
function kvHtml(rows) {
  return rows.map(([k, v]) => `<span class="k">${k}</span><span class="v">${v}</span>`).join('');
}

async function init() {
  const q = new URLSearchParams(location.search);
  const res = await fetch('/api/versions').then(r => r.json());
  const vers = res.versions || [];
  const sel = $('selVersion');
  sel.innerHTML = '';
  for (const v of vers) {
    const o = document.createElement('option');
    o.value = v.version;
    const ds = v.dataset || {};
    o.textContent = `${v.version} · ${ds.total ?? '?'} 样本 · ${v.injections ?? '?'} 注入`;
    sel.appendChild(o);
  }
  if (!vers.length) {
    $('clipMeta').innerHTML = `<span class="muted">未找到任何含 frames.jsonl 的目录: ${res.root}</span>`;
    return;
  }
  const want = q.get('version');
  state.version = vers.some(v => v.version === want) ? want : vers[0].version;
  sel.value = state.version;
  const wantKind = q.get('kind');
  if (wantKind !== null) { state.kind = wantKind; $('selKind').value = state.kind; }
  if (q.get('speed')) state.speed = q.get('speed');

  sel.onchange = () => { state.version = sel.value; state.speed = ''; $('selSpeed').value = ''; loadClips(); };
  $('selKind').onchange = () => { state.kind = $('selKind').value; loadClips(); };
  $('selSpeed').onchange = () => { state.speed = $('selSpeed').value; loadClips(); };
  $('selClip').onchange = () => selectClip(+$('selClip').value);
  $('btnPrev').onclick = () => stepClip(-1);
  $('btnNext').onclick = () => stepClip(1);
  $('btnPlay').onclick = togglePlay;
  $('btnRestart').onclick = () => { if (!state.clip) return; pause(); state.curT = state.clip.meta.t0; render(); };
  $('selRate').onchange = () => state.rate = +$('selRate').value;
  $('scrub').addEventListener('input', () => {
    if (!state.clip) return;
    const m = state.clip.meta;
    state.curT = m.t0 + (+$('scrub').value / 1000) * (m.t1 - m.t0);
    render();
  });
  $('chkLoop').onchange = () => state.loop = $('chkLoop').checked;
  $('chkGt').onchange = () => render();
  $('cam').onclick = () => { const c = $('cam'); if (c.src) window.open(c.src, '_blank'); };
  window.addEventListener('resize', () => render());
  window.addEventListener('keydown', e => {
    if (e.target && ['SELECT', 'INPUT', 'TEXTAREA', 'BUTTON'].includes(e.target.tagName)) return;
    if (!state.clip) return;
    if (e.code === 'Space') { e.preventDefault(); togglePlay(); }
    else if (e.code === 'ArrowLeft') { e.preventDefault(); pause(); stepImg(-1); }
    else if (e.code === 'ArrowRight') { e.preventDefault(); pause(); stepImg(1); }
    else if (e.code === 'ArrowUp') { e.preventDefault(); e.target && e.target.blur && e.target.blur(); stepClip(-1); }
    else if (e.code === 'ArrowDown') { e.preventDefault(); stepClip(1); }
    else if (e.key === 'r' || e.key === 'R') { pause(); state.curT = state.clip.meta.t0; render(); }
  });
  document.querySelectorAll('button').forEach(b => b.addEventListener('click', () => b.blur()));
  await loadClips(q.get('id'));
  requestAnimationFrame(tick);
}

function clipLabel(c) {
  const dur = (c.t1 - c.t0).toFixed(1);
  if (c.kind === 'recover') {
    return `#${c.inj_id} ${c.speed_tag} · ${dur}s · ${c.n_img}图 · lat0 ${signed(c.lat0, 1)}m ${signed(c.head0, 1)}°`;
  }
  const blk = c.id.split('_b')[1];
  return `${c.speed_tag} b${blk} · ${dur}s · ${c.n_img}图`;
}

async function loadClips(keepId) {
  $('clipMeta').innerHTML = '<span class="muted">加载数据中…</span>';
  const qs = new URLSearchParams({ version: state.version });
  if (state.kind) qs.set('kind', state.kind);
  if (state.speed) qs.set('speed', state.speed);
  const res = await fetch('/api/clips?' + qs).then(r => r.json());
  if (res.error) {
    state.clips = []; state.clip = null;
    $('clipMeta').innerHTML = `<span class="muted">${res.error}</span>`;
    return;
  }
  state.clips = res.clips || [];
  const sp = $('selSpeed');
  const cur = state.speed || '';
  sp.innerHTML = '<option value="">全部</option>';
  for (const s of (res.speeds || [])) {
    const o = document.createElement('option');
    o.value = s; o.textContent = s;
    sp.appendChild(o);
  }
  if ([...sp.options].some(o => o.value === cur)) sp.value = cur;
  else { state.speed = ''; sp.value = ''; }
  const sc = $('selClip');
  sc.innerHTML = '';
  state.clips.forEach((c, i) => {
    const o = document.createElement('option');
    o.value = i;
    o.textContent = clipLabel(c);
    sc.appendChild(o);
  });
  if (!state.clips.length) {
    state.clip = null; state.clipIdx = -1;
    $('clipCounter').textContent = '0 / 0';
    $('clipMeta').innerHTML = '<span class="muted">当前筛选下无 clip</span>';
    $('frameInfo').innerHTML = '';
    $('cam').removeAttribute('src');
    return;
  }
  let idx = 0;
  if (keepId) {
    const k = state.clips.findIndex(c => c.id === keepId);
    if (k >= 0) idx = k;
  }
  await selectClip(idx);
}

async function selectClip(idx) {
  if (!state.clips.length) return;
  idx = Math.max(0, Math.min(state.clips.length - 1, idx));
  state.clipIdx = idx;
  $('selClip').value = idx;
  $('clipCounter').textContent = `${idx + 1} / ${state.clips.length}`;
  const summary = state.clips[idx];
  const key = state.version + ':' + summary.id;
  let payload = state.clipCache.get(key);
  if (!payload) {
    payload = await fetch('/api/clip?' + new URLSearchParams({ version: state.version, id: summary.id })).then(r => r.json());
    if (payload.error) { $('clipMeta').innerHTML = `<span class="muted">${payload.error}</span>`; return; }
    state.clipCache.set(key, payload);
  }
  state.clip = payload;
  state.curT = payload.meta.t0;
  state.telIdx = 0;
  state.imgIdx = -1;
  state.lastImgUrl = '';
  state.frameSig = '';
  $('cam').removeAttribute('src');
  pause();
  fillClipMeta();
  updateUrl();
  render();
}

function fillClipMeta() {
  const c = state.clip.meta;
  $('clipMeta').innerHTML = kvHtml([
    ['clip', c.id],
    ['kind', c.kind],
    ['injection', c.inj_id >= 0 ? `#${c.inj_id}` : '-'],
    ['speed', `${c.speed_tag} (${fmt(c.speed, 0)} km/h)`],
    ['window', `${fmt(c.t0, 2)} → ${fmt(c.t1, 2)} s (${fmt(c.t1 - c.t0, 2)} s)`],
    ['frames', `${c.n_img} 图 / ${c.n_tel} 遥测`],
    ['split', c.split === null || c.split === undefined ? '-' : c.split],
    ['lat0 / max', c.lat0 === null ? '-' : `${signed(c.lat0, 2)} / ${fmt(c.max_abs_lat, 2)} m`],
    ['head0 / max', c.head0 === null ? '-' : `${signed(c.head0, 1)} / ${fmt(c.max_abs_head, 1)} °`],
  ]);
}

function updateUrl() {
  const p = new URLSearchParams();
  p.set('version', state.version);
  if (state.kind) p.set('kind', state.kind);
  if (state.speed) p.set('speed', state.speed);
  if (state.clips[state.clipIdx]) p.set('id', state.clips[state.clipIdx].id);
  history.replaceState(null, '', '?' + p.toString());
}

function stepClip(d) {
  if (!state.clips.length) return;
  const n = state.clipIdx + d;
  if (n < 0 || n >= state.clips.length) return;
  selectClip(n);
}

function stepImg(d) {
  const clip = state.clip;
  if (!clip || !clip.images.length) return;
  const imgs = clip.images;
  const cur = state.imgIdx >= 0 ? state.imgIdx : 0;
  const n = Math.max(0, Math.min(imgs.length - 1, cur + d));
  state.curT = imgs[n].t;
  render();
}

function togglePlay() {
  if (!state.clip) return;
  if (state.playing) { pause(); return; }
  const m = state.clip.meta;
  if (state.curT >= m.t1 - 1e-6) state.curT = m.t0;
  state.playing = true;
  state.lastTs = performance.now();
  $('btnPlay').textContent = '⏸ 暂停';
  $('btnPlay').classList.add('primary');
}
function pause() {
  state.playing = false;
  $('btnPlay').textContent = '▶ 播放';
  $('btnPlay').classList.remove('primary');
}

function tick(ts) {
  if (state.playing && state.clip) {
    const dt = Math.min(0.1, (ts - state.lastTs) / 1000);
    const m = state.clip.meta;
    state.curT += dt * state.rate;
    if (state.curT >= m.t1) {
      if (state.loop) state.curT = m.t0;
      else { state.curT = m.t1; pause(); }
    }
    render();
  }
  state.lastTs = ts;
  requestAnimationFrame(tick);
}

function render() {
  const clip = state.clip;
  if (!clip) return;
  const m = clip.meta, tel = clip.tel, imgs = clip.images;
  const t0 = m.t0, t1 = m.t1;
  const span = Math.max(1e-6, t1 - t0);
  state.curT = Math.max(t0, Math.min(t1, state.curT));

  let ti = Math.min(state.telIdx, tel.t.length - 1);
  while (ti < tel.t.length - 1 && tel.t[ti + 1] <= state.curT) ti++;
  while (ti > 0 && tel.t[ti] > state.curT) ti--;
  state.telIdx = ti;

  let ii = -1;
  for (let k = 0; k < imgs.length; k++) {
    if (imgs[k].t <= state.curT + 1e-6) ii = k; else break;
  }
  if (ii < 0) ii = 0;
  state.imgIdx = ii;
  const entry = imgs[ii];
  const url = `/img/${encodeURIComponent(state.version)}/${entry.url}`;
  if (url !== state.lastImgUrl) {
    state.lastImgUrl = url;
    const cam = $('cam');
    cam.onerror = () => { $('imgMissing').style.display = 'block'; };
    cam.onload = () => { $('imgMissing').style.display = 'none'; };
    cam.src = url;
  }

  const frac = (state.curT - t0) / span;
  $('scrub').value = Math.round(frac * 1000);
  $('timeLabel').textContent = `${(state.curT - t0).toFixed(2)} / ${span.toFixed(2)} s  (t=${state.curT.toFixed(2)})`;
  $('hud').textContent = `t=${state.curT.toFixed(2)}s  v=${fmt(tel.speed[ti], 1)} km/h  lat=${signed(tel.lat[ti], 2)}m  ψ=${signed(tel.head[ti], 1)}°`;

  const sig = `${ti}|${ii}`;
  if (sig !== state.frameSig) {
    state.frameSig = sig;
    const sp = entry.split === null || entry.split === undefined ? '-' : (entry.split ? 'val' : 'train');
    $('frameInfo').innerHTML = kvHtml([
      ['t', `${fmt(tel.t[ti], 2)} s`],
      ['frame_id', tel.frame_id[ti]],
      ['speed', `${fmt(tel.speed[ti], 1)} / ${fmt(tel.target[ti], 0)} km/h`],
      ['lat_err', `${signed(tel.lat[ti], 2)} m`],
      ['heading_err', `${signed(tel.head[ti], 2)} °`],
      ['steer', fmt(tel.steer[ti], 3)],
      ['throttle', fmt(tel.throttle[ti], 2)],
      ['img t', `${fmt(entry.t, 2)} s`],
      ['img split', sp],
      ['img', entry.url.split('/').slice(-1)[0]],
    ]);
  }
  drawCharts(clip, ti);
  drawBev(clip, ti, entry);
}

function setupCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (!w || !h) return null;
  const W = Math.round(w * dpr), H = Math.round(h * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawCharts(clip, ti) {
  const sc = setupCanvas($('charts'));
  if (!sc) return;
  const { ctx, w, h } = sc;
  ctx.clearRect(0, 0, w, h);
  const tel = clip.tel, t0 = clip.meta.t0, t1 = clip.meta.t1;
  const span = Math.max(1e-6, t1 - t0);
  const panels = [
    { title: 'speed (km/h)', series: [
      { y: tel.speed, color: '#4ade80', label: 'speed' },
      { y: tel.target, color: '#94a3b8', label: 'target', dash: [4, 3] }] },
    { title: 'lat_err (m)', series: [{ y: tel.lat, color: '#f59e0b', label: 'lat_err' }], zero: true },
    { title: 'heading_err (deg)', series: [{ y: tel.head, color: '#a78bfa', label: 'heading_err' }], zero: true },
    { title: 'steer / throttle', series: [
      { y: tel.steer, color: '#38bdf8', label: 'steer' },
      { y: tel.throttle, color: '#fb7185', label: 'throttle' }], zero: true },
  ];
  const padL = 46, padR = 10, padT = 2, padB = 18, gap = 10;
  const ph = (h - padT - padB - gap * (panels.length - 1)) / panels.length;
  const xOf = t => padL + (t - t0) / span * (w - padL - padR);
  panels.forEach((pn, pi) => {
    const y0 = padT + pi * (ph + gap);
    const yTop = y0 + 14, yBot = y0 + ph;
    let mn = Infinity, mx = -Infinity;
    for (const s of pn.series) for (const v of s.y) { if (v < mn) mn = v; if (v > mx) mx = v; }
    if (pn.zero) { mn = Math.min(mn, 0); mx = Math.max(mx, 0); }
    if (mx - mn < 1e-6) { mx += 1; mn -= 1; }
    const pad = (mx - mn) * 0.12; mn -= pad; mx += pad;
    const yOf = v => yBot - (v - mn) / (mx - mn) * (yBot - yTop);
    ctx.font = '11px ui-monospace, Menlo, Consolas, monospace';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#9aa4b2';
    ctx.fillText(pn.title, padL, y0);
    let lx = padL + ctx.measureText(pn.title).width + 12;
    for (const s of pn.series) {
      ctx.fillStyle = s.color;
      ctx.fillRect(lx, y0 + 5, 10, 2);
      ctx.fillStyle = '#7d8794';
      ctx.fillText(s.label, lx + 13, y0);
      lx += 13 + ctx.measureText(s.label).width + 10;
    }
    ctx.strokeStyle = '#1f2733';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#6e7a89';
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (let g = 0; g <= 2; g++) {
      const v = mn + (mx - mn) * g / 2;
      const yy = yOf(v);
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.fillText(fmt(v, Math.abs(mx - mn) >= 10 ? 0 : 2), padL - 4, yy);
    }
    ctx.textAlign = 'left';
    if (mn < 0 && mx > 0) {
      ctx.strokeStyle = '#2c3745';
      ctx.beginPath(); ctx.moveTo(padL, yOf(0)); ctx.lineTo(w - padR, yOf(0)); ctx.stroke();
    }
    for (const s of pn.series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.setLineDash(s.dash || []);
      ctx.beginPath();
      for (let i = 0; i < tel.t.length; i++) {
        const x = xOf(tel.t[i]), y = yOf(s.y[i]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      const cx = xOf(tel.t[ti]), cy = yOf(s.y[ti]);
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(cx, cy, 2.6, 0, Math.PI * 2); ctx.fill();
    }
    const cx = xOf(tel.t[ti]);
    ctx.strokeStyle = 'rgba(230,237,243,0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cx, yTop); ctx.lineTo(cx, yBot); ctx.stroke();
    if (pi === panels.length - 1) {
      ctx.fillStyle = '#6e7a89';
      ctx.textBaseline = 'top';
      const ticks = 5;
      for (let k = 0; k < ticks; k++) {
        const tt = t0 + span * k / (ticks - 1);
        const x = xOf(tt);
        ctx.textAlign = k === 0 ? 'left' : (k === ticks - 1 ? 'right' : 'center');
        ctx.fillText(`t=${tt.toFixed(1)}s`, x, yBot + 3);
      }
      ctx.textAlign = 'left';
    }
  });
}

function drawBev(clip, ti, entry) {
  const sc = setupCanvas($('bev'));
  if (!sc) return;
  const { ctx, w, h } = sc;
  ctx.clearRect(0, 0, w, h);
  const tel = clip.tel;
  const showGt = $('chkGt').checked;
  const pts = [];
  for (let i = 0; i < tel.x.length; i++) pts.push([tel.x[i], tel.y[i]]);
  if (showGt && entry) {
    if (entry.wp_actual) for (const p of entry.wp_actual) pts.push(p);
    if (entry.wp_ref) for (const p of entry.wp_ref) pts.push(p);
  }
  if (!pts.length) return;
  let mnx = Infinity, mxx = -Infinity, mny = Infinity, mxy = -Infinity;
  for (const [x, y] of pts) {
    if (x < mnx) mnx = x; if (x > mxx) mxx = x;
    if (y < mny) mny = y; if (y > mxy) mxy = y;
  }
  const spanX = Math.max(4, mxx - mnx), spanY = Math.max(4, mxy - mny);
  const pad = 16;
  const s = Math.min((w - 2 * pad) / spanX, (h - 2 * pad) / spanY);
  const cxw = (mnx + mxx) / 2, cyw = (mny + mxy) / 2;
  const toPx = (x, y) => [w / 2 + (x - cxw) * s, h / 2 - (y - cyw) * s];

  ctx.strokeStyle = '#131a23';
  ctx.lineWidth = 1;
  const grid = 10;
  const x0g = Math.floor((cxw - w / 2 / s) / grid) * grid;
  const x1g = Math.ceil((cxw + w / 2 / s) / grid) * grid;
  const y0g = Math.floor((cyw - h / 2 / s) / grid) * grid;
  const y1g = Math.ceil((cyw + h / 2 / s) / grid) * grid;
  for (let gx = x0g; gx <= x1g; gx += grid) {
    const px = toPx(gx, 0)[0];
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
  }
  for (let gy = y0g; gy <= y1g; gy += grid) {
    const py = toPx(0, gy)[1];
    ctx.beginPath(); ctx.moveTo(0, py); ctx.lineTo(w, py); ctx.stroke();
  }

  ctx.strokeStyle = 'rgba(88,166,255,0.75)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < tel.x.length; i++) {
    const [px, py] = toPx(tel.x[i], tel.y[i]);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke();
  const [sx, sy] = toPx(tel.x[0], tel.y[0]);
  ctx.fillStyle = '#64748b';
  ctx.beginPath(); ctx.arc(sx, sy, 2.5, 0, Math.PI * 2); ctx.fill();

  if (showGt && entry) {
    const drawWp = (wp, color, dash) => {
      if (!wp || !wp.length) return;
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 1.5;
      ctx.setLineDash(dash || []);
      ctx.beginPath();
      for (let i = 0; i < wp.length; i++) {
        const [px, py] = toPx(wp[i][0], wp[i][1]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.setLineDash([]);
      for (const p of wp) {
        const [px, py] = toPx(p[0], p[1]);
        ctx.beginPath(); ctx.arc(px, py, 2, 0, Math.PI * 2); ctx.fill();
      }
    };
    drawWp(entry.wp_ref, 'rgba(56,189,248,0.9)', [4, 3]);
    drawWp(entry.wp_actual, 'rgba(251,146,60,1)');
  }

  const ex = tel.x[ti], ey = tel.y[ti], eh = tel.heading[ti];
  const c = Math.cos(eh), sn = Math.sin(eh);
  const carPts = [[2.2, 0], [-1.8, 0.9], [-1.8, -0.9]];
  ctx.fillStyle = '#4ade80';
  ctx.beginPath();
  carPts.forEach(([fx, fy], k) => {
    const wx = ex + c * fx - sn * fy, wy = ey + sn * fx + c * fy;
    const [px, py] = toPx(wx, wy);
    if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.closePath(); ctx.fill();

  const barPx = 10 * s;
  if (barPx < w * 0.5) {
    ctx.strokeStyle = '#9aa4b2'; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(10, h - 12); ctx.lineTo(10 + barPx, h - 12); ctx.stroke();
    ctx.fillStyle = '#9aa4b2'; ctx.font = '11px ui-monospace, monospace';
    ctx.textBaseline = 'bottom';
    ctx.fillText('10 m', 10, h - 15);
  }
}

init();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="偏移回线 clip 回放器 (Flask)")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="record_offset 根目录")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5001)
    args = ap.parse_args()
    ROOT = Path(args.root).resolve()
    print(f"[clip_viewer] root = {ROOT}")
    vers = _versions()
    if vers:
        for v in vers:
            ds = v.get("dataset") or {}
            print(f"[clip_viewer]   {v['version']}: 样本 {ds.get('total', '?')}, "
                  f"注入 {v.get('injections', '?')}, 图 {v.get('images_written', '?')}, "
                  f"speeds {v.get('speeds')}")
    else:
        print("[clip_viewer] 未发现含 frames.jsonl 的数据版本")
    print(f"[clip_viewer] 打开 http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
