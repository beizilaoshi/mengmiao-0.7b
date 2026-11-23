"""训练实时监控面板（本地网页，无第三方依赖）。

用法:
    python -m mengmiao.monitor                 # 默认监控 runs/pretrain，端口 8765
    python -m mengmiao.monitor --run-dir runs/sft --port 8766
    .\run.ps1 monitor                          # 同上，并自动打开浏览器

页面按钮:
    暂停训练  -> 在工作区根目录创建 PAUSE 文件，训练在下个保存点存盘退出
    继续训练  -> 删除 PAUSE 并（如果训练已退出）用 --resume 重新拉起
    停止监控  -> 关闭这个监控服务（训练不受影响）
"""
import argparse
import glob
import json
import os
import socket
import subprocess
import sys
import threading
from urllib.parse import unquote_plus
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAUSE_FILE = os.path.join(ROOT, "PAUSE")

_training_proc = {"p": None}


def _read_json(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def _read_metrics(run_dir, max_lines=40000):
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return [], 0.0
    lines = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    lines.append(line)
    except OSError:
        return [], 0.0
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    mtime = os.path.getmtime(path)
    return rows, mtime


def _training_alive(metrics_mtime, rows):
    if rows:
        last = rows[-1]
        if last.get("kind") == "status" and last.get("status") in ("paused", "done"):
            return False
    return (time.time() - metrics_mtime) < 120


def collect_stats(run_dir):
    run_dir = run_dir or "runs/pretrain"
    abs_run = os.path.join(ROOT, run_dir) if not os.path.isabs(run_dir) else run_dir
    args = _read_json(os.path.join(abs_run, "args.json"), {}) or {}
    rows, mtime = _read_metrics(abs_run)

    meta = {}
    for name in ("train.meta.json",):
        data_path = args.get("data") or "data/pretrain/train.bin"
        meta_path = os.path.join(ROOT, os.path.splitext(data_path)[0] + ".meta.json")
        meta = _read_json(meta_path, {}) or {}

    logs = [r for r in rows if r.get("kind") == "log"]
    evals = [r for r in rows if r.get("kind") == "eval"]
    starts = [r for r in rows if r.get("kind") == "start"]
    status = [r for r in rows if r.get("kind") == "status"]

    max_steps = args.get("max_steps") or (starts[-1].get("max_steps") if starts else None)
    tokens_per_step = args.get("batch_size", 6) * (args.get("ctx") or 1024) * args.get("grad_accum", 16)
    if starts:
        tokens_per_step = starts[-1].get("tokens_per_step", tokens_per_step)

    last_log = logs[-1] if logs else None
    last_eval = evals[-1] if evals else None
    step = (last_log or last_eval or (status[-1] if status else {}) or {}).get("step") or 0

    # 平均每步耗时（最近 20 条 log 的 elapsed 之和 / 步数差）
    step_time = None
    if len(logs) >= 2:
        recent = logs[-20:]
        dsteps = recent[-1]["step"] - recent[0]["step"]
        dt = sum(r.get("elapsed", 0) for r in recent[1:])
        if dsteps > 0 and dt > 0:
            step_time = dt / dsteps

    alive = _training_alive(mtime, rows)
    if os.path.exists(PAUSE_FILE):
        state = "pausing"
    elif alive:
        state = "running"
    elif status and status[-1].get("status") == "done":
        state = "done"
    elif step > 0:
        state = "paused"
    else:
        state = "idle"

    eta = None
    if step_time and max_steps:
        eta = max(0, max_steps - step) * step_time

    # 下采样给图表
    def sample(items, key, limit=700):
        if len(items) <= limit:
            return items
        stride = len(items) / float(limit)
        return [items[int(i * stride)] for i in range(limit)]

    return {
        "run_dir": run_dir,
        "job": args.get("job", "train"),
        "state": state,
        "step": step,
        "max_steps": max_steps,
        "pct": (step / max_steps * 100) if max_steps else 0,
        "loss": last_log.get("loss") if last_log else None,
        "lr": last_log.get("lr") if last_log else None,
        "tok_s": last_log.get("tok_s") if last_log else None,
        "val_loss": last_eval.get("val_loss") if last_eval else None,
        "ppl": last_eval.get("ppl") if last_eval else None,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": step * tokens_per_step,
        "data_tokens": meta.get("tokens") or (starts[-1].get("data_tokens") if starts else None),
        "params": starts[-1].get("params") if starts else None,
        "step_time": step_time,
        "eta": eta,
        "updated": mtime,
        "paused": os.path.exists(PAUSE_FILE),
        "chart": {
            "loss": [{"s": r["step"], "v": r["loss"]} for r in sample(logs, "loss")],
            "evals": [{"s": r["step"], "v": r["val_loss"]} for r in sample(evals, "val_loss")],
        },
        "evals": [{"s": r["step"], "v": r["val_loss"], "p": r.get("ppl")} for r in evals[-12:]][::-1],
        "checkpoints": sorted(
            [(os.path.basename(p), round(os.path.getsize(p) / 1e6, 1), os.path.getmtime(p))
             for p in glob.glob(os.path.join(abs_run, "*.pt"))],
            key=lambda x: x[2], reverse=True),
    }


def list_runs():
    """runs/ 下所有训练目录，新的在前。"""
    base = os.path.join(ROOT, "runs")
    out = []
    for p in glob.glob(os.path.join(base, "*")):
        if not os.path.isdir(p):
            continue
        if os.path.exists(os.path.join(p, "args.json")) or os.path.exists(os.path.join(p, "metrics.jsonl")):
            args = _read_json(os.path.join(p, "args.json"), {}) or {}
            m = os.path.getmtime(os.path.join(p, "metrics.jsonl")) if os.path.exists(
                os.path.join(p, "metrics.jsonl")) else os.path.getmtime(p)
            out.append({"dir": os.path.relpath(p, ROOT).replace("\\", "/"),
                        "job": args.get("job", "train"), "mtime": m})
    out.sort(key=lambda x: x["mtime"], reverse=True)
    return out


def _training_cmd(run_dir):
    """从 args.json 还原训练命令（所有参数都要带回来，否则恢复出来的跑法是错的）。"""
    args = _read_json(os.path.join(ROOT, run_dir, "args.json"), {}) or {}

    def _opt(flag, key, default=None):
        v = args.get(key)
        if v is None:
            v = args.get(key.replace("_", "-"))
        if v is None:
            return ([] if default is None else [flag, str(default)])
        return [flag, str(v)]

    bools = []
    for flag, key in (("--compile", "compile"), ("--opt8bit", "opt8bit"),
                      ("--grad-ckpt", "grad_ckpt"), ("--bf16-params", "bf16_params")):
        if args.get(key):
            bools.append(flag)

    if args.get("job") == "sft":
        cmd = [
            sys.executable, "-m", "mengmiao.sft",
            *_opt("--preset", "preset", "mengmiao-100m"),
            "--init", args.get("init") or "runs/pretrain/best.pt",
            *_opt("--persona-data", "persona_data", "data/persona/train.jsonl"),
            *_opt("--persona-valid", "persona_valid", "data/persona/valid.jsonl"),
            *_opt("--persona-repeat", "persona_repeat", 1),
            *_opt("--lccc-dialogs", "lccc_dialogs", 0),
            "--out-dir", run_dir,
            *_opt("--epochs", "epochs", 1.0),
            *_opt("--lr", "lr", 3e-5),
            *_opt("--min-lr", "min_lr"),
            *_opt("--batch-size", "batch_size", 8),
            *_opt("--max-len", "max_len"),
            *_opt("--eval-every", "eval_every"),
            *_opt("--save-every", "save_every"),
            *bools,
        ]
        last = os.path.join(ROOT, run_dir, "last.pt")
        if os.path.exists(last):
            cmd += ["--resume", last]
        return cmd

    cmd = [
        sys.executable, "-m", "mengmiao.train",
        *_opt("--preset", "preset", "mengmiao-100m"),
        *_opt("--data", "data", "data/pretrain/train.bin"),
        *_opt("--val-data", "val_data", "data/pretrain/valid.bin"),
        "--out-dir", run_dir,
        *_opt("--batch-size", "batch_size", 6),
        *_opt("--grad-accum", "grad_accum", 16),
        *_opt("--max-steps", "max_steps", 10000),
        *_opt("--log-every", "log_every", 20),
        *_opt("--eval-every", "eval_every", 200),
        *_opt("--save-every", "save_every", 400),
        *_opt("--ctx", "ctx"),
        *_opt("--slice-len", "slice_len"),
        *_opt("--lr", "lr"),
        *_opt("--min-lr", "min_lr"),
        *_opt("--warmup", "warmup"),
        *_opt("--grad-clip", "grad_clip"),
        *bools,
    ]
    last = os.path.join(ROOT, run_dir, "last.pt")
    if os.path.exists(last):
        cmd += ["--resume", last]
    return cmd


HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>筑梦喵 · 训练监控</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0d1117;--card:#161b22;--line:#262c36;--txt:#e6edf3;--dim:#8b949e;
--acc:#7ee787;--acc2:#79c0ff;--warn:#f0883e;--err:#ff7b72}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--txt);
font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif;padding:22px 26px}
h1{font-size:19px;margin:0 0 4px;font-weight:600}
.sub{color:var(--dim);font-size:12.5px;margin-bottom:18px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card .k{color:var(--dim);font-size:11.5px;letter-spacing:.4px;margin-bottom:6px}
.card .v{font-size:21px;font-weight:600;font-variant-numeric:tabular-nums}
.card .v small{font-size:12px;color:var(--dim);font-weight:400}
.pill{display:inline-block;padding:3px 10px;border-radius:99px;font-size:12px;font-weight:600}
.running{background:#12351d;color:var(--acc)}.pausing{background:#3a2a12;color:var(--warn)}
.paused{background:#2b2410;color:var(--warn)}.done{background:#12303a;color:var(--acc2)}
.idle{background:#22262c;color:var(--dim)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.row{display:grid;grid-template-columns:1.6fr 1fr;gap:16px}
@media(max-width:900px){.row{grid-template-columns:1fr}}
canvas{width:100%;height:260px;display:block}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{text-align:right;padding:5px 6px;border-bottom:1px solid var(--line);
font-variant-numeric:tabular-nums}
th:first-child,td:first-child{text-align:left}
th{color:var(--dim);font-weight:500}
.bar{height:7px;border-radius:99px;background:#21262d;overflow:hidden;margin:14px 0 18px}
.bar>i{display:block;height:100%;background:linear-gradient(90deg,#238636,#7ee787);
width:0;transition:width .6s ease}
.btns{display:flex;gap:10px;flex-wrap:wrap;margin:4px 0 16px}
button{cursor:pointer;border:1px solid var(--line);background:#21262d;color:var(--txt);
padding:8px 16px;border-radius:8px;font-size:13px;font-family:inherit}
button:hover{background:#30363d}
button.primary{border-color:#2ea043;background:#1f6f34}
button.danger{border-color:#b62324;background:#3d1718}
button:disabled{opacity:.4;cursor:not-allowed}
.legend{font-size:11.5px;color:var(--dim);margin-top:8px}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}
</style></head>
<body>
<h1>筑梦喵 · 训练实时监控 <span id="pill" class="pill idle">连接中</span></h1>
<div class="sub" id="sub">—</div>
<div style="margin:-10px 0 14px">
  <select id="runsel" style="background:#161b22;color:#e6edf3;border:1px solid #262c36;
    border-radius:8px;padding:7px 10px;font-size:13px;font-family:inherit;min-width:260px">
    <option>加载训练记录…</option>
  </select>
</div>

<div class="bar"><i id="bar"></i></div>

<div class="grid">
  <div class="card"><div class="k">当前步数</div><div class="v" id="step">—</div></div>
  <div class="card"><div class="k">训练损失</div><div class="v" id="loss">—</div></div>
  <div class="card"><div class="k">验证损失 / PPL</div><div class="v" id="val">—</div></div>
  <div class="card"><div class="k">学习率</div><div class="v" id="lr">—</div></div>
  <div class="card"><div class="k">吞吐</div><div class="v" id="toks">—</div></div>
  <div class="card"><div class="k">已训练 token</div><div class="v" id="seen">—</div></div>
  <div class="card"><div class="k">预计剩余</div><div class="v" id="eta">—</div></div>
</div>

<div class="btns">
  <button class="primary" id="bpause" onclick="act('pause')">暂停训练</button>
  <button id="bresume" onclick="act('resume')">继续训练</button>
  <button class="danger" onclick="act('quit')">停止监控</button>
</div>

<div class="row">
  <div class="panel">
    <div style="font-size:13px;margin-bottom:8px">损失曲线</div>
    <canvas id="chart"></canvas>
    <div class="legend"><span class="dot" style="background:#7ee787"></span>训练损失
      <span class="dot" style="background:#79c0ff;margin-left:14px"></span>验证损失</div>
  </div>
  <div class="panel">
    <div style="font-size:13px;margin-bottom:8px">验证记录（新→旧）</div>
    <table><thead><tr><th>step</th><th>val loss</th><th>ppl</th></tr></thead>
    <tbody id="evals"><tr><td colspan="3" style="color:#8b949e">暂无</td></tr></tbody></table>
    <div style="font-size:13px;margin:16px 0 8px">检查点</div>
    <table><thead><tr><th>文件</th><th>MB</th></tr></thead>
    <tbody id="ckpts"><tr><td colspan="2" style="color:#8b949e">暂无</td></tr></tbody></table>
  </div>
</div>
<div class="legend" style="margin-top:16px;color:#30363d">build v3 · 自动跟随最新训练 run</div>

<script>
const $ = id => document.getElementById(id);
const fmt = (n,d=2) => n==null ? '—' : Number(n).toFixed(d);
const fmtK = n => n==null ? '—' : (n>=1e9 ? (n/1e9).toFixed(2)+'B'
  : n>=1e6 ? (n/1e6).toFixed(1)+'M' : n>=1e3 ? (n/1e3).toFixed(1)+'K' : String(n));
const fmtDur = s => {
  if (s==null) return '—';
  s = Math.max(0, Math.round(s));
  const h = Math.floor(s/3600), m = Math.floor(s%3600/60);
  if (h>0) return h+'h'+String(m).padStart(2,'0')+'m';
  if (m>0) return m+'m'+String(s%60).padStart(2,'0')+'s';
  return s+'s';
};
const NAMES = {running:'训练中',pausing:'正在暂停…',paused:'已暂停',done:'已完成',idle:'未开始'};
let lastChart = null;

async function act(what){
  if (what==='quit'){
    if (!confirm('停止监控服务？训练不会受影响。')) return;
    await fetch('/api/quit',{method:'POST'}); document.body.innerHTML =
      '<div style="padding:60px;text-align:center;color:#8b949e;font-size:15px">'+
      '监控已停止，可以关闭这个窗口了。</div>';
    return;
  }
  const r = await fetch('/api/'+what+(curRun?'?run='+encodeURIComponent(curRun):''),{method:'POST'});
  const j = await r.json().catch(()=>({}));
  poll();
}

function draw(chart){
  const c = $('chart'), dpr = window.devicePixelRatio||1;
  const W = c.clientWidth, H = c.clientHeight;
  if (W<=0) return;
  c.width = W*dpr; c.height = H*dpr;
  const g = c.getContext('2d'); g.scale(dpr,dpr);
  g.clearRect(0,0,W,H);
  const padL=42,padR=12,padT=12,padB=22;
  const iw = W-padL-padR, ih = H-padT-padB;
  const pts = (chart.loss||[]).concat(chart.evals||[]);
  if (!pts.length){ g.fillStyle='#8b949e'; g.font='13px sans-serif';
    g.fillText('等待第一条日志…', padL, H/2); return; }
  const xs = pts.map(p=>p.s), ys = pts.map(p=>p.v);
  let x0=Math.min(...xs), x1=Math.max(...xs);
  if (x1===x0) x1 = x0+1;
  let y0=Math.min(...ys), y1=Math.max(...ys);
  const pad = (y1-y0)*0.12 || 0.5; y0-=pad; y1+=pad;
  const X = s => padL + (s-x0)/(x1-x0)*iw;
  const Y = v => padT + (1-(v-y0)/(y1-y0))*ih;

  g.strokeStyle='#21262d'; g.lineWidth=1; g.font='11px sans-serif'; g.fillStyle='#8b949e';
  for (let i=0;i<=4;i++){
    const y = padT + ih*i/4, v = y1-(y1-y0)*i/4;
    g.beginPath(); g.moveTo(padL,y); g.lineTo(W-padR,y); g.stroke();
    g.fillText(v.toFixed(2), 4, y+4);
  }
  const ticks = 5;
  for (let i=0;i<=ticks;i++){
    const s = x0+(x1-x0)*i/ticks;
    g.fillText(fmtK(s), X(s)-11, H-6);
  }

  const line = (arr,color,w) => {
    if (arr.length<2) return;
    g.strokeStyle=color; g.lineWidth=w; g.beginPath();
    arr.forEach((p,i)=> i ? g.lineTo(X(p.s),Y(p.v)) : g.moveTo(X(p.s),Y(p.v)));
    g.stroke();
  };
  line(chart.loss||[], '#7ee787', 1.6);
  line(chart.evals||[], '#79c0ff', 1.6);
  (chart.evals||[]).forEach(p=>{
    g.fillStyle='#79c0ff'; g.beginPath(); g.arc(X(p.s),Y(p.v),2.6,0,7); g.fill();
  });
}

async function poll(){
  let s;
  const q = curRun ? ('?run='+encodeURIComponent(curRun)) : '';
  try { s = await (await fetch('/api/stats'+q)).json(); }
  catch(e){ $('pill').className='pill idle'; $('pill').textContent='监控已停止'; return; }
  $('pill').className = 'pill '+s.state;
  $('pill').textContent = NAMES[s.state]||s.state;
  $('sub').textContent = s.run_dir + '  ·  ' + (s.job==='sft'?'人设微调':'预训练') +
    '  ·  更新于 ' + (s.updated ? new Date(s.updated*1000).toLocaleTimeString() : '—');
  $('step').innerHTML = fmtK(s.step)+' <small>/ '+(s.max_steps??'—')+' ('+fmt(s.pct,1)+'%)</small>';
  $('bar').style.width = Math.min(100,s.pct||0)+'%';
  $('loss').textContent = fmt(s.loss,4);
  $('val').innerHTML = s.val_loss==null ? '—' :
    fmt(s.val_loss,4)+' <small>ppl '+fmt(s.ppl,1)+'</small>';
  $('lr').textContent = s.lr==null ? '—' : Number(s.lr).toExponential(2);
  $('toks').innerHTML = s.tok_s==null ? '—' : fmtK(s.tok_s)+' <small>tok/s</small>';
  $('seen').innerHTML = fmtK(s.tokens_seen)+' <small>/ '+fmtK(s.data_tokens)+'</small>';
  $('eta').textContent = fmtDur(s.eta);
  $('bpause').disabled = (s.state!=='running');
  $('bresume').disabled = (s.state==='running');
  const eb = $('evals');
  eb.innerHTML = (s.evals&&s.evals.length) ? s.evals.map(e=>
    '<tr><td>'+e.s+'</td><td>'+fmt(e.v,4)+'</td><td>'+fmt(e.p,1)+'</td></tr>').join('')
    : '<tr><td colspan="3" style="color:#8b949e">暂无</td></tr>';
  const cb = $('ckpts');
  cb.innerHTML = (s.checkpoints&&s.checkpoints.length) ? s.checkpoints.map(c=>
    '<tr><td>'+c[0]+'</td><td>'+c[1]+'</td></tr>').join('')
    : '<tr><td colspan="2" style="color:#8b949e">暂无</td></tr>';
  draw(s.chart||{});
}

let curRun = null;
let pinned = false;      // 用户手动选过训练记录就不再自动跟随
let runKey = '';         // 上次渲染的下拉列表指纹
let ticks = 0;

poll();
setInterval(poll, 1500);

// 训练记录切换：新任务自动跳到最新一条，用户选过就固定
async function loadRuns(){
  try {
    const runs = await (await fetch('/api/runs')).json();
    if (!runs.length) return;
    const sel = $('runsel');
    const key = runs.map(r=>r.dir).join('|');
    if (key !== runKey){
      runKey = key;
      sel.innerHTML = runs.map(r =>
        '<option value="'+r.dir+'">'+r.dir+'  ('+(r.job==='sft'?'SFT':'预训练')+')</option>').join('');
    }
    if (!pinned && runs[0].dir !== curRun){ curRun = runs[0].dir; poll(); }
    if (curRun) sel.value = curRun;
    sel.onchange = () => { pinned = true; curRun = sel.value; poll(); };
  } catch(e) {}
}
loadRuns();
// 每 6 秒重新扫一次 runs 目录，新开的训练会自动出现
setInterval(()=>{ if (++ticks % 4 === 0) loadRuns(); }, 1500);
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    server_version = "MengmiaoMonitor/1.0"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path, _, query = self.path.partition("?")
        q = {k: unquote_plus(v) for k, v in (p.split("=", 1) for p in query.split("&") if "=" in p)}
        run = q.get("run") or self.server.run_dir
        if path in ("/", "/index.html"):
            self._send(200, HTML, "text/html; charset=utf-8")
        elif path.startswith("/api/stats"):
            self._send(200, json.dumps(collect_stats(run), ensure_ascii=False))
        elif path.startswith("/api/runs"):
            self._send(200, json.dumps(list_runs(), ensure_ascii=False))
        else:
            self._send(404, "not found")

    def do_POST(self):
        path, _, query = self.path.partition("?")
        q = {k: unquote_plus(v) for k, v in (p.split("=", 1) for p in query.split("&") if "=" in p)}
        run = q.get("run") or self.server.run_dir
        if path == "/api/pause":
            open(PAUSE_FILE, "w").close()
            self._send(200, json.dumps({"ok": True, "state": "pausing"}))
        elif path == "/api/resume":
            if os.path.exists(PAUSE_FILE):
                os.remove(PAUSE_FILE)
            run_dir = run
            stats = collect_stats(run_dir)
            spawned = False
            if stats["state"] != "running":
                cmd = _training_cmd(run_dir)
                log = open(os.path.join(ROOT, run_dir, "console.log"), "a", encoding="utf-8")
                flags = 0
                if os.name == "nt":
                    flags = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
                _training_proc["p"] = subprocess.Popen(
                    cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
                spawned = True
            self._send(200, json.dumps({"ok": True, "spawned": spawned}))
        elif path == "/api/quit":
            self._send(200, json.dumps({"ok": True}))
            threading.Thread(target=self.server.shutdown, daemon=True).start()
        else:
            self._send(404, "not found")


def free_port(start):
    for port in range(start, start + 30):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/pretrain")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    port = free_port(args.port)
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.run_dir = args.run_dir
    url = f"http://127.0.0.1:{port}"
    print(f"[monitor] 打开 {url}  （Ctrl+C 结束监控）", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[monitor] 已停止")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
