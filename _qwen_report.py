"""评估一个 Qwen LoRA 适配器：留出集 / 28 条 / 压测 / 考试，全走 HTTP。

    python -X utf8 _qwen_report.py runs/qwen_lora2 [more adapters...]
写进 runs/overnight_report.md（追加）。
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

PY = sys.executable
PORT = 8766
BASE = os.environ.get("QWEN_BASE", "models/qwen3-0.6b")
REPORT = "runs/overnight_report.md"


def kill_webchat():
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
          "Where-Object { $_.CommandLine -match 'mengmiao.webchat' } | "
          "ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }")
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True)


def wait_ready(timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/info", timeout=5) as r:
                json.loads(r.read().decode())
                return True
        except Exception:  # noqa: BLE001
            time.sleep(3)
    return False


def run(args, env=None):
    e = dict(os.environ, PYTHONIOENCODING="utf-8", EVAL_PORT=str(PORT))
    if env:
        e.update(env)
    p = subprocess.run([PY, "-X", "utf8"] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=e)
    return (p.stdout or "") + (p.stderr or "")


def summarize(text):
    keep = []
    for line in text.splitlines():
        if (line.startswith("==") or line.startswith("  [x:") or line.startswith("      ->")
                or line.startswith("共 ") or line.startswith("类型分布") or line.startswith("得分")):
            keep.append(line)
    return "\n".join(keep)


def main():
    adapters = sys.argv[1:]
    out = [f"\n# Qwen LoRA eval {datetime.now():%Y-%m-%d %H:%M}\n"]
    for ad in adapters:
        kill_webchat()
        time.sleep(4)
        log = os.path.join("runs", "serve_" + os.path.basename(ad) + ".log")
        with open(log, "wb") as lf:
            subprocess.Popen([PY, "-X", "utf8", "-m", "mengmiao.webchat", "--qwen", BASE,
                              "--adapter", ad, "--port", str(PORT)],
                             stdout=lf, stderr=subprocess.STDOUT)
        if not wait_ready():
            out.append(f"\n## {ad}\n- 服务没起来（看 {log}）\n")
            continue
        out.append(f"\n## {ad}\n")
        out.append("### 留出集 20 + 28 条\n")
        out.append(summarize(run(["_qwen_eval.py"])))
        out.append("\n### 压测 90\n")
        out.append(summarize(run(["_stress.py"], {"STRESS_PORT": str(PORT)})))
        out.append("\n### 考试 20\n")
        out.append(summarize(run(["_exam.py"], {"EXAM_PORTS": f"qwen={PORT}"})))
        out.append("\n")
    kill_webchat()
    text = "".join(out)
    with open(REPORT, "a", encoding="utf-8") as fh:
        fh.write(text)
    print(f"appended {len(text)} chars -> {REPORT}")


if __name__ == "__main__":
    main()
