"""跑完 overnight11 后统一出报告：留出集 / 28 条 / 考试 / 90 条压测，全部写 UTF-8。

    python -X utf8 _report11.py
"""
import json
import os
import subprocess
import sys
from datetime import datetime

PY = sys.executable
OUT = "runs/overnight_report.md"
CKPTS = ["runs/sft56/best.pt", "runs/sft60/best.pt"]


def run(args, env=None):
    e = dict(os.environ, PYTHONIOENCODING="utf-8")
    if env:
        e.update(env)
    p = subprocess.run([PY, "-X", "utf8"] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=e)
    return (p.stdout or "") + (p.stderr or "")


def best_val(path):
    b = None
    if not os.path.exists(path):
        return None
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d.get("kind") == "eval":
            if b is None or d["val_loss"] < b[1]:
                b = (d["step"], round(d["val_loss"], 4))
    return b


def main():
    parts = [f"# overnight11 report {datetime.now():%Y-%m-%d %H:%M}\n"]
    for name, p in [("pretrain14 (lccc)", "runs/pretrain14/metrics.jsonl"),
                    ("pretrain16 (c4)", "runs/pretrain16/metrics.jsonl"),
                    ("pretrain17 (combined)", "runs/pretrain17/metrics.jsonl"),
                    ("sft56", "runs/sft56/metrics.jsonl"),
                    ("sft59", "runs/sft59/metrics.jsonl"),
                    ("sft60", "runs/sft60/metrics.jsonl")]:
        parts.append(f"- {name} best val: {best_val(p)}\n")

    parts.append("\n## holdout (20 new, temp 0.6 rep 1.15)\n")
    parts.append(run(["_gen_eval2.py"] + CKPTS, {"TEMP": "0.6", "REP": "1.15"}))
    parts.append("\n## 28 prompts\n")
    parts.append(run(["_gen_eval.py"] + CKPTS))

    parts.append("\n## exam + stress\n")
    web = ["-X", "utf8", "-m", "mengmiao.webchat"]
    subprocess.run([PY] + web + ["--ckpt", "runs/sft60/best.pt", "--port", "8767"],
                   capture_output=True)
    import time
    time.sleep(240)
    parts.append(run(["_exam.py"], {"EXAM_PORTS": "sft56=8766,sft60=8767"}))
    parts.append(run(["_stress.py"], {"STRESS_PORT": "8767"}))

    text = "".join(parts)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"report -> {OUT} ({len(text)} chars)")


if __name__ == "__main__":
    main()
