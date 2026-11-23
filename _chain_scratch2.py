"""通宵链（第 2 版）：pretrain19 续训 -> SFT v2 -> 验收（修好 eval 传参/解析/磁盘保护）。

    Start-Process 独立启动：python -u -X utf8 _chain_scratch2.py
日志 runs/chain_scratch.log；报告 runs/scratch_report2.md
"""
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

PY = sys.executable
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", TEMP=r"D:\mengmiaoAI\runs\tmp")
os.makedirs(ENV["TEMP"], exist_ok=True)

PRETRAIN_BASE = "runs/scratch700/best.pt"
PRETRAIN19 = "runs/pretrain19"
SFT2 = "runs/scratch700b_sft"
PORT = 8767


def log(msg):
    line = f"[{datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open("runs/chain_scratch.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(args, extra_env=None):
    e = dict(ENV)
    e.update(extra_env or {})
    p = subprocess.run([PY, "-u", "-X", "utf8"] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=e)
    return ((p.stdout or "") + (p.stderr or "")).strip()


def free_gb():
    return shutil.disk_usage("D:/").free / 2 ** 30


def serve_and_eval(ckpt, report_path):
    import urllib.request
    log(f"serving {ckpt} on {PORT} for eval")
    srv = subprocess.Popen([PY, "-u", "-X", "utf8", "-m", "mengmiao.webchat",
                            "--ckpt", ckpt, "--port", str(PORT)],
                           stdout=open("runs/chain_webchat.log", "w", encoding="utf-8"),
                           stderr=subprocess.STDOUT, env=ENV)
    ready = False
    for _ in range(150):
        time.sleep(2)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/api/info", timeout=3).read()
            ready = True
            break
        except Exception:
            continue
    if not ready:
        log("webchat did not become ready")
        srv.kill()
        return False

    out2 = run(["_gen_eval2.py", ckpt], {"EVAL_TEMP": "0.6", "EVAL_REP": "1.15"})
    out28 = run(["_gen_eval.py", ckpt])
    out_stress = run(["_stress.py"], {"STRESS_PORT": str(PORT)})
    out_exam = run(["_exam.py"], {"EXAM_PORTS": f"scratch700={PORT}"})

    def grab(txt, pat):
        m = re.search(pat, txt)
        return m.group(0) if m else "parse-fail"

    parts = [
        f"\n# scratch report {datetime.now():%Y-%m-%d %H:%M}\n",
        f"- ckpt: `{ckpt}`\n",
        f"- 留出集 20 条 (0.6/1.15): **{grab(out2, r'坏 \d+/\d+')}**\n",
        f"- 28 条: **{grab(out28, r'坏 \d+/\d+')}**\n",
        f"- 90 条压测: **{grab(out_stress, r'有问题 \d+ 条 = \d+%')}**\n",
        f"- 考试: **{grab(out_exam, r'合计 \d+/\d+')}**\n",
        "\n<details><summary>留出集</summary>\n\n```\n" + out2[-1200:] + "\n```\n</details>\n",
        "\n<details><summary>28 条</summary>\n\n```\n" + out28[-1200:] + "\n```\n</details>\n",
        "\n<details><summary>压测</summary>\n\n```\n" + out_stress[-1500:] + "\n```\n</details>\n",
        "\n<details><summary>考试</summary>\n\n```\n" + out_exam[-1500:] + "\n```\n</details>\n",
    ]
    with open(report_path, "a", encoding="utf-8") as fh:
        fh.write("".join(parts))
    srv.kill()
    time.sleep(3)
    log(f"report written -> {report_path}")
    return True


def wait_free(need_gb, name):
    while free_gb() < need_gb:
        log(f"low disk ({free_gb():.1f}GB free), waiting before {name}")
        time.sleep(300)


def main():
    log(f"chain2 start, free {free_gb():.1f}GB")
    if not os.path.exists("data/pretrain19/train.bin"):
        log("pretrain19 data missing, abort")
        return

    wait_free(9.0, "pretrain19")
    log("stage: continued pretraining on 198M fresh tokens")
    args = ["-m", "mengmiao.train", "--preset", "mengmiao-700m",
            "--init", PRETRAIN_BASE,
            "--data", "data/pretrain19/train.bin", "--val-data", "data/pretrain19/valid.bin",
            "--slice-len", "256", "--ctx", "256", "--batch-size", "8", "--grad-accum", "8",
            "--max-steps", "12080", "--lr", "5e-5", "--min-lr", "3e-6", "--warmup", "300",
            "--grad-clip", "1.0", "--eval-every", "400", "--save-every", "800", "--log-every", "25",
            "--opt8bit", "--grad-ckpt", "--bf16-params", "--compile",
            "--out-dir", PRETRAIN19]
    with open("runs/pretrain19.log", "w", encoding="utf-8") as fh:
        p = subprocess.run([PY, "-u", "-X", "utf8"] + args, stdout=fh,
                           stderr=subprocess.STDOUT, env=ENV)
    log(f"pretrain19 finished rc={p.returncode}")

    if not os.path.exists(f"{PRETRAIN19}/best.pt"):
        log("pretrain19 best.pt missing, abort SFT")
        return

    wait_free(8.0, "SFT v2")
    log("stage: SFT v2 on the refreshed base")
    args2 = ["-m", "mengmiao.sft", "--preset", "mengmiao-700m",
             "--init", f"{PRETRAIN19}/best.pt",
             "--persona-data", "data/persona/mix34_train.jsonl",
             "--persona-valid", "data/persona/mix11_valid.jsonl",
             "--persona-repeat", "1", "--lccc-dialogs", "4000",
             "--out-dir", SFT2, "--epochs", "1.0", "--lr", "1e-5", "--min-lr", "2e-6",
             "--warmup", "200", "--batch-size", "8", "--max-len", "320",
             "--eval-every", "300", "--save-every", "600",
             "--opt8bit", "--grad-ckpt", "--compile"]
    with open(f"{SFT2}.log", "w", encoding="utf-8") as fh:
        p = subprocess.run([PY, "-u", "-X", "utf8"] + args2, stdout=fh,
                           stderr=subprocess.STDOUT, env=ENV)
    log(f"SFT v2 finished rc={p.returncode}")

    if os.path.exists(f"{SFT2}/best.pt"):
        serve_and_eval(f"{SFT2}/best.pt", "runs/scratch_report2.md")
    log("chain2 done")


if __name__ == "__main__":
    main()
