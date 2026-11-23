"""把 qwen_sft.py 的日志翻译成 monitor 能读的 metrics.jsonl（只读日志，不干扰训练）。

    python -X utf8 _watch_lora.py runs/qwen3_06b_lora1 runs/qwen3_06b_lora1.log
"""
import json
import os
import re
import sys
import time

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/qwen3_06b_lora1"
LOG = sys.argv[2] if len(sys.argv) > 2 else RUN + ".log"
MET = os.path.join(RUN, "metrics.jsonl")
ARGS = os.path.join(RUN, "args.json")

STEP_RE = re.compile(r"step (\d+)/(\d+) \| loss ([\d.]+) \| lr ([\d.eE+-]+) \| (\d+)s")
TOKENS_PER_STEP = 16 * 256  # bs4 * accum4 * len256


def append(row):
    with open(MET, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    os.makedirs(RUN, exist_ok=True)
    if not os.path.exists(ARGS):
        json.dump({"preset": "qwen3-0.6b+lora", "batch_size": 4, "grad_accum": 4,
                   "ctx_len": 256, "lr": 1e-4, "max_steps": 1307,
                   "data": "data/persona/mix31_train.jsonl"},
                  open(ARGS, "w", encoding="utf-8"))

    # 从头重建（旧 metrics 可能带错值）
    if os.path.exists(MET):
        os.remove(MET)
    append({"kind": "start", "step": 0, "params": 606142464, "t": time.time()})

    prev = None  # (step, elapsed)
    done = False
    while True:
        try:
            text = open(LOG, encoding="utf-8", errors="ignore").read()
        except FileNotFoundError:
            time.sleep(3)
            continue
        rows = []
        for line in text.splitlines():
            m = STEP_RE.search(line)
            if not m:
                continue
            step, total = int(m.group(1)), int(m.group(2))
            loss, lr, el = float(m.group(3)), float(m.group(4)), int(m.group(5))
            tok_s = None
            if prev and step > prev[0] and el > prev[1]:
                secs = (el - prev[1]) / (step - prev[0])
                if secs > 0:
                    tok_s = round(TOKENS_PER_STEP / secs, 1)
            delta = (el - prev[1]) if prev else 0
            rows.append({"kind": "log", "step": step, "loss": loss, "lr": lr,
                         "elapsed": max(delta, 0), "elapsed_total": el,
                         "tok_s": tok_s, "total": total, "t": time.time()})
            prev = (step, el)
        with open(MET, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": "start", "step": 0, "params": 606142464,
                                 "t": time.time()}, ensure_ascii=False) + "\n")
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if "done ->" in text:
                fh.write(json.dumps({"kind": "status", "step": prev[0] if prev else 0,
                                     "status": "done", "t": time.time()},
                                    ensure_ascii=False) + "\n")
                done = True
        if done:
            return
        time.sleep(5)


if __name__ == "__main__":
    main()
