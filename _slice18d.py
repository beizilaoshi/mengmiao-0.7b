"""把本地人设/对话 jsonl 也切成预训练片（补足从零训练的 token 预算）。

    python -X utf8 _slice18d.py --tokens 100000000 --out data/pretrain18/train_src2.bin
"""
import argparse
import json
import os
import time

from mengmiao.slices import Slicer
from mengmiao.stage6 import clean
from mengmiao.tokenizer import load_tokenizer

FILES = [
    "data/persona/mix11_train.jsonl",
    "data/persona/stage2_train.jsonl",
    "data/persona/mix16_train.jsonl",
    "data/persona/mix17_train.jsonl",
    "data/persona/mix18_train.jsonl",
    "data/persona/mix19_train.jsonl",
    "data/persona/mix21_train.jsonl",
    "data/persona/mix22_train.jsonl",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--slice-len", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=100_000_000)
    ap.add_argument("--out", default="data/pretrain18/train_src2.bin")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    sl = Slicer(tok, a.slice_len, a.out)
    t0 = time.time()
    seen = set()

    def spent():
        return sl.blocks * a.slice_len + len(sl.buf)

    for path in FILES:
        if not os.path.exists(path):
            continue
        print(f"source {path}", flush=True)
        n = 0
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                msgs = row.get("messages") or []
                turns = [clean(m.get("content", "")) for m in msgs
                         if m.get("role") in ("user", "assistant") and m.get("content")]
                turns = [t for t in turns if 1 <= len(t) <= 1200]
                if len(turns) < 2:
                    continue
                key = turns[0][:40] + "|" + turns[1][:40]
                if key in seen:
                    continue
                seen.add(key)
                sl.add_dialog(turns)
                n += 1
                if n % 20000 == 0:
                    print(f"  rows={n} tokens={spent():,} {spent()/max(time.time()-t0,1):.0f} tok/s", flush=True)
                if spent() >= a.tokens:
                    break
        print(f"  -> rows={n} total={spent():,}", flush=True)
        if spent() >= a.tokens:
            break

    blocks = sl.finish()
    meta = {"slices": blocks, "slice_len": a.slice_len, "tokens": blocks * a.slice_len, "docs": sl.docs}
    with open(os.path.join(os.path.dirname(a.out), "slice2.meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    print(f"done {meta} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
