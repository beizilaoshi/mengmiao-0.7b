"""从零训练的预训练切片：本地现成语料（人文对话 + LCCC large），按 token 预算停。

    python -X utf8 _slice18b.py --tokens 220000000 --out data/pretrain18/slice256.bin
"""
import argparse
import json
import os
import time

from mengmiao.data import iter_dialogs
from mengmiao.slices import Slicer
from mengmiao.stage6 import clean, jsonl_dialogs
from mengmiao.tokenizer import load_tokenizer

SOURCES = [
    ("data/raw/stage6/chat/personalized_dialogue.jsonl", "persona"),
    ("data/raw/lccc_large.jsonl.gz", "lccc"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--slice-len", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=220_000_000)
    ap.add_argument("--out", default="data/pretrain18/slice256.bin")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    sl = Slicer(tok, a.slice_len, a.out)
    t0 = time.time()

    def spent():
        return sl.blocks * a.slice_len + len(sl.buf)

    per_source = a.tokens // len(SOURCES)
    for path, kind in SOURCES:
        if not os.path.exists(path):
            print(f"missing {path}", flush=True)
            continue
        start_tokens = spent()
        print(f"source {path}", flush=True)
        if kind == "persona":
            it = (clean(t) for t in jsonl_dialogs(path, min_turns=2, max_chars=1200))
        else:
            it = iter_dialogs([path])
        n = 0
        for turns in it:
            sl.add_dialog(turns)
            n += 1
            if n % 20000 == 0:
                rate = (spent() - start_tokens) / max(time.time() - t0, 1)
                print(f"  docs={n} total_tokens={spent():,} {rate:.0f} tok/s", flush=True)
            if spent() - start_tokens >= per_source:
                break
        print(f"  -> docs={n} tokens={spent()-start_tokens:,}", flush=True)
        if spent() >= a.tokens:
            break

    blocks = sl.finish()
    meta = {"slices": blocks, "slice_len": a.slice_len, "tokens": blocks * a.slice_len, "docs": sl.docs}
    with open(os.path.join(os.path.dirname(a.out), "slice.meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    print(f"done {meta} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
