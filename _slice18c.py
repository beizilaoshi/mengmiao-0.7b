"""再切一段 LCCC 语料（追加到从零训练的预训练集）。

    python -X utf8 _slice18c.py --tokens 100000000 --out data/pretrain18/train_src2.bin
"""
import argparse
import json
import os
import time

from mengmiao.data import iter_dialogs
from mengmiao.slices import Slicer
from mengmiao.tokenizer import load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--slice-len", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=100_000_000)
    ap.add_argument("--skip-dialogs", type=int, default=3_085_517, help="跳过第一段已经吃掉的对话数")
    ap.add_argument("--out", default="data/pretrain18/train_src2.bin")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    sl = Slicer(tok, a.slice_len, a.out)
    t0 = time.time()
    n = 0
    for turns in iter_dialogs(["data/raw/lccc_large.jsonl.gz"]):
        n += 1
        if n <= a.skip_dialogs:
            continue
        sl.add_dialog(turns)
        if n % 20000 == 0:
            spent = sl.blocks * a.slice_len + len(sl.buf)
            print(f"  docs={n} tokens={spent:,} {(time.time()-t0 and spent/max(time.time()-t0,1)):.0f} tok/s", flush=True)
        if sl.blocks * a.slice_len + len(sl.buf) >= a.tokens:
            break
    blocks = sl.finish()
    meta = {"slices": blocks, "slice_len": a.slice_len, "tokens": blocks * a.slice_len, "docs": n}
    with open(os.path.join(os.path.dirname(a.out), "slice2.meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    print(f"done {meta} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
