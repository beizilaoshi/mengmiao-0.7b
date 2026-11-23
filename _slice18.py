"""从零训练用的切片器：只吃网页长文本（fineweb），按 token 预算停。

    python -X utf8 _slice18.py --tokens 320000000 --out data/pretrain18/slice256.bin
"""
import argparse
import glob
import json
import os
import time

from mengmiao.slices import Slicer
from mengmiao.stage6 import web_text
from mengmiao.tokenizer import load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--glob", default="data/raw/stage6/web/IndustryCorpus/*.parquet")
    ap.add_argument("--slice-len", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=320_000_000)
    ap.add_argument("--out", default="data/pretrain18/slice256.bin")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    sl = Slicer(tok, a.slice_len, a.out)
    files = sorted(glob.glob(a.glob))
    print(f"files={len(files)} budget={a.tokens}", flush=True)
    t0 = time.time()
    batch = []
    for path in files:
        print(f"reading {os.path.basename(path)}", flush=True)
        for doc in web_text(path):
            batch.append(doc)
            if len(batch) >= 1000:
                sl.add_texts(batch)
                batch = []
                spent = sl.blocks * a.slice_len + len(sl.buf)
                if spent >= a.tokens:
                    break
                if sl.blocks and sl.blocks % 20000 == 0:
                    rate = spent / max(time.time() - t0, 1)
                    print(f"  slices={sl.blocks} docs={sl.docs} tokens={spent} {rate:.0f} tok/s", flush=True)
        spent = sl.blocks * a.slice_len + len(sl.buf)
        if spent >= a.tokens:
            break
    if batch:
        sl.add_texts(batch)
    blocks = sl.finish()
    meta = {"slices": blocks, "slice_len": a.slice_len, "tokens": blocks * a.slice_len, "docs": sl.docs}
    with open(os.path.join(os.path.dirname(a.out), "slice.meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)
    print(f"done {meta} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
