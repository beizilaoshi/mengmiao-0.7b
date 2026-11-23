"""pretrain19 语料：知乎/微博级真人对话的两份大文件，按 token 预算切。

    python -X utf8 _slice19.py --tokens 200000000 --out data/pretrain19/slice256.bin
"""
import argparse
import os
import time

from mengmiao.slices import Slicer
from mengmiao.stage6 import clean, jsonl_dialogs
from mengmiao.tokenizer import load_tokenizer

PERSONA = "data/raw/stage6/chat/personalized_dialogue.jsonl"
WEIBO = "data/raw/stage6/chat/weibo.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--slice-len", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=200_000_000)
    ap.add_argument("--out", default="data/pretrain19/slice256.bin")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sl = Slicer(tok, a.slice_len, a.out)
    t0 = time.time()

    def spent():
        return sl.blocks * a.slice_len + len(sl.buf)

    jobs = [
        (WEIBO, 0.55),
        (PERSONA, 0.45),
    ]
    for path, share in jobs:
        if not os.path.exists(path):
            print(f"missing {path}", flush=True)
            continue
        limit = int(a.tokens * share)
        start = spent()
        n = 0
        for turns in jsonl_dialogs(path):
            if spent() - start >= limit or spent() >= a.tokens:
                break
            turns = [clean(t) for t in turns]
            if sum(len(t) for t in turns) < 8:
                continue
            sl.add_dialog(turns)
            n += 1
            if n % 20000 == 0:
                print(f"  {os.path.basename(path)} dialogs={n} tokens={(spent()-start)/1e6:.1f}M "
                      f"total={spent()/1e6:.1f}M {time.time()-t0:.0f}s", flush=True)
        print(f"done {os.path.basename(path)}: {n} dialogs, {spent()/1e6:.1f}M tokens", flush=True)

    sl.finish()
    print(f"TOTAL slices={sl.blocks} tokens={sl.blocks*a.slice_len} "
          f"({time.time()-t0:.0f}s) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
