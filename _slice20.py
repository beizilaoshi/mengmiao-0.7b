"""pretrain20：把 12-19 那轮没吃到的对话尾巴切出来（跳过已用前缀）。

    python -X utf8 _slice20.py --tokens 110000000 --out data/pretrain20/slice256.bin
"""
import argparse
import os
import time

from mengmiao.slices import Slicer
from mengmiao.stage6 import clean, jsonl_dialogs
from mengmiao.tokenizer import load_tokenizer

JOB = [
    (r"E:\不重要\mengmiao_archive\data\raw\stage6\chat\weibo.jsonl", 1_600_000, 0.60),
    (r"E:\不重要\mengmiao_archive\data\raw\stage6\chat\personalized_dialogue.jsonl", 2_400_000, 0.40),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--slice-len", type=int, default=256)
    ap.add_argument("--tokens", type=int, default=110_000_000)
    ap.add_argument("--out", default="data/pretrain20/slice256.bin")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    sl = Slicer(tok, a.slice_len, a.out)
    t0 = time.time()

    def spent():
        return sl.blocks * a.slice_len + len(sl.buf)

    for path, skip, share in JOB:
        if not os.path.exists(path):
            print(f"missing {path}", flush=True)
            continue
        limit = int(a.tokens * share)
        start = spent()
        n = used = 0
        for turns in jsonl_dialogs(path):
            used += 1
            if used <= skip:
                continue
            if spent() - start >= limit or spent() >= a.tokens:
                break
            turns = [clean(t) for t in turns]
            if sum(len(t) for t in turns) < 8:
                continue
            sl.add_dialog(turns)
            n += 1
            if n % 50000 == 0:
                print(f"  {os.path.basename(path)} new={n} skip={skip} "
                      f"tokens={(spent()-start)/1e6:.1f}M total={spent()/1e6:.1f}M "
                      f"{time.time()-t0:.0f}s", flush=True)
        print(f"done {os.path.basename(path)}: {n} dialogs, {spent()/1e6:.1f}M total", flush=True)

    sl.finish()
    print(f"TOTAL slices={sl.blocks} tokens={sl.blocks*a.slice_len} "
          f"({time.time()-t0:.0f}s) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
