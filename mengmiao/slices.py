import glob
"""把语料「切片化」：按文档/对话边界打包成固定长度的小片（默认 512 token）。

和现在「从整条 token 流里随机开窗」的区别：
- 随机开窗的窗口经常横跨两三个互不相关的对话，模型一半注意力在看上一个话题；
- 切片化保证每一片都是一个完整的对话/文档（或它的连续一段），注意力不浪费。

产物：data/pretrain5/slice512.bin —— 正好是 N 个 512-token 的块，训练时按块随机取。
"""
import argparse
import gzip
import json
import os

import numpy as np

from .data import iter_dialogs, special_ids
from .stage5 import cpsdd_dialogs, naturalconv_dialogs, wiki_texts
from .textcorpus import iter_records, strings_of
from .stage6 import kol_dialogs, jsonl_dialogs, jsonl_qa, web_text, zst_text
from .tokenizer import load_tokenizer

DROP_RE = __import__("re").compile(
    r"自杀|轻生|割腕|跳楼|强奸|家暴|毒品|海洛因|出狱|判决|死刑|堕胎"
)


class Slicer:
    """流式切片器：凑满一片就立刻写盘，不在内存里堆全部语料。"""

    def __init__(self, tok, slice_len, out_path):
        self.tok = tok
        self.sid = special_ids(tok)
        self.L = slice_len
        self.buf = []
        self.blocks = 0
        self.docs = 0
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        self.fh = open(out_path, "wb")

    def _emit(self):
        arr = np.asarray(self.buf, dtype=np.uint16)
        self.fh.write(arr.tobytes())
        self.buf = []
        self.blocks += 1
        if self.blocks % 5000 == 0:
            print(f"  slices={self.blocks} docs={self.docs}", flush=True)

    def add_ids(self, ids):
        """一份文档的 token 序列，超长的按块切，短的往后攒。"""
        self.docs += 1
        i = 0
        while i < len(ids):
            room = self.L - len(self.buf)
            take = ids[i:i + room]
            self.buf.extend(take)
            i += len(take)
            if len(self.buf) == self.L:
                self._emit()

    def add_dialog(self, turns):
        encs = self.tok.encode_batch(list(turns))
        ids = [self.sid["<|bos|>"]]
        for k, e in enumerate(encs):
            ids.append(self.sid["<|user|>"] if k % 2 == 0 else self.sid["<|assistant|>"])
            ids.extend(e.ids)
            ids.append(self.sid["<|sep|>"])
        ids.append(self.sid["<|eos|>"])
        self.add_ids(ids)

    def add_texts(self, texts):
        encs = self.tok.encode_batch(texts)
        for e in encs:
            self.add_ids([self.sid["<|bos|>"]] + e.ids + [self.sid["<|eos|>"]])
        if len(texts) > 2000:
            texts.clear()

    def finish(self):
        if self.buf:
            self.buf.extend([self.sid["<|eos|>"]] * (self.L - len(self.buf)))
            self._emit()
        self.fh.close()
        return self.blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--out", default="data/pretrain5/slice512.bin")
    ap.add_argument("--slice-len", type=int, default=512)
    ap.add_argument("--lccc", nargs="+", default=None)
    ap.add_argument("--lccc-max-dialogs", type=int, default=30_000_000)
    ap.add_argument("--max-tokens", type=int, default=0, help="lccc 这条路的 token 预算（0=不限）")
    ap.add_argument("--stage5", action="store_true", help="加 NaturalConv / CPSDD / 维基")
    ap.add_argument("--wiki-chars", type=int, default=190_000_000)
    ap.add_argument("--zhihu", action="store_true", help="加知乎问答正文")
    ap.add_argument("--stage6", action="store_true", help="stage6 new human corpus")
    ap.add_argument("--stage6-tokens", type=int, default=300_000_000)
    ap.add_argument("--stage8-tokens", type=int, default=1_000_000_000)
    ap.add_argument("--stage7", action="store_true", help="stage7: KOL long answers + COIG + fineweb")
    ap.add_argument("--stage8", action="store_true", help="stage8: 1B token，配额放大版")
    ap.add_argument("--stage10", action="store_true", help="stage10: chinese-c4 jsonl.zst 网页语料")
    ap.add_argument("--stage10-tokens", type=int, default=350_000_000)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    sl = Slicer(tok, args.slice_len, args.out)

    lccc_files = args.lccc
    if isinstance(lccc_files, str):
        lccc_files = [lccc_files]
    if not lccc_files:
        # 只切 stage6 新语料时，不要顺手把 LCCC 再过一遍
        lccc_files = [] if (args.stage6 or args.stage7 or args.stage8) else [
            "data/raw/lccc_base_train.jsonl.gz", "data/raw/lccc_large.jsonl.gz"]

    for path in lccc_files:
        if not os.path.exists(path):
            continue
        n = 0
        for turns in iter_dialogs([path]):
            if len(turns) < 2:
                continue
            sl.add_dialog(turns)
            n += 1
            if args.max_tokens and sl.blocks * args.slice_len + len(sl.buf) >= args.max_tokens:
                break
            if n >= args.lccc_max_dialogs:
                break
        print(f"lccc {path}: dialogs={n} slices={sl.blocks}", flush=True)

    if args.stage5:
        for turns in naturalconv_dialogs("data/raw/stage5/dialog_release.json", limit=10 ** 9):
            sl.add_dialog(turns)
        print(f"naturalconv -> slices={sl.blocks}", flush=True)
        for turns in cpsdd_dialogs("data/raw/stage5/train.jsonl"):
            sl.add_dialog(turns)
        print(f"cpsdd -> slices={sl.blocks}", flush=True)
        pending = []
        for t in wiki_texts("data/raw/stage5/wikipedia-cn-20230720-filtered.json", args.wiki_chars):
            pending.append(t)
            if len(pending) >= 400:
                sl.add_texts(pending)
                pending = []
        if pending:
            sl.add_texts(pending)
        print(f"wiki -> slices={sl.blocks}", flush=True)

    if args.zhihu:
        for src in ["data/raw/stage4/zhihu_qa.jsonl.gz", "data/raw/stage4/zhihu_26k.tsv",
                    "data/raw/stage4/tigerbot-zhihu-zh-10k.json"]:
            if not os.path.exists(src):
                continue
            pending = []
            for rec in iter_records(src):
                parts = []
                strings_of(rec, parts)
                parts = [" ".join(p.split()) for p in parts
                         if isinstance(p, str) and 25 <= len(p.strip()) and not DROP_RE.search(p)]
                for p in parts:
                    pending.append(p[:1500])
                if len(pending) >= 400:
                    sl.add_texts(pending)
                    pending = []
            if pending:
                sl.add_texts(pending)
            print(f"zhihu {src} -> slices={sl.blocks}", flush=True)


    if args.stage8:
        budget = args.stage8_tokens if getattr(args, "stage8_tokens", None) else 1_000_000_000
        L = args.slice_len

        def spent8():
            return sl.blocks * L + len(sl.buf)

        jobs = []
        for f in sorted(glob.glob('data/raw/stage6/zhihu_kol/data/*.parquet')):
            jobs.append((os.path.basename(f), (lambda f=f: kol_dialogs(f)), 120_000_000))
        coig = 'data/raw/stage6/coig/COIG-CQIA-full.jsonl'
        if os.path.exists(coig):
            jobs.append(('COIG-CQIA', (lambda: jsonl_qa(coig)), 80_000_000))
        for f in sorted(glob.glob('data/raw/stage6/web/**/*.parquet', recursive=True)):
            jobs.append((os.path.basename(f), (lambda f=f: web_text(f)), 260_000_000))
        for name, gen, cap in jobs:
            if spent8() >= budget:
                break
            base = spent8()
            n = 0
            for doc in gen():
                if spent8() >= budget or spent8() - base >= cap:
                    break
                if isinstance(doc, str):
                    sl.add_texts([doc])
                else:
                    sl.add_dialog(doc)
                n += 1
                if n % 20000 == 0:
                    print(f'stage8 {name}: docs={n} slices={sl.blocks} tokens={spent8()/1e6:.0f}M', flush=True)
            print(f'stage8 {name}: docs={n} slices={sl.blocks} tokens={spent8()/1e6:.0f}M', flush=True)
        print(f'stage8 budget reached {spent8()/1e6:.0f}M', flush=True)
    elif args.stage10:
        budget = args.stage10_tokens
        L = args.slice_len

        def spent10():
            return sl.blocks * L + len(sl.buf)

        files = sorted(glob.glob("data/raw/stage6/c4/data/*.jsonl.zst"))
        for path in files:
            name = os.path.basename(path)
            pending = []
            for t in zst_text(path):
                pending.append(t)
                if len(pending) >= 400:
                    sl.add_texts(pending)
                    pending = []
                if spent10() >= budget:
                    break
            if pending:
                sl.add_texts(pending)
            print(f"stage10 {name}: slices={sl.blocks} tokens={spent10()/1e6:.0f}M", flush=True)
            if spent10() >= budget:
                break
        print(f"stage10 budget reached {spent10()/1e6:.0f}M", flush=True)
    elif args.stage7:
        budget = args.stage6_tokens
        L = args.slice_len

        def spent7():
            return sl.blocks * L + len(sl.buf)

        jobs = []
        kol_files = sorted(glob.glob('data/raw/stage6/zhihu_kol/data/*.parquet'))
        for f in kol_files:
            jobs.append((os.path.basename(f), (lambda f=f: kol_dialogs(f)), 60_000_000))
        coig = 'data/raw/stage6/coig/COIG-CQIA-full.jsonl'
        if os.path.exists(coig):
            jobs.append(('COIG-CQIA', (lambda: jsonl_qa(coig)), 70_000_000))
        for f in sorted(glob.glob('data/raw/stage6/web/**/*.parquet', recursive=True)):
            jobs.append((os.path.basename(f), (lambda f=f: web_text(f)), 110_000_000))
        for name, gen, cap in jobs:
            if spent7() >= budget:
                break
            base = spent7()
            n = 0
            for doc in gen():
                if spent7() >= budget or spent7() - base >= cap:
                    break
                if isinstance(doc, str):
                    sl.add_texts([doc])
                else:
                    sl.add_dialog(doc)
                n += 1
                if n % 20000 == 0:
                    print(f'stage7 {name}: docs={n} slices={sl.blocks} tokens={spent7()/1e6:.0f}M', flush=True)
            print(f'stage7 {name}: docs={n} slices={sl.blocks} tokens={spent7()/1e6:.0f}M', flush=True)
        print(f'stage7 budget reached {spent7()/1e6:.0f}M', flush=True)
    elif args.stage6:
        budget = args.stage6_tokens
        L = args.slice_len

        def spent():
            return sl.blocks * L + len(sl.buf)

        jobs = []
        # 先吃人写的对话（聊天味道），再用知乎长答补语感和逻辑
        for path, fn in [('data/raw/stage6/chat/personalized_dialogue.jsonl', jsonl_dialogs),
                         ('data/raw/stage6/chat/weibo.jsonl', jsonl_dialogs),
                         ('data/raw/stage6/coig/COIG-CQIA-full.jsonl', jsonl_qa)]:
            if os.path.exists(path):
                jobs.append((os.path.basename(path), lambda path=path, fn=fn: fn(path)))
        for f in sorted(glob.glob('data/raw/stage6/zhihu_kol/data/*.parquet')):
            jobs.append((os.path.basename(f), lambda f=f: kol_dialogs(f)))
        for name, gen in jobs:
            n = 0
            for turns in gen():
                if len(turns) < 2:
                    continue
                sl.add_dialog(turns)
                n += 1
                if spent() >= budget:
                    break
                if n % 20000 == 0:
                    print(f'  {name}: {n} dialogs, {spent()/1e6:.0f}M tokens', flush=True)
            print(f'stage6 {name}: dialogs={n} slices={sl.blocks} tokens={spent()/1e6:.0f}M', flush=True)
            if spent() >= budget:
                print(f'stage6 budget reached {spent()/1e6:.0f}M', flush=True)
                break

    blocks = sl.finish()
    n_slices = blocks
    tokens = n_slices * args.slice_len
    print(f"slices={n_slices} tokens={tokens/1e6:.1f}M slice_len={args.slice_len} -> {args.out}", flush=True)
    with open(os.path.join(os.path.dirname(args.out), "slice.meta.json"), "w", encoding="utf-8") as f:
        json.dump({"slices": int(n_slices), "slice_len": args.slice_len,
                   "tokens": int(tokens), "docs": sl.docs}, f)


if __name__ == "__main__":
    main()
