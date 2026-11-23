"""把任意「原始文本语料」编码成 pretrain 用的 uint16 token 流，追加到已有 bin 之后。

用来给 200M 模型凑语料：知乎问答的正文（问题+长回答）比对话句子信息密度高。
"""
import argparse
import gzip
import io
import json
import os

import numpy as np

from .data import special_ids
from .tokenizer import load_tokenizer

# 预训练也别把太黑的内容喂进去，聊天模型不需要学这些
DROP_RE = __import__("re").compile(
    r"自杀|轻生|割腕|跳楼|强奸|家暴|毒品|海洛因|出狱|法院|判决|死刑|离婚|堕胎"
)


def iter_records(path):
    if path.endswith(".gz"):
        f = gzip.open(path, "rt", encoding="utf-8", errors="ignore")
    else:
        f = open(path, "r", encoding="utf-8", errors="ignore")
    with f:
        if path.endswith(".tsv"):
            for line in f:
                yield line.rstrip("\n").split("\t")
            return
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                yield line


def strings_of(obj, out, depth=0):
    if depth > 6:
        return
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            strings_of(v, out, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            strings_of(v, out, depth + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--sources", nargs="+", required=True, help="原始语料路径（jsonl/.gz/.tsv/.json）")
    ap.add_argument("--out", default="data/pretrain4/text.bin")
    ap.add_argument("--max-tokens", type=int, default=350_000_000)
    ap.add_argument("--max-chars", type=int, default=1500)
    ap.add_argument("--min-chars", type=int, default=25)
    ap.add_argument("--batch", type=int, default=400)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    sid = special_ids(tok)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    total = 0
    buf = []
    texts = []
    with open(args.out, "wb") as fh:
        def flush():
            nonlocal total
            if not texts:
                return
            encs = tok.encode_batch(texts)
            arr = []
            for e in encs:
                arr.append(sid["<|bos|>"])
                arr.extend(e.ids)
                arr.append(sid["<|eos|>"])
            a = np.asarray(arr, dtype=np.uint16)
            fh.write(a.tobytes())
            total += a.size
            texts.clear()

        for src in args.sources:
            n = 0
            for rec in iter_records(src):
                parts = []
                strings_of(rec, parts)
                parts = [p.strip() for p in parts if isinstance(p, str) and len(p.strip()) >= args.min_chars]
                parts = [p for p in parts if not DROP_RE.search(p)]
                if not parts:
                    continue
                for p in parts:
                    p = " ".join(p.split())
                    if len(p) > args.max_chars:
                        p = p[: args.max_chars]
                    texts.append(p)
                    buf.append(1)
                n += 1
                if len(texts) >= args.batch:
                    flush()
                if total >= args.max_tokens:
                    break
            flush()
            print(f"{src}: records={n} total_tokens={total/1e6:.1f}M", flush=True)
            if total >= args.max_tokens:
                break
    print(f"text.bin -> {args.out}: {total/1e6:.2f}M tokens", flush=True)


if __name__ == "__main__":
    main()
