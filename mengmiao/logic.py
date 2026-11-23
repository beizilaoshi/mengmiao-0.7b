# I love 梦喵
"""逻辑语料：再喂 1 亿 token，但先把「说话不讲道理」的数据剔掉。

三类来源：
1. LCCC 清洗版：短回复、复读、纯表情、纯标点、广告、无中文的对话全部丢掉；
2. 我们自己的人设/情感/三观对话：转成预训练 token 流，反复出现，让说话的「因果感」更稳；
3. 知乎长回答：题 + 完整回答，学的是「先给判断再说为什么」的行文顺序。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re

import numpy as np

from .data import iter_dialogs, special_ids
from .tokenizer import load_tokenizer

BAD_WORDS = re.compile(
    r"(微信|公众号|加我|私聊|广告|代理|刷单|兼职|返利|优惠券|"
    r"http|www\.|\.com|\.cn|"
    r"傻逼|操你|妈的|滚|去死)"
)
STRIP_RE = re.compile(r"[^\u4e00-\u9fa5，。！？、…～\s]")


def _bad_turn(t: str) -> bool:
    t = (t or "").strip()
    if len(t) < 3 or len(t) > 140:
        return True
    if not re.search(r"[\u4e00-\u9fa5]", t):
        return True
    if BAD_WORDS.search(t):
        return True
    # 复读：同一字符连续 4 次以上（哈哈哈哈哈算好，但「是是是是是」不要）
    if re.search(r"(.)\1{4,}", t):
        return True
    if len(STRIP_RE.sub("", t)) == 0:
        return True
    return False


def ok_dialog(turns) -> bool:
    if not (2 <= len(turns) <= 12):
        return False
    if any(_bad_turn(t) for t in turns):
        return False
    # 同一句在对话里重复出现，说明是刷出来的
    uniq = {t.strip() for t in turns}
    if len(uniq) < len(turns) * 0.7:
        return False
    total = sum(len(t) for t in turns)
    return 12 <= total <= 800


def lccc_dialogs(paths, want_tokens, tok, sid):
    texts, pending, buf = [], [], []
    total = 0

    def flush():
        nonlocal total
        if not texts:
            return
        encs = tok.encode_batch(texts)
        pos = 0
        for turns in pending:
            ids = [sid["<|bos|>"]]
            for i in range(len(turns)):
                ids.append(sid["<|user|>"] if i % 2 == 0 else sid["<|assistant|>"])
                ids.extend(encs[pos].ids)
                ids.append(sid["<|sep|>"])
                pos += 1
            ids.append(sid["<|eos|>"])
            buf.append(np.asarray(ids, dtype=np.uint16))
            total += len(ids)
        pending.clear()
        texts.clear()

    for turns in iter_dialogs(paths):
        if not ok_dialog(turns):
            continue
        pending.append(turns)
        texts.extend(turns)
        if len(pending) >= 2000:
            flush()
            print(f"  lccc {total/1e6:.1f}M tokens", flush=True)
        if total >= want_tokens:
            break
    flush()
    return buf, total


def chat_dialogs(path, repeat=1):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            turns = [m["content"].strip() for m in row["messages"]]
            if ok_dialog(turns):
                out.extend([turns] * repeat)
    return out


def zhihu_docs(path_gz, path_tsv, want_chars):
    """知乎：问题 + 完整回答（截 600 字），保留推理顺序。"""
    out, chars = [], 0
    if os.path.exists(path_gz):
        with gzip.open(path_gz, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                q = (o.get("question") or "").strip()
                a = (o.get("answer") or "").strip()
                if not (4 <= len(q) <= 60) or not (40 <= len(a) <= 600):
                    continue
                if BAD_WORDS.search(a) or not re.search(r"[\u4e00-\u9fa5]", a):
                    continue
                out.append([q, re.sub(r"\s+", " ", a)])
                chars += len(a)
                if chars >= want_chars:
                    return out
    if os.path.exists(path_tsv) and chars < want_chars:
        with open(path_tsv, encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                q, a = parts[0].strip(), parts[1].strip()
                if not (4 <= len(q) <= 60) or not (40 <= len(a) <= 600):
                    continue
                if BAD_WORDS.search(a):
                    continue
                out.append([q, re.sub(r"\s+", " ", a)])
                chars += len(a)
                if chars >= want_chars:
                    break
    return out


def encode_turns(turns_list, tok, sid):
    texts = [t for turns in turns_list for t in turns]
    encs = tok.encode_batch(texts)
    buf = []
    pos = 0
    for turns in turns_list:
        ids = [sid["<|bos|>"]]
        for i in range(len(turns)):
            ids.append(sid["<|user|>"] if i % 2 == 0 else sid["<|assistant|>"])
            ids.extend(encs[pos].ids)
            ids.append(sid["<|sep|>"])
            pos += 1
        ids.append(sid["<|eos|>"])
        buf.append(np.asarray(ids, dtype=np.uint16))
    return buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default="data/pretrain2/train")
    ap.add_argument("--max-tokens", type=int, default=100_000_000)
    ap.add_argument("--lccc-tokens", type=int, default=68_000_000)
    ap.add_argument("--chat-repeat", type=int, default=4)
    ap.add_argument("--zhihu-chars", type=int, default=12_000_000)
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    sid = special_ids(tok)
    chunks = []

    print("[1/3] LCCC 清洗版", flush=True)
    ls = ["data/raw/lccc_base_train.jsonl.gz", "data/raw/lccc_large.jsonl.gz"]
    b, n = lccc_dialogs([p for p in ls if os.path.exists(p)], args.lccc_tokens, tok, sid)
    chunks.extend(b)
    print(f"  lccc kept {len(b)} dialogs, {n/1e6:.1f}M tokens", flush=True)
    print("i 梦喵", flush=True)
    print("[2/3] 人设/情感/三观对话", flush=True)
    chats = chat_dialogs("data/persona/mix2_train.jsonl", repeat=args.chat_repeat)
    cb = encode_turns(chats, tok, sid)
    chunks.extend(cb)
    print(f"  chats {len(cb)} dialogs, {sum(len(x) for x in cb)/1e6:.1f}M tokens", flush=True)

    print("[3/3] 知乎长回答", flush=True)
    docs = zhihu_docs("data/raw/stage4/zhihu_qa.jsonl.gz", "data/raw/stage4/zhihu_26k.tsv", args.zhihu_chars)
    zb = encode_turns(docs, tok, sid)
    chunks.extend(zb)
    print(f"  zhihu {len(zb)} docs, {sum(len(x) for x in zb)/1e6:.1f}M tokens", flush=True)

    arr = np.concatenate(chunks)
    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)
    arr.tofile(args.out_prefix + ".bin")
    meta = {"tokens": int(arr.size), "dialogs": len(chunks), "dtype": "uint16",
            "vocab_size": tok.get_vocab_size()}
    with open(args.out_prefix + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"logic bin: {args.out_prefix}.bin {arr.size/1e6:.1f}M tokens, {len(chunks)} dialogs")


if __name__ == "__main__":
    main()
