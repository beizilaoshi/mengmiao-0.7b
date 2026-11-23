"""stage5: 更有人味的对话（NaturalConv 真人闲聊、CPSDD 心理陪伴）+ 中文维基百科正文。

用法：
  python -m mengmiao.stage5 --build-bin        # data/pretrain3/train.bin（约 2.5 亿 token）
  python -m mengmiao.stage5 --build-sft        # data/persona/mix6_train.jsonl
"""
import argparse
import json
import os
import random
import re

import numpy as np

from .data import special_ids
from .logic import encode_turns, lccc_dialogs
from .persona import _soften
from .textnorm import normalize_text
from .tokenizer import load_tokenizer

# 太重、太具体的人生创伤，不喂（会把人设拽成心理咨询师）
HEAVY = re.compile(
    r"自杀|轻生|割腕|出狱|监狱|服刑|强奸|性侵|乱伦|家暴|虐待|毒品|吸毒|"
    r"杀人|尸体|精神分裂|妄想|双相|住院|吃药|药量|赌博|卖淫|拐卖|"
    r"离婚|出轨|遗产|诉讼|法院|警察|报警"
)
POLITIC = re.compile(r"政治|中宣部|国家|党|主席|总统|领导人|政府|人大|政协|军队")


def _clean_para(text, max_len=1400, min_para=12):
    text = normalize_text(text or "")
    lines = [ln.strip() for ln in text.split("\n")]
    body = "".join(ln for ln in lines if len(ln) >= min_para)
    body = re.sub(r"\s{2,}", " ", body).strip()
    return body[:max_len]


def wiki_texts(path, max_chars=200_000_000, min_len=200):
    with open(path, "r", encoding="utf-8") as f:
        docs = json.load(f)
    out, total = [], 0
    for o in docs:
        body = _clean_para(o.get("completion"))
        if len(body) < min_len:
            continue
        out.append(body)
        total += len(body)
        if total >= max_chars:
            break
    return out


def naturalconv_dialogs(path, limit=None):
    with open(path, "r", encoding="utf-8") as f:
        docs = json.load(f)
    out = []
    for o in docs:
        turns = [normalize_text(t).strip() for t in o.get("content") or []]
        if len(turns) < 4 or len(turns) > 20:
            continue
        if any(len(t) < 3 or len(t) > 120 for t in turns):
            continue
        if any(POLITIC.search(t) for t in turns):
            continue
        out.append(turns)
        if limit and len(out) >= limit:
            break
    return out


def cpsdd_dialogs(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            msgs = o.get("messages") or []
            turns = []
            ok = True
            for m in msgs:
                role = m.get("role")
                txt = normalize_text((m.get("content") or "").replace("您", "你")).strip()
                if role == "client":
                    if not (4 <= len(txt) <= 100) or HEAVY.search(txt):
                        ok = False
                        break
                    turns.append(txt)
                elif role == "counselor":
                    if not (4 <= len(txt) <= 110):
                        ok = False
                        break
                    txt = re.sub(r"^(你好|您好)?[!！，,]*很高兴能和?您聊天[。，,]?\s*(来[，,]?\s*坐下[来]?[放]?[松]?[一]?[下]?)?[。，,]?", "", txt)
                    txt = re.sub(r"^(我理解|能理解|很正常)[，,]?", "", txt)
                    if len(txt) < 4 or HEAVY.search(txt):
                        ok = False
                        break
                    turns.append(txt)
            if not ok or len(turns) < 4 or len(turns) % 2:
                continue
            out.append(turns)
    return out


def encode_docs(texts, tok, sid):
    encs = tok.encode_batch(texts)
    buf = []
    for e in encs:
        ids = [sid["<|bos|>"]] + list(e.ids) + [sid["<|eos|>"]]
        buf.append(np.asarray(ids, dtype=np.uint16))
    return buf


def write_bin(chunks, prefix):
    arr = np.concatenate(chunks)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    arr.tofile(prefix + ".bin")
    meta = {"tokens": int(arr.size), "dialogs": len(chunks), "dtype": "uint16"}
    with open(prefix + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"bin -> {prefix}.bin {arr.size/1e6:.1f}M tokens, {len(chunks)} docs/dialogs", flush=True)


def build_bin(args):
    tok = load_tokenizer(args.tokenizer)
    sid = special_ids(tok)
    chunks = []

    print("[1/5] LCCC 日常闲聊", flush=True)
    ls = ["data/raw/lccc_base_train.jsonl.gz", "data/raw/lccc_large.jsonl.gz"]
    b, n = lccc_dialogs([p for p in ls if os.path.exists(p)], args.lccc_tokens, tok, sid)
    chunks.extend(b)
    print(f"  lccc {len(b)} dialogs {n/1e6:.1f}M tokens", flush=True)

    print("[2/5] 人设 / 情感 / 三观对话", flush=True)
    rows = [json.loads(l) for l in open("data/persona/mix2_train.jsonl", encoding="utf-8")]
    turns_list = [[m["content"] for m in r["messages"]] for r in rows]
    turns_list = [t for t in turns_list if len(t) >= 2]
    cb = []
    for _ in range(args.chat_repeat):
        cb.extend(encode_turns(turns_list, tok, sid))
    chunks.extend(cb)
    print(f"  chats {len(cb)} dialogs {sum(len(x) for x in cb)/1e6:.1f}M tokens", flush=True)

    print("[3/5] NaturalConv 真人闲聊", flush=True)
    nd = naturalconv_dialogs("data/raw/stage5/dialog_release.json")
    nb = encode_turns(nd, tok, sid)
    chunks.extend(nb)
    print(f"  naturalconv {len(nb)} dialogs {sum(len(x) for x in nb)/1e6:.2f}M tokens", flush=True)

    print("[4/5] CPSDD 心理陪伴", flush=True)
    cd = cpsdd_dialogs("data/raw/stage5/train.jsonl")
    db = encode_turns([[t for t in d] for d in cd], tok, sid)
    chunks.extend(db)
    print(f"  cpsdd {len(db)} dialogs {sum(len(x) for x in db)/1e6:.2f}M tokens", flush=True)

    print("[5/5] 中文维基百科正文", flush=True)
    wt = wiki_texts("data/raw/stage5/wikipedia-cn-20230720-filtered.json", args.wiki_chars)
    wb = encode_docs(wt, tok, sid)
    chunks.extend(wb)
    print(f"  wiki {len(wb)} docs {sum(len(x) for x in wb)/1e6:.1f}M tokens", flush=True)

    write_bin(chunks, args.out_prefix)


def build_sft(args):
    out = []
    with open("data/persona/mix2_train.jsonl", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))

    for turns in naturalconv_dialogs("data/raw/stage5/dialog_release.json"):
        msgs = []
        for i, t in enumerate(turns):
            msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
        out.append({"messages": msgs, "source": "naturalconv"})

    rng = random.Random(5150)
    for turns in cpsdd_dialogs("data/raw/stage5/train.jsonl"):
        msgs = []
        for i, t in enumerate(turns):
            role = "user" if i % 2 == 0 else "assistant"
            content = t if role == "user" else _soften(t, rng)
            msgs.append({"role": role, "content": content})
        out.append({"messages": msgs, "source": "cpsdd"})

    os.makedirs(os.path.dirname(args.sft_out), exist_ok=True)
    with open(args.sft_out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"sft -> {args.sft_out} {len(out)} dialogs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-bin", action="store_true")
    ap.add_argument("--build-sft", action="store_true")
    ap.add_argument("--out-prefix", default="data/pretrain3/train")
    ap.add_argument("--sft-out", default="data/persona/mix6_train.jsonl")
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--lccc-tokens", type=int, default=68_000_000)
    ap.add_argument("--chat-repeat", type=int, default=2)
    ap.add_argument("--wiki-chars", type=int, default=190_000_000)
    args = ap.parse_args()
    if args.build_sft:
        build_sft(args)
    if args.build_bin:
        build_bin(args)


if __name__ == "__main__":
    main()
