"""数据流水线：把 LCCC 对话 / 筑梦喵人设对话 变成训练用的 token 流和 SFT 样本。"""
import gzip
import json
import os
import random

import numpy as np

from .textnorm import normalize_dialog


def iter_dialogs(paths, max_dialogs=None):
    """yield 每个对话的轮次列表 list[str]（用户、助手交替，用户先说）。"""
    n = 0
    for p in paths:
        opener = gzip.open if p.endswith(".gz") else open
        with opener(p, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, list):          # LCCC 原始格式：一行一个句子数组
                    turns = obj
                elif isinstance(obj, dict):
                    turns = obj.get("dialog") or obj.get("turns") or []
                else:
                    continue
                if not turns:
                    continue
                turns = normalize_dialog(turns)
                if len(turns) < 2:
                    continue
                yield turns
                n += 1
                if max_dialogs is not None and n >= max_dialogs:
                    return


def special_ids(tok):
    v = tok.get_vocab()
    return {k: v[k] for k in ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|system|>", "<|sep|>"]}


def encode_dialog(turns, tok, sid):
    """一轮对话 -> token ids：<bos><user>..<sep><assistant>..<sep>...<eos>"""
    ids = [sid["<|bos|>"]]
    for i, t in enumerate(turns):
        role = "<|user|>" if i % 2 == 0 else "<|assistant|>"
        ids.append(sid[role])
        ids.extend(tok.encode(t, add_special_tokens=False).ids)
        ids.append(sid["<|sep|>"])
    ids.append(sid["<|eos|>"])
    return ids


def build_pretrain_bin(paths, tok, out_prefix="data/pretrain", max_tokens=None,
                       max_dialogs=None, min_turns=2, max_chars=800, seed=0,
                       batch_dialogs=2000):
    """把所有对话拼成一条 uint16 token 流，训练时随机开窗采样。

    为了快，把一轮轮对话攒成批，用 encode_batch 一次性编码。
    """
    sid = special_ids(tok)
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    total = 0
    kept = 0
    buf = []
    pending = []   # [(turns), ...]
    texts = []     # 摊平后的待编码文本

    def flush():
        nonlocal total, kept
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
            kept += 1
        pending.clear()
        texts.clear()

    for turns in iter_dialogs(paths, max_dialogs):
        if len(turns) < min_turns or sum(len(x) for x in turns) > max_chars:
            continue
        pending.append(turns)
        texts.extend(turns)
        if len(pending) >= batch_dialogs:
            flush()
        if max_tokens and total >= max_tokens:
            break
        if kept and kept % 200000 < batch_dialogs:
            print(f"  encoded {kept} dialogs, {total/1e6:.1f}M tokens", flush=True)
    flush()

    arr = np.concatenate(buf)
    arr.tofile(out_prefix + ".bin")
    meta = {"tokens": int(arr.size), "dialogs": kept, "dtype": "uint16", "vocab_size": tok.get_vocab_size()}
    with open(out_prefix + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"pretrain bin: {out_prefix}.bin  {arr.size/1e6:.1f}M tokens, {kept} dialogs")
    return meta


class TokenStream:
    """随机窗口采样器。"""

    def __init__(self, path, ctx_len, seed=0, align=None):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.ctx = ctx_len
        self.rng = random.Random(seed)
        self.align = align

    def __len__(self):
        return len(self.data) - self.ctx - 1

    def sample(self, batch_size):
        import torch

        n = len(self.data) - self.ctx - 1
        if self.align:
            # 切片化语料：起点对齐到切片边界，窗口永远落在完整的片里
            blocks = max(1, n // self.align)
            idx = [self.rng.randrange(blocks) * self.align for _ in range(batch_size)]
        else:
            idx = [self.rng.randrange(n) for _ in range(batch_size)]
        x = np.stack([self.data[i : i + self.ctx] for i in idx]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.ctx] for i in idx]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


# ---------------- SFT ----------------

def load_sft_jsonl(path):
    """jsonl: {"messages":[{"role":"system|user|assistant","content":"..."}]}"""
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj.get("messages")
            if not msgs:
                continue
            out.append(msgs)
    return out


def encode_messages(msgs, tok, sid, system_prompt=None, max_len=1024):
    """返回 (input_ids, labels)，labels 只在 assistant 内容上有效，其余为 -100。"""
    ids = [sid["<|bos|>"]]
    labels = [-100]
    if system_prompt:
        ids.append(sid["<|system|>"])
        labels.append(-100)
        s = tok.encode(system_prompt, add_special_tokens=False).ids
        ids.extend(s)
        labels.extend([-100] * len(s))
        ids.append(sid["<|sep|>"])
        labels.append(-100)
    for m in msgs:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = (m.get("content") or "").strip()
        if not content:
            continue
        rid = sid["<|user|>"] if role == "user" else sid["<|assistant|>"]
        c = tok.encode(content, add_special_tokens=False).ids
        ids.append(rid)
        labels.append(-100)
        ids.extend(c)
        labels.extend(c if role == "assistant" else [-100] * len(c))
        ids.append(sid["<|sep|>"])
        labels.append(sid["<|sep|>"] if role == "assistant" else -100)
    ids.append(sid["<|eos|>"])
    labels.append(sid["<|eos|>"])
    return ids[:max_len], labels[:max_len]


class SFTDataset:
    """examples 里每一项可以是 messages 列表，也可以是 (messages, system_prompt) 元组。"""

    def __init__(self, examples, tok, sid, system_prompt=None, max_len=1024):
        self.items = []
        self._queue = []
        for ex in examples:
            if isinstance(ex, tuple):
                msgs, sysp = ex
            else:
                msgs, sysp = ex, system_prompt
            ids, labels = encode_messages(msgs, tok, sid, sysp, max_len)
            if any(l != -100 for l in labels) and len(ids) >= 8:
                self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def batch(self, batch_size, rng=None, pad_id=0):
        """按轮无放回抽样：一轮内每条样本只出现一次，抽完再打乱重来。"""
        import torch

        rng = rng or random
        picks = []
        while len(picks) < batch_size:
            if not self._queue:
                self._queue = list(range(len(self.items)))
                rng.shuffle(self._queue)
            picks.append(self._queue.pop())
        maxlen = max(len(self.items[i][0]) for i in picks)
        x = np.full((batch_size, maxlen), pad_id, dtype=np.int64)
        y = np.full((batch_size, maxlen), -100, dtype=np.int64)
        for r, i in enumerate(picks):
            ids, labels = self.items[i]
            x[r, : len(ids)] = ids
            # 语言模型是「用 t 位置的隐状态预测 t+1」，所以标签要左移一位
            nxt = labels[1:]
            y[r, : len(nxt)] = nxt
        return torch.from_numpy(x), torch.from_numpy(y)
