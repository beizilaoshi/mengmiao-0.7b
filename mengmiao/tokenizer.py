"""从零训练分词器（中文口语语料专用）。

两种模式:
  char  —— 字符级 BPE（SentencePiece 风格，Metaspace）。中文基本 1 字 1 token，推荐。
  byte  —— byte-level BPE（GPT-2 风格）。任何字符都能编码，但中文约 2 token/字。

用法:
    python -m mengmiao.tokenizer --mode char --files data/raw/lccc_base_train.jsonl.gz \
        --out data/tokenizer/char16k.json --max-lines 400000
"""
import argparse
import collections
import gzip
import json
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .textnorm import normalize_text

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|sep|>",
    "<|unk|>",
]


def iter_texts(path, max_lines=None):
    """把 jsonl(.gz) 里的每一轮对话句子摊平成规范化文本行。"""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines is not None and i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, list):
                turns = obj
            elif isinstance(obj, dict):
                turns = obj.get("dialog") or obj.get("turns") or []
            else:
                continue
            for t in turns:
                if isinstance(t, str) and t.strip():
                    yield normalize_text(t)


def top_chars(paths, n_chars=8000, max_lines_per_file=None):
    """统计语料里最高频的字符，作为 BPE 的初始字母表（保证常见汉字一个 token）。"""
    counter = collections.Counter()
    for p in paths:
        for text in iter_texts(p, max_lines_per_file):
            counter.update(text)
    chars = [c for c, _ in counter.most_common() if c not in ("\n", "\r", "\t", "\u3000")]
    chars = chars[:n_chars]
    # 补上所有可见 ASCII，防止生僻英文词变成 unk
    for i in range(32, 127):
        c = chr(i)
        if c not in chars:
            chars.append(c)
    return chars


def train_char_bpe(paths, out_path, vocab_size=16384, max_lines_per_file=None, n_chars=8000):
    print("counting chars ...", flush=True)
    alphabet = top_chars(paths, n_chars, max_lines_per_file)
    print(f"initial alphabet: {len(alphabet)} chars", flush=True)

    tok = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="never")
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=alphabet,
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(
        (t for p in paths for t in iter_texts(p, max_lines_per_file)), trainer=trainer
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok.save(out_path)
    print(f"saved tokenizer -> {out_path}  vocab={tok.get_vocab_size()}")
    return tok


def train_byte_bpe(paths, out_path, vocab_size=16384, max_lines_per_file=None):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[t for t in SPECIAL_TOKENS if t != "<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )
    tok.train_from_iterator(
        (t for p in paths for t in iter_texts(p, max_lines_per_file)), trainer=trainer
    )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok.save(out_path)
    print(f"saved tokenizer -> {out_path}  vocab={tok.get_vocab_size()}")
    return tok


def load_tokenizer(path):
    return Tokenizer.from_file(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", default="data/tokenizer/char16k.json")
    ap.add_argument("--mode", default="char", choices=["char", "byte"])
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--n-chars", type=int, default=8000)
    args = ap.parse_args()
    if args.mode == "char":
        train_char_bpe(args.files, args.out, args.vocab_size, args.max_lines, args.n_chars)
    else:
        train_byte_bpe(args.files, args.out, args.vocab_size, args.max_lines)


if __name__ == "__main__":
    main()
