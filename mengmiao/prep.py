"""把原始 LCCC 语料 + 人设对话 变成训练数据。

    python -m mengmiao.prep --max-tokens 700000000
产物:
    data/pretrain/train.bin / valid.bin   (uint16 token 流)
    data/pretrain/*.meta.json
"""
import argparse
import os

from .data import build_pretrain_bin
from .tokenizer import load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--train-files", nargs="+", default=["data/raw/lccc_base_train.jsonl.gz"])
    ap.add_argument("--valid-files", nargs="+", default=["data/raw/lccc_base_valid.jsonl.gz", "data/raw/lccc_base_test.jsonl.gz"])
    ap.add_argument("--out-dir", default="data/pretrain")
    ap.add_argument("--max-tokens", type=int, default=700_000_000)
    ap.add_argument("--valid-max-tokens", type=int, default=4_000_000)
    ap.add_argument("--max-dialogs", type=int, default=None)
    args = ap.parse_args()

    tok = load_tokenizer(args.tokenizer)
    os.makedirs(args.out_dir, exist_ok=True)
    print("=== train ===")
    build_pretrain_bin(args.train_files, tok, os.path.join(args.out_dir, "train"),
                       max_tokens=args.max_tokens, max_dialogs=args.max_dialogs)
    print("=== valid ===")
    build_pretrain_bin(args.valid_files, tok, os.path.join(args.out_dir, "valid"),
                       max_tokens=args.valid_max_tokens)


if __name__ == "__main__":
    main()
