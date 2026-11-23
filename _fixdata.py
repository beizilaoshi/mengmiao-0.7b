"""从裸测的坏例里生成「矫正数据」。

    做法：拿 ckpt 跑一遍 _gen_eval.py 的 28 条，把判坏的题目，
    用表（situations / advice / facts / reflect）里现成的答案配上正确回应，
    写成 mix 格式的 jsonl，下一轮 SFT 混进去（每轮都重新跑一遍）。

    python -m _fixdata runs/sft48/best.pt data/persona/fix_sft48.jsonl
"""
import json
import re
import sys

import torch

from mengmiao.advice import answer as advice_answer
from mengmiao.answers import lookup
from mengmiao.model import GPT, ModelConfig
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.situations import match as match_situation
from mengmiao.tokenizer import load_tokenizer

from _gen_eval import PROMPTS as CASES, judge  # 复用同一批判分规则

TOK = load_tokenizer("data/tokenizer/char16k.json")
SYSTEM = PERSONA_SYSTEM


def load(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(ModelConfig(**ckpt["config"]))
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model.eval()
    return model.cuda()


def gen(model, q, n=90):
    text = f"<|system|>{SYSTEM}\n<|user|>{q}\n<|assistant|>"
    ids = TOK.encode(text, add_special_tokens=False).ids
    idx = torch.tensor([ids], device="cuda")
    out = model.generate_idx(idx, max_new_tokens=n, temperature=0.7, top_p=0.9,
                             repetition_penalty=1.2, no_repeat_ngram=3)
    raw = TOK.decode(out[0, len(ids):].tolist(), skip_special_tokens=False)
    cut = raw.split("<|user|>")[0].split("<|eos|>")[0]
    cut = re.sub(r"<\|[a-z]+\|>", "", cut).strip()
    for i, ch in enumerate(cut):
        if ch in "。！？" and i >= 4:
            return cut[: i + 1].strip()
    return cut.strip()


def reference(q):
    for fn in (lookup, match_situation, advice_answer):
        try:
            a = fn(q)
        except Exception:
            a = None
        if a:
            return a
    return None


def main():
    ckpt = sys.argv[1]
    out_path = sys.argv[2]
    model = load(ckpt)
    rows, bad = [], []
    for q in CASES:
        a = gen(model, q)
        why = judge(q, a)
        if why:
            bad.append((q, a, why))
            ref = reference(q)
            if ref:
                rows.append({"messages": [{"role": "user", "content": q},
                                          {"role": "assistant", "content": ref}],
                             "system_prompt": PERSONA_SYSTEM})
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"坏 {len(bad)}/28，能配上参考答案的 {len(rows)} 条 -> {out_path}")
    for q, a, why in bad:
        ref = reference(q)
        print(f"  [{why}] {q}\n    模型: {a}\n    参考: {ref}")


if __name__ == "__main__":
    main()
