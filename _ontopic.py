"""衡量「答非所问」比例：抽样真实用户话，生成回复，看是否接住话题。"""
import argparse, json, random, re
import torch
from mengmiao.tokenizer import load_tokenizer
from mengmiao.data import special_ids, load_sft_jsonl
from mengmiao.model import GPT, preset_config
from mengmiao.chat import build_prompt
from mengmiao.persona import PERSONA_SYSTEM

STOP = set("你 我 他 她 它 的 了 是 在 有 和 就 都 也 很 不 吗 呢 吧 啊 呀 喵 哦 嗯 那 这 个 什么 怎么 一下 现在 今天 时候 一个 我们 你们 他们 自己 觉得 说 想 要 会 能 可以 还是 因为 所以 但是 然后 而且".split())


def bigrams(text):
    cs = [c for c in re.findall(r"[\u4e00-\u9fff]", text)]
    out = set()
    for i in range(len(cs) - 1):
        g = cs[i] + cs[i + 1]
        if g in STOP or cs[i] in STOP or cs[i + 1] in STOP:
            continue
        out.add(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/sft18/best.pt")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = preset_config("mengmiao-100m")
    model = GPT(cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    tok = load_tokenizer("data/tokenizer/char16k.json")
    sid = special_ids(tok)
    rows = load_sft_jsonl("data/persona/stage2_valid.jsonl")
    random.seed(7)
    picked = []
    for r in rows:
        msgs = r[0] if isinstance(r, tuple) else r
        for i, m in enumerate(msgs):
            if m["role"] == "user" and 6 <= len(m["content"]) <= 40 and i + 1 < len(msgs):
                picked.append(m["content"])
    random.shuffle(picked)
    picks = picked[: args.n]
    ok = 0
    bad = []
    with torch.no_grad():
        for q in picks:
            ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
            idx = torch.tensor([ids], dtype=torch.long, device=dev)
            out = model.generate_idx(idx, max_new_tokens=64, temperature=0.75, top_p=0.9,
                                     repetition_penalty=1.2, eos_id=sid["<|eos|>"],
                                     ctx_len=cfg.max_seq_len, no_repeat_ngram=3)
            txt = tok.decode(out[0, idx.size(1):].tolist(), skip_special_tokens=True).strip()
            shared = bigrams(q) & bigrams(txt)
            if shared:
                ok += 1
            else:
                bad.append((q, txt))
    print(f"ckpt={args.ckpt} n={len(picks)} 接住话题={ok} 答非所问={len(bad)} 比例={ok/len(picks):.1%}")
    for q, t in bad[:12]:
        print("  Q:", q)
        print("  A:", t)


if __name__ == "__main__":
    main()
