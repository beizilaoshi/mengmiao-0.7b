"""和训练好的「筑梦喵」聊天。

    python -m mengmiao.chat --ckpt runs/sft/last.pt
    python -m mengmiao.chat --ckpt runs/sft/last.pt --once "在吗"
"""
import argparse
import sys
import time

import torch

from .data import special_ids
from .model import GPT, ModelConfig
from .persona import PERSONA_SYSTEM
from .tokenizer import load_tokenizer


def build_prompt(tok, sid, history, system_prompt):
    ids = [sid["<|bos|>"]]
    if system_prompt:
        ids.append(sid["<|system|>"])
        ids += tok.encode(system_prompt, add_special_tokens=False).ids
        ids.append(sid["<|sep|>"])
    for role, text in history:
        ids.append(sid["<|user|>"] if role == "user" else sid["<|assistant|>"])
        ids += tok.encode(text, add_special_tokens=False).ids
        ids.append(sid["<|sep|>"])
    ids.append(sid["<|assistant|>"])
    return ids


@torch.no_grad()
def stream_reply(model, tok, sid, ids, max_new_tokens=200, temperature=0.8, top_p=0.9,
                 repetition_penalty=1.15, ctx_len=1024, device="cuda"):
    import torch.nn.functional as F

    out = torch.tensor([ids], dtype=torch.long, device=device)
    sep_id, eos_id = sid["<|sep|>"], sid["<|eos|>"]
    printed = ""
    for _ in range(max_new_tokens):
        inp = out[:, -ctx_len:]
        logits, _ = model(inp)
        logits = logits[:, -1, :].float()[0]
        if repetition_penalty != 1.0:
            uniq = torch.unique(out[0])
            logits[uniq] /= repetition_penalty
        logits = logits / max(temperature, 1e-5)
        probs = F.softmax(logits, dim=-1)
        if top_p < 1.0:
            sp, si = probs.sort(descending=True)
            cum = sp.cumsum(dim=-1)
            sp = sp.masked_fill(cum - sp > top_p, 0.0)
            sp = sp / sp.sum()
            nxt = si.gather(-1, torch.multinomial(sp, 1))
        else:
            nxt = torch.multinomial(probs, 1)
        tok_id = int(nxt.item())
        if tok_id in (sep_id, eos_id):
            break
        out = torch.cat([out, nxt.view(1, 1)], dim=1)
        text = tok.decode([tok_id], skip_special_tokens=True)
        if text:
            printed += text
            sys.stdout.write(text)
            sys.stdout.flush()
    print()
    return printed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/sft/last.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--system", default=PERSONA_SYSTEM)
    ap.add_argument("--once", default=None)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = load_tokenizer(args.tokenizer)
    sid = special_ids(tok)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ModelConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model.to(device).eval()
    print(f"[筑梦喵] 已加载 {args.ckpt} | {model.num_params()/1e6:.1f}M 参数 | step {ckpt.get('step')}")

    history = []
    if args.once:
        history.append(("user", args.once))
        ids = build_prompt(tok, sid, history, args.system)
        stream_reply(model, tok, sid, ids, args.max_new_tokens, args.temperature, args.top_p,
                     args.rep_penalty, cfg.max_seq_len, device)
        return

    print("[筑梦喵] 输入 /reset 清空对话，/quit 退出。")
    while True:
        try:
            user = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见喵～")
            break
        if not user:
            continue
        if user in ("/quit", "/exit", "exit", "quit"):
            print("再见喵～要记得回来哦。")
            break
        if user == "/reset":
            history = []
            print("[对话已清空]")
            continue
        history.append(("user", user))
        ids = build_prompt(tok, sid, history, args.system)
        if len(ids) > cfg.max_seq_len - args.max_new_tokens:
            # 太长就丢掉最早的两轮
            while len(ids) > cfg.max_seq_len - args.max_new_tokens and len(history) > 1:
                history = history[2:]
                ids = build_prompt(tok, sid, history, args.system)
        sys.stdout.write("筑梦喵 > ")
        t = time.time()
        reply = stream_reply(model, tok, sid, ids, args.max_new_tokens, args.temperature, args.top_p,
                             args.rep_penalty, cfg.max_seq_len, device)
        history.append(("assistant", reply))
        print(f"  ({time.time()-t:.1f}s)", end="\r")
        print()


if __name__ == "__main__":
    main()
