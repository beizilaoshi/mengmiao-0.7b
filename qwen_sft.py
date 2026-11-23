"""Qwen2.5-1.5B-Instruct + LoRA 浜鸿寰皟锛堟崲鎬濊矾锛氫笉鍐嶄粠闆惰灏忔ā鍨嬶級銆?
    python -X utf8 -m qwen_sft --epochs 2 --lr 1e-4 --out runs/qwen_lora1

鎬濊矾锛氬簳搴ф湰鏉ュ氨浼氫腑鏂囷紝鎴戜滑鍙暀瀹冦�屾ⅵ鍠垫�庝箞璇磋瘽銆嶃�?"""
import argparse
import json
import math
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from mengmiao.persona import PERSONA_SYSTEM

BASE = "models/qwen2.5-0.5b-instruct"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_rows(path, limit=None):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if limit:
        rows = rows[:limit]
    return rows


def to_ids(tok, rec, max_len):
    msgs = rec.get("messages") or []
    system = rec.get("system_prompt") or PERSONA_SYSTEM
    user = next((m["content"] for m in msgs if m.get("role") == "user"), None)
    asst = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
    if not user or not asst or len(user) > 300 or len(asst) > 600:
        return None
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pids = tok(prompt, add_special_tokens=False).input_ids
    aids = tok(asst + tok.eos_token, add_special_tokens=False).input_ids
    ids = (pids + aids)[:max_len]
    labels = ([-100] * len(pids) + aids)[:max_len]
    if sum(1 for l in labels if l != -100) < 4:
        return None
    return ids, labels


def pad(batch, pad_id):
    n = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, (ids_i, lab_i) in enumerate(batch):
        ids[i, :len(ids_i)] = torch.tensor(ids_i)
        lab[i, :len(lab_i)] = torch.tensor(lab_i)
        att[i, :len(ids_i)] = 1
    return ids, lab, att


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--data", default="data/persona/mix20_train.jsonl")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="runs/qwen_lora1")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--no-gckpt", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    BASE_USED = args.base
    tok = AutoTokenizer.from_pretrained(BASE_USED)
    model = AutoModelForCausalLM.from_pretrained(BASE_USED, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    if not args.no_gckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
                      bias="none", task_type="CAUSAL_LM", target_modules=TARGETS)
    model = get_peft_model(model, lora)
    model.to("cuda")
    model.print_trainable_parameters()

    rows = load_rows(args.data, args.limit or None)
    data = []
    for r in rows:
        x = to_ids(tok, r, args.max_len)
        if x:
            data.append(x)
    print(f"usable rows {len(data)}/{len(rows)}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.01)
    steps_per_epoch = math.ceil(len(data) / (args.bs * args.accum))
    total = int(steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(total, 1),
                                                pct_start=0.03)
    pad_id = tok.pad_token_id or tok.eos_token_id
    rng = random.Random(2026)
    step = 0
    t0 = time.time()
    model.train()
    for ep in range(int(math.ceil(args.epochs))):
        order = list(range(len(data)))
        rng.shuffle(order)
        for i in range(0, len(order) - args.bs * args.accum + 1, args.bs * args.accum):
            chunk = [data[j] for j in order[i:i + args.bs * args.accum]]
            opt.zero_grad(set_to_none=True)
            buf = []
            for ids_i, lab_i in chunk:
                buf.append((ids_i, lab_i))
                if len(buf) == args.bs:
                    ids, lab, att = pad(buf, pad_id)
                    ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
                    out = model(input_ids=ids, attention_mask=att, labels=lab)
                    (out.loss / args.accum).backward()
                    buf = []
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                el = time.time() - t0
                print(f"step {step}/{total} | loss {out.loss.item():.4f} | lr {sched.get_last_lr()[0]:.2e} | {el:.0f}s", flush=True)
            if step % 200 == 0:
                model.save_pretrained(args.out)
                print(f"saved adapter -> {args.out}", flush=True)
            if step >= total:
                break
        if step >= total:
            break
    model.save_pretrained(args.out)
    print(f"done -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
