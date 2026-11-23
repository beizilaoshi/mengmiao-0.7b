"""给 webchat.py 加 Qwen 后端（--qwen 底座 + --adapter LoRA）。

    python -X utf8 _patch_qwen.py

所有表闸门/记忆/生活/前端都原样保留，只有「表没命中时的生成」换成 Qwen。
"""
import io
import re

P = "mengmiao/webchat.py"
src = io.open(P, encoding="utf-8").read()


def sub(old, new, count=1):
    global src
    assert old in src, f"anchor not found: {old[:60]!r}"
    src = src.replace(old, new, count)


# 1) 加载器：Qwen + LoRA
sub("""@torch.no_grad()
def generate_tokens(""", '''def load_qwen(base, adapter, device):
    """换思路：底座是已经会说中文的 Qwen，只挂一个 LoRA 学梦喵的说话方式。"""
    from types import SimpleNamespace

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    qtok = AutoTokenizer.from_pretrained(base)
    qmodel = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa")
    if adapter:
        qmodel = PeftModel.from_pretrained(qmodel, adapter)
    qmodel.to(device).eval()
    n_params = sum(p.numel() for p in qmodel.parameters())
    STATE.update(backend="qwen", qtok=qtok, qmodel=qmodel, device=device,
                 cfg=SimpleNamespace(max_seq_len=2048),
                 ckpt=adapter or base, step=0, params=round(n_params / 1e6, 1),
                 memory=Memory(), life=Life())
    print(f"[webchat] qwen {base}" + (f" + lora {adapter}" if adapter else "") +
          f" | {n_params / 1e6:.1f}M | device {device}", flush=True)


@torch.no_grad()
def _qwen_sample(hist, system, max_new, temperature, top_p, rp):
    qm, qtok = STATE["qmodel"], STATE["qtok"]
    msgs = [{"role": "system", "content": system}]
    for r, t in hist[-8:]:
        msgs.append({"role": "user" if r == "user" else "assistant", "content": t})
    text = qtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = qtok(text, return_tensors="pt", add_special_tokens=False).to(STATE["device"])
    out = qm.generate(**enc, max_new_tokens=int(max_new), do_sample=True,
                      temperature=max(temperature, 0.05), top_p=top_p,
                      repetition_penalty=rp, no_repeat_ngram_size=3,
                      pad_token_id=qtok.eos_token_id)
    reply = qtok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return reply.replace("<|im_end|>", "").strip()


def _gen_once(hist, system, ids, max_new, temperature, top_p, rp, ctx_len,
              min_chars=6, stop_chars="。！？"):
    if STATE.get("backend") == "qwen":
        return _qwen_sample(hist, system, max_new, temperature, top_p, rp)
    return _sample_text(ids, max_new, temperature, top_p, rp, ctx_len,
                        min_chars=min_chars, stop_chars=stop_chars)


@torch.no_grad()
def generate_tokens(''')

# 2) /api/info 的参数量
sub('''                "params": round(STATE["model"].num_params() / 1e6, 1),''',
    '''                "params": STATE.get("params") or round(STATE["model"].num_params() / 1e6, 1),''')

# 3) do_POST：qwen 后端不需要自家 tokenizer 的 prompt
sub('''        cfg = STATE["cfg"]
        ids = build_prompt(STATE["tok"], STATE["sid"], hist, system)''',
    '''        cfg = STATE["cfg"]
        if STATE.get("backend") == "qwen":
            ids = []
        else:
            ids = build_prompt(STATE["tok"], STATE["sid"], hist, system)''')

# 4) 生成调用：走 _gen_once
sub('''                        text = _sample_text(
                            ids, max_new, max(temp, 0.3), top_p, rp,
                            cfg.max_seq_len, min_chars=min_chars,
                            stop_chars=stop_chars or "。！？",
                        )''',
    '''                        text = _gen_once(
                            hist, system, ids, max_new, max(temp, 0.3), top_p, rp,
                            cfg.max_seq_len, min_chars=min_chars,
                            stop_chars=stop_chars or "。！？",
                        )''')

# 5) 语义闸门依赖自家模型隐状态，qwen 后端先跳过
sub('''def _semantic_hit(text):''',
    '''def _semantic_hit(text):
    if STATE.get("backend") == "qwen":
        return None''')

# 6) main()：加 --qwen / --adapter
sub('''    ap.add_argument("--no-browser", action="store_true")''',
    '''    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--qwen", default=None, help="用 Qwen 底座（路径），例如 models/qwen2.5-0.5b-instruct")
    ap.add_argument("--adapter", default=None, help="LoRA 适配器目录，例如 runs/qwen_lora1")''')

io.open(P, "w", encoding="utf-8", newline="\n").write(src)
print("patched", P, "chars", len(src))
