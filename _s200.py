import torch

from mengmiao.model import GPT, ModelConfig
from mengmiao.tokenizer import load_tokenizer
from mengmiao.data import special_ids

dev = "cuda"
tok = load_tokenizer("data/tokenizer/char16k.json")
sid = special_ids(tok)
ck = torch.load("runs/pretrain5/best.pt", map_location=dev, weights_only=False)
cfg = ModelConfig(**ck["config"])
model = GPT(cfg).to(dev)
model.load_state_dict(ck["model"])
model.eval()
print("step", ck.get("step"), "params", round(sum(p.numel() for p in model.parameters()) / 1e6, 1))

prompts = ["中国的首都是", "南极和北极", "今天天气真好，我想", "我喜欢上一个人了，但是",
           "月亮离地球大约", "人为什么会难过呢，因为"]
for p in prompts:
    ids = [sid["<|bos|>"]] + tok.encode(p).ids
    idx = torch.tensor([ids], dtype=torch.long, device=dev)
    out = model.generate_idx(idx, max_new_tokens=60, temperature=0.8, top_p=0.9,
                             repetition_penalty=1.1, eos_id=sid["<|eos|>"], ctx_len=cfg.max_seq_len)
    print(f"\n[{p}]\n{tok.decode(out[0].tolist()[len(ids):]).strip()}")
