import sys
import torch

from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.model import GPT, ModelConfig
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.tokenizer import load_tokenizer

tok = load_tokenizer("data/tokenizer/char16k.json")
sid = special_ids(tok)
dev = "cuda"

blob = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cfg = blob["config"]
cfg = ModelConfig(**cfg) if isinstance(cfg, dict) else cfg
model = GPT(cfg).to(dev).eval()
model.load_state_dict(blob["model"])

for q in ["中国的首都在哪里", "中国的首都", "一首古诗的作者是李白，那中国首都是"]:
    for i in range(3):
        ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        out = model.generate_idx(x, max_new_tokens=24, temperature=0.75, top_p=0.9,
                                 repetition_penalty=1.2, eos_id=sid["<|eos|>"],
                                 ctx_len=cfg.max_seq_len, no_repeat_ngram=3)
        print(q, "->", tok.decode(out[0, len(ids):].tolist()).strip())
