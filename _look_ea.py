import sys
import torch

from mengmiao.chat import build_prompt
from mengmiao.data import special_ids
from mengmiao.model import GPT, ModelConfig
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.tokenizer import load_tokenizer

PROMPTS = [
    "你现在是什么呀？",
    "让我静静，别问了",
    "我好像喜欢上一个人了",
    "钥匙锁车里了怎么办",
    "中国的首都在哪里",
    "我今天好累",
    "陪我发呆一会儿吧",
    "你会一直记得我吗",
]

tok = load_tokenizer("data/tokenizer/char16k.json")
sid = special_ids(tok)
dev = "cuda" if torch.cuda.is_available() else "cpu"

for ck in sys.argv[1:]:
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    cfg = blob["config"]
    cfg = ModelConfig(**cfg) if isinstance(cfg, dict) else cfg
    model = GPT(cfg).to(dev).eval()
    model.load_state_dict(blob["model"])
    print("==", ck, "step", blob.get("step"), "params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6))
    for p in PROMPTS:
        ids = build_prompt(tok, sid, [("user", p)], PERSONA_SYSTEM)
        x = torch.tensor([ids], dtype=torch.long, device=dev)
        out = model.generate_idx(x, max_new_tokens=70, temperature=0.75, top_p=0.9,
                                 repetition_penalty=1.2, eos_id=sid["<|eos|>"],
                                 ctx_len=cfg.max_seq_len, no_repeat_ngram=3)
        text = tok.decode(out[0, len(ids):].tolist()).strip()
        print("  Q:", p)
        print("  A:", text)
