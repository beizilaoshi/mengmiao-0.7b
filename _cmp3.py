"""三方对比：sft26 / entity_anchor / boundary_grounded 在新题上的表现。"""
import torch
from mengmiao.model import GPT, ModelConfig
from mengmiao.tokenizer import load_tokenizer
from mengmiao.data import special_ids
from mengmiao.chat import build_prompt
from mengmiao.persona import PERSONA_SYSTEM

CKPTS = [
    ("sft26", "runs/sft26/best.pt"),
    ("anchor", "runs/trial_entity_anchor_20261103/best.pt"),
    ("bg", "runs/trial_boundary_grounded_20261103/best.pt"),
]
BOUNDARY = ["我现在有点烦，你先别问了", "让我一个人待会儿，别管我", "我不想说这个，别追问了",
            "别劝我，我就想抱怨两句", "我哭一会，你别出声"]
GROUNDED = ["领导今天又把我叫去训了半小时", "我妈非得让我周末回家相亲", "楼下装修吵了一上午",
            "我点的外卖送到的时候已经凉了", "手机掉地上屏幕裂了"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = load_tokenizer("data/tokenizer/char16k.json")
sid = special_ids(tok)

def load(p):
    ck = torch.load(p, map_location=dev, weights_only=False)
    cfg = ModelConfig(**ck["config"])
    m = GPT(cfg).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m, cfg

@torch.no_grad()
def say(m, cfg, q):
    ids = build_prompt(tok, sid, [("user", q)], PERSONA_SYSTEM)
    out = m.generate_idx(torch.tensor([ids], dtype=torch.long, device=dev),
                         max_new_tokens=70, temperature=0.75, top_p=0.9,
                         repetition_penalty=1.2, eos_id=sid["<|eos|>"],
                         ctx_len=cfg.max_seq_len, no_repeat_ngram=3)
    return tok.decode(out[0][len(ids):].tolist(), skip_special_tokens=True).strip()

for name, path in CKPTS:
    m, cfg = load(path)
    print("=" * 12, name)
    for q in BOUNDARY + GROUNDED:
        print(f"  U: {q}\n  A: {say(m, cfg, q)}")
    del m
    torch.cuda.empty_cache()
