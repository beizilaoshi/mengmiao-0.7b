"""探针：用 200M 自己的隐状态做「语义最近场景」检索，看可不可用。"""
import re
import torch
import torch.nn.functional as F

from mengmiao.model import GPT, ModelConfig
from mengmiao.situations import SITUATIONS, BOUNDARY
from mengmiao.tokenizer import load_tokenizer
from mengmiao.data import special_ids  # noqa

CKPT = "runs/sft41/best.pt"
PROBES = [
    ("冰箱里只剩一个鸡蛋", "冰箱"),
    ("室友半夜打游戏还开着灯", "室友"),
    ("我妈非让我周末去她家吃饭", "我妈"),
    ("公司楼下新开了家面馆", "楼下"),
    ("我排了两个小时的队才买到", "排队"),
    ("快递被放在门卫那儿了", "快递"),
    ("我养的绿萝蔫了", "花"),
    ("钥匙锁在车里了怎么办", "钥匙"),
    ("房东说不退押金", "房东"),
    ("同事总把他活推给我", "同事"),
]


def hidden(model, ids):
    idx = torch.tensor([ids], dtype=torch.long, device="cuda")
    cos, sin = model.rope(idx.device, torch.float32, idx.shape[1])
    x = model.tok_emb(idx)
    for blk in model.blocks:
        x = blk(x, cos, sin)
    return model.norm_f(x)


def main():
    tok = load_tokenizer("data/tokenizer/char16k.json")
    ck = torch.load(CKPT, map_location="cpu")
    model = GPT(ModelConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.cuda().eval()

    groups = [(w, ans[0]) for w, ans in SITUATIONS]
    keys = ["、".join(w) for w, _ in groups]
    with torch.no_grad():
        kv = [F.normalize(hidden(model, tok.encode(k).ids).mean(dim=1), dim=-1) for k in keys]
        kv = torch.cat(kv, 0)
        for text, want in PROBES:
            q = F.normalize(hidden(model, tok.encode(text).ids).mean(dim=1), dim=-1)
            sims = (q @ kv.T)[0]
            top = torch.topk(sims, 3)
            idxs = top.indices.tolist()
            print(f"{text}  ->  ", " | ".join(
                f"{keys[i][:14]}:{sims[i]:.2f}" for i in idxs))
    print("groups", len(groups))


if __name__ == "__main__":
    main()
