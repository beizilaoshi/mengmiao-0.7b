"""在指定的验证集上算某个 checkpoint 的 loss，用来公平比较不同 run。"""
import sys
import torch

from mengmiao.tokenizer import load_tokenizer
from mengmiao.data import special_ids, load_sft_jsonl, SFTDataset
from mengmiao.model import GPT, preset_config
from mengmiao.persona import PERSONA_SYSTEM
from mengmiao.sft import eval_loss


class Args:
    pass


def main():
    ckpt_path, valid_path = sys.argv[1], sys.argv[2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer("data/tokenizer/char16k.json")
    sid = special_ids(tok)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = preset_config("mengmiao-100m")
    model = GPT(cfg).to(device)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    valid = SFTDataset(load_sft_jsonl(valid_path), tok, sid, PERSONA_SYSTEM, 1024)
    args = Args()
    args.batch_size = 8
    args.max_len = 1024
    args.device = str(device)
    vl = eval_loss(model, valid, args)
    print(f"{ckpt_path} @step {ckpt.get('step')} on {valid_path}: val {vl:.4f} ppl {__import__('math').exp(vl):.3f}")


if __name__ == "__main__":
    main()
