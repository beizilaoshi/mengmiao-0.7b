"""筑梦喵 的 decoder-only Transformer（从零实现，只依赖 PyTorch）。

规模参考: d_model=640, n_layer=14, n_head=10, n_kv_head=5 -> 约 96M 参数。
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# 实测（RTX 5060 / torch 2.11 / bf16）：enable_gqa=True 反而慢（9.2K vs 11.5K tok/s）且多占显存，
# 走 repeat_interleave 更快，所以默认关掉；换卡/换 torch 版本时可以再测一次。
_SDPA_GQA = False


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 640
    n_layer: int = 14
    n_head: int = 10
    n_kv_head: int = 5
    max_seq_len: int = 1024
    dropout: float = 0.0
    tie_weights: bool = True

    @property
    def head_dim(self):
        return self.d_model // self.n_head


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def build_rope_cache(max_seq_len, head_dim, device, base=10000.0, dtype=torch.float32):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, hd/2)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)
    return cos, sin


def apply_rope(x, cos, sin):
    """x: (B, H, T, D); cos/sin: (T, D/2)"""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c = cos[None, None, : x.shape[2], :]
    s = sin[None, None, : x.shape[2], :]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.head_dim = cfg.head_dim
        self.q = nn.Linear(cfg.d_model, cfg.n_head * cfg.head_dim, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.n_kv_head * cfg.head_dim, bias=False)
        self.o = nn.Linear(cfg.n_head * cfg.head_dim, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        start = 0 if cache is None or cache[0] is None else cache[0].shape[2]
        q = self.q(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos[start:start + T], sin[start:start + T])
        k = apply_rope(k, cos[start:start + T], sin[start:start + T])
        if cache is not None:
            # 增量解码：把历史的 k/v 拼在前面，q 只处理新 token
            if cache[0] is not None:
                k_all = torch.cat((cache[0], k), dim=2)
                v_all = torch.cat((cache[1], v), dim=2)
            else:
                k_all, v_all = k, v
            cache[0], cache[1] = k_all, v_all
            k, v = k_all, v_all
        gqa = self.n_kv_head != self.n_head
        if gqa and not _SDPA_GQA:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            gqa = False
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=(T > 1 and start == 0),
            dropout_p=self.dropout if self.training else 0.0,
            enable_gqa=gqa,
        )
        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.o(out)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        hidden = int(cfg.d_model * 8 / 3)
        hidden = ((hidden + 63) // 64) * 64  # 对齐到 64
        self.w1 = nn.Linear(cfg.d_model, hidden, bias=False)  # gate
        self.w3 = nn.Linear(cfg.d_model, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, cfg.d_model, bias=False)  # down

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.n2 = RMSNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache=cache)
        x = x + self.mlp(self.n2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self._rope = None

        self.apply(self._init_weights)
        # 残差投影按层数缩放，训练更稳
        for name, p in self.named_parameters():
            if name.endswith(("o.weight", "w2.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def rope(self, device, dtype, seq_len):
        if (
            self._rope is None
            or self._rope[0].device != device
            or self._rope[0].dtype != dtype
            or self._rope[0].shape[0] < seq_len
        ):
            cos, sin = build_rope_cache(self.cfg.max_seq_len, self.cfg.head_dim, device, dtype=dtype)
            self._rope = (cos, sin)
        return self._rope

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, caches=None):
        B, T = idx.shape
        assert T <= self.cfg.max_seq_len, f"seq len {T} > {self.cfg.max_seq_len}"
        cos, sin = self.rope(idx.device, torch.float32, T + (0 if not caches or caches[0][0] is None else caches[0][0].shape[2]))
        x = self.tok_emb(idx)
        for i, blk in enumerate(self.blocks):
            x = blk(x, cos, sin, cache=None if caches is None else caches[i])
        x = self.norm_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
        )
        return logits, loss

    @torch.no_grad()
    def _pick_next(self, logits_last, out, temperature, top_p, repetition_penalty, no_repeat_ngram):
        logits = logits_last.float().clone()
        if repetition_penalty != 1.0:
            for b in range(out.size(0)):
                uniq = torch.unique(out[b])
                logits[b, uniq] /= repetition_penalty
        if no_repeat_ngram and out.size(1) >= no_repeat_ngram:
            n = no_repeat_ngram
            for b in range(out.size(0)):
                seq = out[b].tolist()
                banned = set()
                for i in range(len(seq) - n + 1):
                    prefix = tuple(seq[i:i + n - 1])
                    if prefix == tuple(seq[len(seq) - (n - 1):]):
                        banned.add(seq[i + n - 1])
                if banned:
                    logits[b, list(banned)] = -float("inf")
        logits = logits / max(temperature, 1e-5)
        probs = F.softmax(logits, dim=-1)
        if top_p < 1.0:
            sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
            cum = sorted_probs.cumsum(dim=-1)
            mask = cum - sorted_probs > top_p
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            next_tok = torch.multinomial(sorted_probs, 1)
            return sorted_idx.gather(-1, next_tok)
        return torch.multinomial(probs, 1)

    @torch.no_grad()
    def generate_idx(self, idx, max_new_tokens=256, temperature=0.8, top_p=0.9,
                     repetition_penalty=1.1, eos_id=None, ctx_len=None,
                     no_repeat_ngram=3):
        """增量生成：能放下 KV cache 时走 cache（每步只算一个新 token），否则退回整段重算。

        no_repeat_ngram: 禁止最近 n-gram 原样重复，专治「是是是」「我们一起我们一起」。
        """
        ctx_len = ctx_len or self.cfg.max_seq_len
        out = idx
        # 实测（RTX 5060 / 单条生成）：KV cache 反而更慢（39 vs 57 tok/s），
        # 因为每步的 Python 开销和 repeat_interleave 占了主导，所以默认走整段重算。
        # forward(caches=...) 仍保留，需要时（大 prompt/批量）可以显式启用。
        for _ in range(max_new_tokens):
            logits, _ = self(out[:, -ctx_len:])
            next_tok = self._pick_next(logits[:, -1, :], out, temperature, top_p,
                                       repetition_penalty, no_repeat_ngram)
            out = torch.cat([out, next_tok], dim=1)
            if eos_id is not None and (next_tok == eos_id).all():
                break
        return out


def preset_config(name="mengmiao-100m"):
    presets = {
        "mengmiao-100m": dict(vocab_size=16384, d_model=768, n_layer=14, n_head=12, n_kv_head=4, max_seq_len=1024),
        "mengmiao-200m": dict(vocab_size=16384, d_model=896, n_layer=20, n_head=16, n_kv_head=4, max_seq_len=1024),
        "mengmiao-500m": dict(vocab_size=16384, d_model=1280, n_layer=24, n_head=16, n_kv_head=4, max_seq_len=1024),
        "mengmiao-700m": dict(vocab_size=16384, d_model=1632, n_layer=24, n_head=16, n_kv_head=4, max_seq_len=1024),
        "mengmiao-96m": dict(vocab_size=16384, d_model=640, n_layer=14, n_head=10, n_kv_head=5, max_seq_len=1024),
        "mengmiao-40m": dict(vocab_size=16384, d_model=512, n_layer=8, n_head=8, n_kv_head=4, max_seq_len=768),
        "mengmiao-12m": dict(vocab_size=16384, d_model=384, n_layer=6, n_head=6, n_kv_head=3, max_seq_len=512),
    }
    return ModelConfig(**presets[name])


def enable_grad_checkpoint(model):
    """用重算换显存：给每个 Block 的 forward 套一层 checkpoint。

    0.5B 在 8GB 卡上必须开：不开时激活把显存吃满，只能 bs=1（约 800 tok/s）；
    开了之后 bs=16 还能剩 5GB，速度回到 6~8K tok/s。

    注意只替换 forward 函数、不改模块结构 —— 这样 state_dict 的键名和原来一模一样，
    存出来的 best.pt 还能被普通推理代码直接加载。
    """
    from torch.utils.checkpoint import checkpoint

    for blk in model.blocks:
        orig = blk.forward

        def _fwd(x, cos, sin, cache=None, _orig=orig):
            return checkpoint(_orig, x, cos, sin, cache, use_reentrant=False)

        blk.forward = _fwd
    return model
