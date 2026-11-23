"""语义闸门：用 200M 自己的隐状态找「最近的那个场景组」。

关键词表只能匹配字面；用户换个说法（「排了两小时队」「绿萝蔫了」）就漏。
这里把每个场景组的关键词拼成一句话，取模型最后一层隐状态的均值做向量，
再把用户这句话也编码成向量，余弦相似度最高的组就是「她听懂了」。

    idx = SemanticIndex(model, tok)
    ans, score, key = idx.query("室友半夜打游戏还开着灯")
"""
import torch
import torch.nn.functional as F

from .advice import ADVICE
from .situations import BOUNDARY, SITUATIONS

THRESHOLD = 0.62


class SemanticIndex:
    def __init__(self, model, tok, threshold: float = THRESHOLD):
        self.model = model
        self.tok = tok
        self.threshold = threshold
        self.groups = []      # (key_text, answer)
        self.vectors = None
        self._build()

    @torch.no_grad()
    def _hidden(self, text):
        ids = self.tok.encode(text).ids
        if not ids:
            return None
        ids = ids[:64]
        idx = torch.tensor([ids], dtype=torch.long, device=next(self.model.parameters()).device)
        cos, sin = self.model.rope(idx.device, torch.float32, idx.shape[1])
        x = self.model.tok_emb(idx)
        for blk in self.model.blocks:
            x = blk(x, cos, sin)
        x = self.model.norm_f(x)
        return F.normalize(x.mean(dim=1), dim=-1)

    def _build(self):
        rows = []
        for words, answers in SITUATIONS:
            rows.append(("、".join(words), answers[0]))
        for words, answers in BOUNDARY:
            rows.append(("、".join(words), answers[0]))
        for words, answer in ADVICE:
            rows.append(("、".join(words), answer))
        vecs = []
        for key, ans in rows:
            v = self._hidden(key)
            if v is not None:
                vecs.append(v)
                self.groups.append((key, ans))
        if vecs:
            self.vectors = torch.cat(vecs, 0)

    def query(self, text: str):
        if self.vectors is None:
            return None, 0.0, ""
        with torch.no_grad():
            q = self._hidden(text)
            if q is None:
                return None, 0.0, ""
            sims = (q @ self.vectors.T)[0]
            best = int(torch.argmax(sims))
            s = float(sims[best])
        key, ans = self.groups[best]
        if s < self.threshold:
            return None, s, key
        return ans, s, key
