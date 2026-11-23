import random

SUF = ["", "呀", "啊", "呢", "喵", "嘛", "呀喵"]
PRE = ["", "那个，", "请问", "你能告诉人家", "简单说说", "老实说，"]

def variants(text, rng, n=5, statement=False):
    stem = text.rstrip("？?。！!～~ ").strip()
    out, seen = [], {text}
    while len(out) < n:
        s = stem + rng.choice(SUF)
        if rng.random() < 0.35:
            s = rng.choice(PRE) + s
        if not statement and rng.random() < 0.55:
            s = s + rng.choice(["？", "?", ""])
        if statement and rng.random() < 0.3:
            s = s + rng.choice(["。", "……", "了"])
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out
