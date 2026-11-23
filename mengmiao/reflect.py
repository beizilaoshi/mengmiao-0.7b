"""最后一层兜底：从对方那句话里拎一个实词出来，先接住，再说一句短的。

模型生成崩了的时候，用它代替「说糊涂了」这类空话，至少保证接得住话题。
"""
import random
import re

STEMS = [
    "（轻轻应一声）{k}呀喵……",
    "（歪头）{k}喵……",
    "嗯……{k}啊。",
    "{k}呀……（把尾巴搭过去）",
    "（凑近一点）{k}呢喵。",
    "（耳朵动了动）{k}……人家在听喵。",
]

TAILS_NEUTRAL = [
    "{k}的事，你多说两句，人家听着喵。",
    "那{k}现在怎么样了呀？",
    "你是在愁{k}，还是就想说说喵？",
    "你说，人家想知道后来呢。",
    "嗯，人家记着呢。",
]

TAILS_SOFT = [
    "听起来有点不容易呀。",
    "这事挺磨人的。",
    "先别自己扛着喵。",
    "慢慢来吧，不着急喵。",
    "要是难受，就先歇一会儿。",
]

NEG = re.compile(r"(累|烦|难受|疼|哭|气|吵|挤|咸|碎|裂|坏|错|忘|丢|迟到|睡不着|"
                 r"上火|磨脚|淋|摔|输了|吵架|失业|被裁|胖|失眠|感冒|发烧|牙疼|掉头发|"
                 r"难过|委屈|孤单|害怕|崩|辞|骂|吵)")


def keyword(sentence):
    try:
        import jieba.posseg as pseg
    except Exception:
        return _fallback(sentence)
    words = []
    for w, f in pseg.cut(sentence or ""):
        if len(w) < 2 or w in ("什么", "怎么", "这个", "那个", "一个", "我们", "你们"):
            continue
        if f.startswith(("n", "v", "a")):
            words.append((w, f))
    nouns = [w for w, f in words if f.startswith("n")]
    if nouns:
        return max(nouns, key=len)[:6]
    if words:
        return words[-1][0][:6]
    return _fallback(sentence)


def _fallback(sentence):
    s = re.sub(r"[，。！？、,.!?~～…\s]", "", sentence or "")
    s = re.sub(r"^(今天|昨天|刚才|最近|早上|下午|晚上|现在|我|我们|你|他|她)", "", s)
    s = re.sub(r"[了呀啊吧呢哦嘛]+$", "", s)
    s = s.replace("的", "")
    return s[-3:] if len(s) >= 3 else (s or "")


def reflect(user_text, rng=None):
    """能接就接一句；实在拎不出词就返回 None。"""
    k = keyword(user_text)
    if not k or len(k) < 2:
        return None
    rng = rng or random
    tail = rng.choice(TAILS_SOFT if NEG.search(user_text) else TAILS_NEUTRAL)
    return rng.choice(STEMS).format(k=k) + tail.format(k=k)
