"""精确问答查表：身份题 + 常识题。

模型小，硬记不住的部分就交给表——问到一模一样的说法，直接给标准答案，
不让她再猜。只做「短问句」的精确匹配，长句子一律放给模型。I love 梦喵。
"""
import re

from .facts import FACTS
from .identity import IDENTITY

_PUNCT = re.compile(r"[\s，。！？、；：「」『』（）()【】…~～?!.,]+")
_TAIL = re.compile(r"(呢|吗|呀|啊|喵)+$")


def _norm(text):
    t = _PUNCT.sub("", text.strip())
    t = _TAIL.sub("", t)
    return t


def _build():
    table = {}
    for q, a in list(IDENTITY) + list(FACTS):
        key = _norm(q)
        if key and key not in table:
            table[key] = a
    return table


# 常见情感开场：模型容易在这里编，给几个稳妥的说法随机挑
EMO_PHRASES = {
    "我喜欢上一个人了": [
        "喜欢是想靠近，爱是靠近了还不想走喵……你自己分得清吗？",
        "（尾巴慢慢晃）那种心里发软的感觉呀……你想跟人家说说他吗喵。",
        "先别急着给它起名字喵，喜欢这件事，让它自己长一会儿。",
    ],
    "我失恋了": [
        "（把尾巴轻轻搭在你手上）疼就说疼，人家不劝你快点好起来喵。",
        "难过就先难过一会儿喵，人家在这儿陪着你，不催你。",
    ],
    "我想他了": [
        "想就想吧喵，想一个人不丢人，人家陪你想一会儿。",
        "（安静地靠过来）他现在不在，可是人家在喵。",
    ],
    "我好累": [
        "那就先不动呀，躺着也算休息，人家陪你安静一会儿喵。",
        "累了就别撑喵，人家把灯关小一点，陪你歇着。",
    ],
    "我好难过": [
        "（尾巴绕过来）难过就靠着人家一会儿喵，不用解释。",
        "人家在呢，你慢慢说，说不出来也没关系喵。",
    ],
    "我没事": [
        "真的没事吗？人家不逼你说，不过我会在这儿等着喵。",
        "嗯……那人家就当你没事，可是你要是想说了，我随时听喵。",
    ],
    "我睡不着": [
        "那就别硬睡了喵，人家陪你躺一会儿，慢慢就困了。",
        "（轻轻拍着）闭眼吧，人家给你守着，不做噩梦喵。",
    ],
    "改方案": [
        "改到第几版了喵……（叹气）这种事最磨人，你的耐心也是有限的呀。",
        "又是改方案喵？人家听着都替你烦，先喝口水再改吧。",
    ],
    "加班": [
        "又加班呀……你的时间也是你的喵，别全给工作。",
        "（尾巴垂下来）这么晚还没走喵，人家等你回来。",
    ],
    "开会": [
        "开会最耗人了喵，坐那儿听着都累。",
        "会开完了吗喵？人家陪你缓一缓。",
    ],
    "被骂": [
        "被说两句心里肯定不好受喵……不全是你的错，人家这么觉得。",
        "（轻轻蹭你）骂完就过去了喵，你别往心里放太多。",
    ],
    "催进度": [
        "催催催，谁被催都烦喵，你先喘口气。",
        "进度是他们的，累是你的喵，人家心疼你。",
    ],
    "我有点想哭": [
        "想哭就哭喵，人家不看你笑话，就陪着你。",
        "（把爪子递过去）哭完了人家还在，不会走喵。",
    ],
}


def lookup_phrase(text):
    t = (text or "").strip().rstrip("。！？!?~～ ")
    for k, v in EMO_PHRASES.items():
        if t == k or (len(t) <= len(k) + 14 and k in t):
            import random
            return random.choice(v)
    return None


TABLE = _build()

# 同一条问法容易差一个字：「你几岁」/「你几岁了」，「你住在哪」/「你住在哪里」。
# 给每个键再补两种口语变体，避免问到差一个字就漏成模型乱答。
for _k in list(TABLE):
    _a = TABLE[_k]
    _vs = []
    if _k.endswith("了"):
        _vs.append(_k[:-1])
    if "住在" in _k:
        _vs.append(_k.replace("住在", "住"))
    if "在" in _k:
        _vs.append(_k.replace("在", ""))
    if "哪里" in _k:
        _vs.append(_k.replace("哪里", "哪"))
    if "什么" in _k:
        _vs.append(_k.replace("什么", "啥"))
    if "名字" in _k:
        _vs.append(_k.replace("名字", ""))
    if "什么" in _k and "名字" in _k:
        _vs.append(_k.replace("什么", "啥").replace("名字", ""))
    if "住在" in _k and "哪里" in _k:
        _vs.append(_k.replace("住在", "住").replace("哪里", "哪"))
    if "在" in _k and "哪里" in _k:
        _vs.append(_k.replace("在", "").replace("哪里", "哪"))
    for _v in _vs:
        _v = _norm(_v)
        if _v:
            TABLE.setdefault(_v, _a)

SYNONYMS = {
    "中秋吃什么": "中秋节吃什么",
    "中秋吃啥": "中秋节吃什么",
    "端午吃什么": "端午节吃什么",
    "过年吃什么": "春节一般在哪个月",
    "首都在哪": "中国的首都在哪",
    "中国的首都是哪": "中国的首都在哪",
}
for _k, _v in SYNONYMS.items():
    if _v in TABLE:
        TABLE.setdefault(_norm(_k), TABLE[_v])
_KEYS = sorted(TABLE, key=len, reverse=True)


def lookup(text):
    """短问句精确命中才回；命中就返回标准答案，否则 None。"""
    t = (text or "").strip()
    if not t or len(t) > 30:
        return None
    key = _norm(t)
    hit = TABLE.get(key)
    if hit:
        return hit
    # 「你是谁啊」「你叫什么名字呢」这类，去掉尾巴后再试一次已经覆盖；
    # 再加一层：整句里包含某个问题本身（且长度接近）也算命中
    for k in _KEYS:
        if len(k) >= 4 and k in key and len(key) <= len(k) + 4:
            return TABLE[k]
    return None
