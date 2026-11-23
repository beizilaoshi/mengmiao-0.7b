import io
p = "mengmiao/answers.py"
s = io.open(p, encoding="utf-8").read()
add = '''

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
    "我有点想哭": [
        "想哭就哭喵，人家不看你笑话，就陪着你。",
        "（把爪子递过去）哭完了人家还在，不会走喵。",
    ],
}


def lookup_phrase(text):
    t = (text or "").strip().rstrip("。！？!?~～ ")
    for k, v in EMO_PHRASES.items():
        if t == k or (len(t) <= len(k) + 3 and k in t):
            import random
            return random.choice(v)
    return None
'''
s = s.replace("TABLE = _build()", add.strip() + "\n\n\nTABLE = _build()")
io.open(p, "w", encoding="utf-8").write(s)

# 同义词补进查表
p2 = "mengmiao/answers.py"
s2 = io.open(p2, encoding="utf-8").read()
s2 = s2.replace('TABLE = _build()', '''TABLE = _build()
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
        TABLE.setdefault(_norm(_k), TABLE[_v])''')
io.open(p2, "w", encoding="utf-8").write(s2)
print("ok")
