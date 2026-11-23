"""教她一个具体策略：先接住对方话里的词，再说一句短的。

200M 听不懂整句，但她做得到「复述关键词 + 一句短回应」。
这里造一批这样的对话，专门压掉「自顾自编」的毛病。
"""
import argparse
import json
import os
import random
import re

STEMS = [
    "（轻轻应一声）{k}呀喵……",
    "（歪头）{k}喵……",
    "嗯……{k}啊。",
    "{k}呀……（把尾巴搭过去）",
    "（凑近一点）{k}呢喵。",
    "（耳朵动了动）{k}……人家在听喵。",
    "{k}呀喵，那后来呢？",
    "嗯嗯，{k}喵。",
]

TAILS = [
    "那你现在还好吗？",
    "然后呢，后来怎么样了喵？",
    "听起来有点不容易呀。",
    "人家听着呢，想多听你说两句。",
    "慢慢来吧，不着急喵。",
    "要是难受，就先歇一会儿。",
    "换我可能也会烦喵。",
    "你想怎么处理呀？",
    "先别自己扛着喵。",
    "这事挺磨人的。",
]

NEG = re.compile(r"(累|烦|难受|疼|哭|气|吵|挤|咸|碎|裂|坏|错|忘|丢|迟到|睡不着|上火|磨脚|淋|摔|输了|吵架|失业|被裁|胖|失眠|感冒|发烧|牙疼|掉头发)")
STOP = set("我你他她它的了是在有和就都也很还这那一个不没吗呢啊呀吧喵嘛哦么把被给对从到说想会能要可")


def keyword(sentence):
    """用 jieba 词性标出实词，优先名词，其次动词/形容词；都失败就用句尾字符。"""
    try:
        import jieba.posseg as pseg
    except ImportError:
        return _fallback_keyword(sentence)
    cand = []
    for word, flag in pseg.cut(sentence):
        if len(word) < 2:
            continue
        if flag.startswith(("n", "v", "a")):
            cand.append((word, flag))
    nouns = [w for w, f in cand if f.startswith("n")]
    if nouns:
        return max(nouns, key=len)[:6]
    if cand:
        return cand[-1][0][:6]
    return _fallback_keyword(sentence)


def _fallback_keyword(sentence):
    s = re.sub(r"[，。！？、,.!?~～…\s]", "", sentence)
    s = re.sub(r"^(今天|昨天|刚才|最近|早上|下午|晚上|现在|我|我们|你|他|她)", "", s)
    s = re.sub(r"[了呀啊吧呢哦嘛]+$", "", s)
    s = s.replace("的", "")
    for n in (4, 3, 2):
        for i in range(len(s) - n, -1, -1):
            chunk = s[i:i + n]
            if all(c not in STOP for c in chunk):
                return chunk
    return s[:3] or "这个"


def build(n=4000, seed=99):
    rng = random.Random(seed)
    users = _user_sentences()
    rng.shuffle(users)
    rows = []
    for u in users[:n]:
        k = keyword(u)
        head = rng.choice(STEMS).format(k=k)
        tail = rng.choice(TAILS)
        if NEG.search(u):
            tail = rng.choice([t for t in TAILS if t in ("听起来有点不容易呀。", "这事挺磨人的。",
                                                         "先别自己扛着喵。", "要是难受，就先歇一会儿。",
                                                         "慢慢来吧，不着急喵。")])
        reply = head + tail
        rows.append({"messages": [{"role": "user", "content": u},
                                  {"role": "assistant", "content": reply}]})
    return rows


def _ok_user(t):
    if not (4 <= len(t) <= 35):
        return False
    if re.search(r"[A-Za-z]{2,}", t):
        return False
    if re.search(r"(评价|是什么|为什么|如何|哪些|多少|哪个|是否|属于|定义|区别|原理|系列|公司|品牌|电影|小说|游戏|历史|国家)", t):
        return False
    if re.search(r"(自杀|死|杀|色情|政治|共产党|领导人)", t):
        return False
    return True


def _user_sentences():
    out = []
    for path in ("data/persona/mix20_train.jsonl", "data/persona/mix26_train.jsonl"):
        if not os.path.exists(path):
            continue
        for line in open(path, encoding="utf-8"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for m in row.get("messages", []):
                if m.get("role") == "user":
                    t = (m.get("content") or "").strip()
                    if _ok_user(t):
                        out.append(t)
                    break
    # 再掺一些自己写的日常
    extra = [
        "今天食堂的菜太咸了", "我把杯子打碎了", "早上地铁坐反了方向", "我妈给我寄了一箱橘子",
        "楼下小卖部关门了", "我同学结婚请我去当伴郎", "我把闹钟关了又睡了半小时",
        "冰箱里只剩一个鸡蛋", "我养的多肉长新叶子了", "今天风好大，伞都吹翻了",
        "同事借我的笔一直没还", "手机膜摔裂了一道缝", "阳台上的衣服被雨淋了",
        "我买的新鞋磨脚", "楼下新开了一家面包店", "我把钥匙落在办公室了",
        "今天电梯坏了我爬了十二楼", "我把手机调成静音了", "我今天穿错袜子了",
        "我昨天熬夜看完了那部剧", "今天路上看到一只很胖的猫", "我在等一个很重要的回复",
        "我妈让我周末回家吃饭", "我今天什么都没做成", "我最近老是忘事",
        "我朋友说我不太会聊天", "我想给自己买个礼物", "我讨厌下雨天出门",
    ]
    out.extend(extra)
    # 去重
    seen, uniq = set(), []
    for t in out:
        if t in seen:
            continue
        seen.add(t)
        uniq.append(t)
    return uniq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="data/persona/echo_train.jsonl")
    args = ap.parse_args()
    rows = build(args.n)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} -> {args.out}")
    for r in rows[:8]:
        print("  U:", r["messages"][0]["content"])
        print("  A:", r["messages"][1]["content"])


if __name__ == "__main__":
    main()
