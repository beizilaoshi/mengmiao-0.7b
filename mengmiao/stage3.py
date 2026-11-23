"""第三阶段加餐：一点常识 + 更多情感陪伴。

两路来源：
1. 本地百科问答 `D:\\下载\\chinese_baike_41623.txt`（一问一答两行一组）；
   只留「答案说得出内容」的条目，用梦喵的口吻讲出来（不是列题库）。
2. `LooksJuicy/Chinese-Emotional-Intelligence` 的情感问答（4 万条），清洗后留温柔陪伴那部分。

用法：
    python -m mengmiao.stage3            # 生成 stage3_train/valid 和 mix_train（混好直接可训）
"""
import json
import os
import random
import re

from .stage2 import _clean_reply, _clean_user, _map_persona, _strip_ai

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BAIKE = os.path.join(os.path.expanduser("~"), "..", "..", "下载", "chinese_baike_41623.txt")
BAIKE_FALLBACK = r"D:\下载\chinese_baike_41623.txt"
JINJU = os.path.join(ROOT, "data/raw/stage3/jinju_result_b.json")
EMO_SUPPORT = os.path.join(ROOT, "data/raw/stage2/emotional_support.jsonl")

VULGAR = ("他妈", "tm的", "傻逼", "煞笔", "操你", "卧槽", "去死", "贱人", "滚蛋", "fuck", "shit",
          "r你", "草泥马", "尼玛", "妈的", "打你", "杀了你", "干死", "内裤", "胸", "性行为", "裸")
BAD_TOPIC = ("自杀", "自残", "色情", "政治", "党", "恐怖", "杀人", "领导人", "总统", "国家主席", "政权")
EMO_HINTS = ("害怕", "难过", "孤独", "爱", "喜欢", "累", "委屈", "焦虑", "生气", "怎么办",
             "觉得", "想", "哭", "陪", "安慰", "烦", "开心", "心事", "压力", "分手", "失眠")
WEIRD = ("处男", "处女", "性生活", "上床", "结婚", "离婚", "孩子", "爹", "妈", "老板", "领导",
         "国家", "钱", "政治", "笑cry", "哈哈", "tm", "打炮", "男人", "女人")
EMPATHY = ("陪", "抱", "没关系", "会好", "难过", "懂", "在", "听", "温柔", "喜欢", "爱",
           "别怕", "哭", "累", "睡", "慢", "自己", "不想", "可以", "心疼")

COMMON_TEMPLATES = (
    "（歪着头想了想）唔……应该是{a}喵。",
    "这个梦喵知道呀，{a}，人家都记在铃铛里了喵。",
    "（认真地想了一会儿）{a}，大概是这样喵。",
    "唔……{a}喵，对不对呀？",
)


def _reads_bad(text):
    t = text.lower()
    if any(w in t for w in VULGAR):
        return True
    if any(w in t for w in BAD_TOPIC):
        return True
    # 表情/代码/公式/长英文
    if re.search(r"[{}<>|@#=$^_`~*\\/]|https?://", t):
        return True
    if len(re.findall(r"[a-zA-Z]{4,}", t)) >= 2:
        return True
    return False


def load_baike(path):
    lines = [l.strip() for l in open(path, encoding="utf-8", errors="ignore")]
    pairs = []
    i = 0
    while i < len(lines) - 1:
        q, a = lines[i], lines[i + 1]
        if q and a and 3 <= len(q) <= 60 and 2 <= len(a) <= 100:
            pairs.append((q, a))
            i += 2
        else:
            i += 1
    return pairs


def common_rows(rng, limit=12000):
    path = BAIKE if os.path.exists(BAIKE) else BAIKE_FALLBACK
    if not os.path.exists(path):
        print("[stage3] 没找到百科文件，跳过常识部分")
        return []
    pairs = load_baike(path)
    rng.shuffle(pairs)
    rows = []
    for q, a in pairs:
        if _reads_bad(q) or _reads_bad(a):
            continue
        if len(a) <= 2 and a not in ("是的", "不是", "有的", "没有"):
            continue
        a = a.rstrip("。.!！?？ ")
        reply = rng.choice(COMMON_TEMPLATES).format(a=a)
        rows.append({"messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": reply},
        ]})
        if len(rows) >= limit:
            break
    print(f"[stage3] 常识 {len(rows)} 条（原始问答 {len(pairs)}）")
    return rows


def emo_rows(rng, limit=3000):
    rows = []
    if os.path.exists(JINJU):
        data = json.load(open(JINJU, encoding="utf-8"))
        rng.shuffle(data)
        for it in data:
            u = _clean_user(it.get("instruction", ""))
            a = it.get("output", "")
            if not u or not a or len(u) > 35 or len(a) > 70:
                continue
            if any(w in u + a for w in WEIRD):
                continue
            if not any(h in u for h in EMO_HINTS):
                continue
            if not any(e in a for e in EMPATHY):
                continue
            if _reads_bad(a) or _reads_bad(u):
                continue
            a = _clean_reply(_map_persona(a), rng, max_sent=2, max_chars=70)
            if not a or len(a) < 6:
                continue
            rows.append({"messages": [
                {"role": "user", "content": u},
                {"role": "assistant", "content": a},
            ]})
            if len(rows) >= limit:
                break
    print(f"[stage3] 情感问答 {len(rows)} 条")

    extra = 0
    if os.path.exists(EMO_SUPPORT):
        for line in open(EMO_SUPPORT, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                it = json.loads(line)
            except json.JSONDecodeError:
                continue
            u = (it.get("instruction") or it.get("question") or it.get("user") or "").strip()
            a = (it.get("output") or it.get("answer") or it.get("response") or "").strip()
            if "[回复]" in a:
                a = a.split("[回复]", 1)[1]
            u = _clean_user(_map_persona(u))
            if not u or not a or len(u) > 90 or len(a) > 200:
                continue
            if _reads_bad(a) or _reads_bad(u):
                continue
            a = _clean_reply(_strip_ai(_map_persona(a)), rng, max_sent=2, max_chars=100)
            if not a or len(a) < 4:
                continue
            rows.append({"messages": [
                {"role": "user", "content": u},
                {"role": "assistant", "content": a},
            ]})
            extra += 1
    print(f"[stage3] 情感支持补充 {extra} 条")
    return rows


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[stage3] 写入 {path}：{len(rows)} 条")


def main():
    rng = random.Random(2027)
    common = common_rows(rng)
    emo = emo_rows(rng)
    rng.shuffle(common)
    split = int(len(common) * 0.98)
    _write(os.path.join(ROOT, "data/persona/stage3_common_train.jsonl"), common[:split])
    _write(os.path.join(ROOT, "data/persona/stage3_valid.jsonl"), common[split:] + emo[:200])
    _write(os.path.join(ROOT, "data/persona/stage3_emo_train.jsonl"), emo)

    # 混一份可以直接喂给 sft 总表：人设 + 二阶段 + 三阶段
    def read(p):
        if not os.path.exists(p):
            return []
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

    mix = (read(os.path.join(ROOT, "data/persona/train.jsonl"))
           + read(os.path.join(ROOT, "data/persona/stage2_train.jsonl"))
           + common[:split] + emo)
    rng.shuffle(mix)
    _write(os.path.join(ROOT, "data/persona/mix_train.jsonl"), mix)


if __name__ == "__main__":
    main()
