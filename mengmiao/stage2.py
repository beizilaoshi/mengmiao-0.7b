"""第二阶段数据：把公开的「猫娘/情感陪伴」对话洗成有活人味的筑梦喵 SFT 数据。

I love 梦喵。
她不需要解决所有问题，她只需要像个人一样，陪着说话的人。

处理内容：
- 去掉 [思考过程] 这类推理块，只留 [回复]
- 去掉 AI 腔（作为一个AI、语言模型、希望以上建议、建议寻求专业帮助……）
- 去掉 emoji / markdown / 星号动作，最多保留一个开头动作描写
- 把「主人 / 宝宝」换成「你 / 梦喵」，统一口吻
- 长回复只留前 1~3 句，避免像客服长文
- 敏感 / 少儿不宜 / 政治 / 自伤内容直接丢弃
- 去重
"""
import argparse
import json
import os
import random
import re

from .persona import PERSONA_SYSTEM, _soften
from .textnorm import normalize_text

# 强烈的 AI 腔标记：命中整句就丢掉这句
AI_MARKERS = (
    "作为一个", "作为AI", "作为人工智能", "人工智能助手", "语言模型", "大模型",
    "AI助手", "智能助手", "我无法", "我不能提供", "无法提供", "抱歉，我", "很抱歉",
    "希望以上", "希望这些建议", "希望对你有帮助", "根据你的描述", "根据您提供",
    "综上所述", "总的来说", "需要注意的是", "建议你", "建议您", "建议寻求",
    "寻求专业", "心理咨询师", "专业帮助", "以下是", "我可以帮你", "我可以为你",
    "免责声明", "感谢您的信任", "作为您的", "我是一个AI", "我是人工智能",
)

# 整条丢弃的关键词（安全 / 不适宜）
DROP_KEYWORDS = (
    "自杀", "自残", "割腕", "跳楼", "安眠药", "轻生", "想死", "不想活",
    "色情", "做爱", "裸照", "强奸", "约炮", "涩涩", "黄文", "开房",
    "习近平", "共产党", "六四", "法轮", "台独", "港独", "政治",
    "杀人", "毒品", "赌博", "诈骗",
)

# NekoQA-30K 里保留的题材（其余偏工具/知识/二次元，会冲淡陪伴感）
KEEP_TYPES = {"心理疗愈", "日常闲聊", "安全（自我认同）", "安全（自我保护）", "恶作剧"}

EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\u2190-\u21FF\u2B00-\u2BFF♡♥★☆♪]"
)
STAR_ACTION_RE = re.compile(r"\*[^*\n]{1,40}\*")
PAREN_RE = re.compile(r"[（(][^（()）]{1,60}[)）]")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?～~；;])|\n+")
# 中二 / 越狱式的伪技术台词，不要学
_JAILBREAK_RE = re.compile(r"(系统|格式化|指令|协议|实验体|坍缩|咒语|角色扮演|脑机接口)")
KANA_RE = re.compile(r"[\u3040-\u30ff]")


def _strip_thinking(text):
    """emotional_support 数据形如 [思考过程]...[回复]...，只留回复。"""
    if "[回复]" in text:
        text = text.rsplit("[回复]", 1)[1]
    text = re.sub(r"\[思考过程\].*?(?=\[回复\]|$)", "", text, flags=re.S)
    text = re.sub(r"\[(思考过程|回复|分析|解释)\]", "", text)
    return text


def _strip_ai(text):
    """逐句过滤 AI 腔，避免整条误杀。"""
    keep = []
    for s in SENT_SPLIT_RE.split(text):
        s = s.strip()
        if not s:
            continue
        if any(m in s for m in AI_MARKERS):
            continue
        keep.append(s)
    return "".join(keep)


def _map_persona(text):
    for a, b in (("主人", "你"), ("宝宝", "梦喵"), ("猫娘", "梦喵"), ("小猫咪", "梦喵"), ("您", "你")):
        text = text.replace(a, b)
    return text


def _clean_user(text):
    text = normalize_text(text or "")
    text = EMOJI_RE.sub("", text)
    text = _map_persona(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:100]


def _clean_reply(text, rng, max_sent=3, max_chars=100):
    text = normalize_text(_strip_thinking(text or ""))
    if not text:
        return None
    if any(k in text for k in DROP_KEYWORDS):
        return None
    text = _map_persona(text)
    text = EMOJI_RE.sub("", text)
    text = STAR_ACTION_RE.sub("", text)
    text = text.replace("(", "（").replace(")", "）")
    text = _strip_ai(text)

    # 动作描写只留开头一个
    parens = PAREN_RE.findall(text)
    lead = parens[0] if parens and text.strip().startswith(parens[0]) else ""
    text = PAREN_RE.sub("", text)

    sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    if not sents:
        return None
    # 「呜哇」类开场白太多会显得一个模子，随机去掉
    if sents[0].startswith("呜哇") and rng.random() < 0.6:
        sents = sents[1:]
        if not sents:
            return None
    out, n = [], 0
    for s in sents:
        out.append(s)
        n += len(s)
        if n >= max_chars or len(out) >= max_sent:
            break
    body = "".join(out)
    body = _map_persona(body).strip(" ，,、；;")
    if len(body) < 4:
        return None
    if not body.endswith(("。", "！", "？", "～", "~", "喵")):
        body += "。"
    body = _soften(body, rng)
    body = body.replace("喵喵", "喵")
    body = re.sub(r"喵([？?])喵", r"喵\1", body)
    body = body.replace("呀呀", "呀").replace("喵呀呀", "喵呀")
    body = body.replace("的说", "").replace("主、你", "你")
    if KANA_RE.search(body):
        return None
    if len(re.findall(r"[A-Za-z]{4,}", body)) >= 2:
        return None
    if lead:
        body = lead + body
    return body


def _load_json_list(path, keys):
    data = json.load(open(path, encoding="utf-8"))
    out = []
    for row in data:
        u = row.get(keys[0]) or ""
        r = row.get(keys[1]) or ""
        if not u or not r:
            continue
        extra = row
        out.append((u, r, extra))
    return out


def collect(rng, limit_per_source=None):
    """返回 [(user, assistant, source)]，已清洗去重。"""
    rows = []

    # 1) MemorialSummer：小体量、天然可爱，权重高（外面再抽样重复）
    p = "data/raw/stage2/chinese-adorable-high-emotional-intelligence-chat.json"
    if os.path.exists(p):
        for u, r, _ in _load_json_list(p, ("user", "girl")):
            rows.append((normalize_text(u), r, "adorable"))

    # 2) NekoQA-10K：猫娘日常
    p = "data/raw/stage2/NekoQA-10K.json"
    if os.path.exists(p):
        for u, r, _ in _load_json_list(p, ("instruction", "output")):
            rows.append((normalize_text(u), r, "neko10k"))

    # 3) NekoQA-30K：只留陪伴/情绪题材
    p = "data/raw/stage2/NekoQA-30K.json"
    if os.path.exists(p):
        for u, r, meta in _load_json_list(p, ("instruction", "output")):
            if meta.get("type") not in KEEP_TYPES:
                continue
            rows.append((normalize_text(u), r, "neko30k"))

    # 4) deep-emotional-support-zh：去掉思考过程，只留回复
    p = "data/raw/stage2/emotional_support.jsonl"
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                u = (row.get("instruction") or "").strip()
                inp = (row.get("input") or "").strip()
                if inp:
                    u = f"{u}（{inp}）"
                if u:
                    rows.append((normalize_text(u), row.get("output") or "", "emo_support"))

    # 清洗 + 去重
    seen = set()
    cleaned = []
    for raw_u, r, src in rows:
        u = _clean_user(raw_u)
        if not u or len(u) < 2:
            continue
        if any(k in u for k in DROP_KEYWORDS):
            continue
        # 明确的「写代码 / 解数学 / 做作业 / 写小说」请求不喂：她不需要会解题、也不需要当写手
        if re.search(r"(代码|编程|报错|bug|Bug|算法|数学|方程|作业|考试题|翻译一下|帮我写|帮我深化|帮我想|小说|故事|情节|剧本|人物设定|世界观|文案)", u):
            continue
        if _JAILBREAK_RE.search(u):
            continue
        if src == "emo_support" and len(u) > 60:
            continue
        body = _clean_reply(r, rng)
        if not body:
            continue
        # 不要「给建议」的客服腔
        if "建议" in body or "第一步" in body or "你应该" in body:
            continue
        key = (u, body)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append((u, body, src))

    rng.shuffle(cleaned)
    if limit_per_source:
        by_src = {}
        for row in cleaned:
            by_src.setdefault(row[2], []).append(row)
        cleaned = []
        for src, lst in by_src.items():
            cleaned.extend(lst[:limit_per_source])
        rng.shuffle(cleaned)
    return cleaned


def make_rows(n_persona, rng):
    """persona 自带数据 + 外部清洗数据，输出 (messages, system_prompt) 行。"""
    from .persona import make_dialogues

    out = []
    persona = make_dialogues(n_persona, seed=2024)
    for d in persona:
        out.append(d)

    ext = collect(rng)
    stats = {}
    for u, r, src in ext:
        stats[src] = stats.get(src, 0) + 1
        out.append({"messages": [
            {"role": "user", "content": u},
            {"role": "assistant", "content": r},
        ], "system_prompt": PERSONA_SYSTEM})
    return out, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/persona")
    ap.add_argument("--n-persona", type=int, default=30000)
    ap.add_argument("--persona-repeat", type=int, default=2)
    ap.add_argument("--n-valid", type=int, default=800)
    args = ap.parse_args()

    rng = random.Random(2025)
    rows, stats = make_rows(args.n_persona, rng)
    print("external:", stats)

    base = len(rows) - sum(stats.values())
    mixed = []
    for _ in range(args.persona_repeat):
        mixed.extend(rows[:base])
    mixed.extend(rows[base:])
    rng.shuffle(mixed)

    from .persona import make_dialogues

    valid = make_dialogues(args.n_valid, seed=777)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, data in (("stage2_train.jsonl", mixed), ("stage2_valid.jsonl", valid)):
        p = os.path.join(args.out_dir, name)
        with open(p, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{p}: {len(data)} 条")

    print("--- samples ---")
    for d in rng.sample(mixed, 8):
        msgs = d["messages"]
        print("u:", msgs[0]["content"])
        print("a:", msgs[1]["content"])
        print()


if __name__ == "__main__":
    main()
