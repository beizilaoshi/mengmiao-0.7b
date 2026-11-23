# I love 梦喵
"""第四阶段语料：生活常识 / 社会常识 / 三观。

知乎问答（tigerbot 10k、zhihu_26k、zhihu_qa）里大量是「怎么看待 XX」这类生活经验，
正是她「像个活人」需要的底料；但原答案又长又爱列条目，所以这里只留：
一两个短句、有具体判断、不喊口号、不含广告与政治的回答。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re

from .persona import PERSONA_SYSTEM, _decorate, _soften
from .stage2 import DROP_KEYWORDS, EMOJI_RE, _clean_user, _map_persona, _strip_ai
from .textnorm import normalize_text

ZHIHU_DIR = "data/raw/stage4"

BAD_Q = re.compile(
    r"(政治|国家|政府|党|主席|总统|领导人|战争|台湾|香港|西藏|新疆|体制|投票|游行|"
    r"处男|处女|做爱|性爱|包养|约炮|嫖|色情|三级|裸|胸|屁股|"
    r"股票|基金|比特币|彩票|赌博|贷款|信用卡|诈骗|传销|"
    r"代码|编程|报错|bug|Bug|算法|数学|方程|微积分|函数|"
    r"怎么做饭|菜谱|配方|减肥|健身动作|化妆|护肤|穿搭|"
    r"知乎|公众号|链接|图片|视频|私信|广告|淘宝|拼多多|京东)"
)
BAD_A = re.compile(
    r"(知乎|公众号|链接|私信|关注我|点赞|转载|广告|淘宝|拼多多|京东|"
    r"以上是|综上|总结一下|第一，|第二，|首先，|其次，|最后，|"
    r"我认为你应该|建议你|你必须|一定要|千万不要|"
    r"答主|楼上|上面几位|高分答案|扯谈|扯淡|"
    r"点赞|小程序|分割线|打卡|报名|课程|优惠|团购|"
    r"砍|杀|血|尸体|强奸|暴力|打架|傻逼|"
    r"http|www\.|\.com|\.cn)"
)
# 有「具体判断」的回答才留：包含这些词说明她在表达态度，而不是列资料
ATTITUDE = re.compile(
    r"(因为|其实|就是|觉得|应该|可以|不要|别|不用|没必要|值得|不值得|"
    r"很难|容易|挺|真的|反而|不如|宁可|最好|千万别)"
)
# 只收生活/社会常识类题目：人、关系、日常、心态、习惯
LIFE_Q = re.compile(
    r"(为什么|怎么|如何|该不该|要不要|能不能|是不是|算不算|"
    r"朋友|家人|父母|孩子|同事|恋人|对象|婚姻|相处|关系|沟通|说话|礼貌|"
    r"习惯|作息|睡眠|失眠|早饭|晚饭|吃饭|喝水|生活|日子|一个人|孤独|"
    r"心态|情绪|难过|开心|焦虑|生气|委屈|自卑|自信|温柔|善良|"
    r"工作|上班|加班|辞职|学习|读书|时间|年纪|长大|成熟|"
    r"花钱|省钱|租房|搬家|城市|邻居|陌生|"
    r"选择|决定|后悔|遗憾|坚持|放弃|努力|偷懒|躺平|休息|放松)"
)


def _clean_user2(text: str) -> str:
    text = (text or "").replace("\ufeff", "").replace("&nbsp;", " ")
    text = re.sub(r"\s*NA\s*$", "", text)
    return _clean_user(text)


def _ok_q(q: str) -> bool:
    if not (4 <= len(q) <= 60):
        return False
    if BAD_Q.search(q):
        return False
    if any(k in q for k in DROP_KEYWORDS):
        return False
    if re.search(r"(政治|历史|朝代|皇帝|革命|军事|战争|战役|军队|枪|导弹|核|"
                 r"足球|篮球|NBA|联赛|球队|球星|电竞|网游|手游|"
                 r"娱乐|明星|演员|歌手|偶像|综艺|电视剧|电影|票房|番位|"
                 r"手机|电脑|显卡|相机|型号|配置|性价比|品牌|"
                 r"显卡|主板|内存|固态|CPU|笔记本(?!本子))", q):
        return False
    # 只收「生活/社会常识」：题目里得有人、有关系、有日常选择
    if not LIFE_Q.search(q):
        return False
    return bool(re.search(r"[\u4e00-\u9fa5]", q))


def _ok_a(a: str) -> bool:
    if not (6 <= len(a) <= 120):
        return False
    if BAD_A.search(a):
        return False
    if any(k in a for k in DROP_KEYWORDS):
        return False
    if not ATTITUDE.search(a):
        return False
    # 得有标点断句，挡掉一口气说一长串的口语流
    if not re.search(r"[。！？]", a):
        return False
    # 得是「说话」而不是「列资料」：出现第一/第二人称才有人味
    if not re.search(r"(你|我|人|大家|别人|自己)", a):
        return False
    return True


def _shorten(a: str, rng, max_chars: int = 120) -> str | None:
    """取前一两句，去掉列表感与说教腔。"""
    a = (a or "").replace("\ufeff", "")
    a = normalize_text(_strip_ai(a))
    a = EMOJI_RE.sub("", a)
    a = _map_persona(a)
    a = re.sub(r"[（(][^（()）]{1,60}[)）]", "", a)
    sents = [s.strip() for s in re.split(r"(?<=[。！？!?～~；;])|\n+", a) if s.strip()]
    sents = [s for s in sents if not re.match(r"^\d+[、.．)]", s)]
    sents = [s for s in sents if not s.endswith("：")]
    if not sents:
        return None
    out, n = [], 0
    for s in sents:
        if out and len(s) + n > max_chars:
            break
        out.append(s)
        n += len(s)
        if len(out) >= 2 or n >= 55:
            break
    body = "".join(out).strip(" ，,、；;：")
    if not body:
        return None
    if not body.endswith(("。", "！", "？", "～", "~")):
        body += "。"
    body = _soften(body, rng)
    if len(body) < 6 or len(body) > max_chars + 20:
        return None
    return body


def load_tigerbot(rng):
    p = os.path.join(ZHIHU_DIR, "tigerbot-zhihu-zh-10k.json")
    rows = []
    if not os.path.exists(p):
        return rows
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except Exception:
                continue
            q = (o.get("instruction") or "").strip()
            inp = (o.get("input") or "").strip()
            if inp:
                q = f"{q}（{inp}）" if len(q) + len(inp) <= 60 else q
            a = o.get("output") or ""
            rows.append((q, a, "tigerbot"))
    return rows


def load_zhihu26k(rng):
    p = os.path.join(ZHIHU_DIR, "zhihu_26k.tsv")
    rows = []
    if not os.path.exists(p):
        return rows
    with open(p, encoding="utf-8") as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            q, a = parts[0].strip(), parts[1].strip()
            up = parts[5] if len(parts) > 5 else "0"
            try:
                if int(up) < 5:  # 低赞回答质量差
                    continue
            except Exception:
                pass
            rows.append((q, a, "zhihu26k"))
    return rows


def load_zhihu_qa(rng):
    p = os.path.join(ZHIHU_DIR, "zhihu_qa.jsonl.gz")
    rows = []
    if not os.path.exists(p):
        return rows
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            q = (o.get("question") or "").strip()
            a = (o.get("answer") or "").strip()
            if not q or not a:
                continue
            rows.append((q, a, "zhihuqa"))
    return rows


def _overlap(q: str, a: str, need: int = 2) -> bool:
    """问答得沾边：共享至少 need 个汉字二元组，挡掉数据集里配错对的回答。"""
    def grams(s):
        s = re.sub(r"[^\u4e00-\u9fa5]", "", s)
        return {s[i:i + 2] for i in range(len(s) - 1)}
    return len(grams(q) & grams(a)) >= need


def collect_zhihu(rng, limit_per_source=None):
    raw = load_tigerbot(rng) + load_zhihu26k(rng) + load_zhihu_qa(rng)
    seen = set()
    out = []
    for q, a, src in raw:
        q2 = _clean_user2(q)
        if not _ok_q(q2):
            continue
        body = _shorten(a, rng)
        if not body or not _ok_a(body):
            continue
        if not _overlap(q2, body):
            continue
        key = (q2, body)
        if key in seen:
            continue
        seen.add(key)
        out.append((q2, body, src))
    rng.shuffle(out)
    if limit_per_source:
        by = {}
        for row in out:
            by.setdefault(row[2], []).append(row)
        out = []
        for lst in by.values():
            out.extend(lst[:limit_per_source])
        rng.shuffle(out)
    return out


def make_values(n, rng):
    from .values import VALUES

    out = []
    while len(out) < n:
        q, a = rng.choice(VALUES)
        msg = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": _decorate(_soften(a, rng), rng)},
        ]
        if rng.random() < 0.35:
            fu, fr = rng.choice(
                [
                    ("我好像懂了", "嗯，懂了就好，不用今天就做到喵。"),
                    ("谢谢你", "不用谢呀，人家就是陪你说说话喵。"),
                    ("我还是有点难过", "那就再待一会儿，难过不会马上走，梦喵也不走喵。"),
                    ("我会努力的", "慢慢来就好，人家看着你喵。"),
                ]
            )
            msg.append({"role": "user", "content": fu})
            msg.append({"role": "assistant", "content": _decorate(_soften(fr, rng), rng)})
        out.append({"messages": msg, "system_prompt": PERSONA_SYSTEM})
    return out


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_mix(out_dir: str = "data/persona") -> None:
    """把各阶段语料拼成一张训练表，人设占大头，常识/知乎/三观只做点缀。"""
    parts = [
        ("stage2_train.jsonl", 1),
        ("stage3_common_train.jsonl", 1),
        ("stage3_emo_train.jsonl", 1),
        ("stage4_train.jsonl", 1),
    ]
    mixed = []
    for name, rep in parts:
        p = os.path.join(out_dir, name)
        if not os.path.exists(p):
            print("missing", p)
            continue
        rows = load_jsonl(p)
        print(f"{name}: {len(rows)} 条")
        for _ in range(rep):
            mixed.extend(rows)
    rng = random.Random(2027)
    rng.shuffle(mixed)
    p = os.path.join(out_dir, "mix2_train.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for r in mixed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{p}: {len(mixed)} 条")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/persona")
    ap.add_argument("--n-values", type=int, default=4000)
    ap.add_argument("--limit-per-source", type=int, default=12000)
    ap.add_argument("--mix", action="store_true", help="只拼 mix2_train.jsonl")
    args = ap.parse_args()

    if args.mix:
        build_mix(args.out_dir)
        return

    rng = random.Random(2026)
    zh = collect_zhihu(rng, args.limit_per_source)
    stats = {}
    for _, _, s in zh:
        stats[s] = stats.get(s, 0) + 1
    print("zhihu:", stats, "total", len(zh))

    rows = []
    for u, a, _ in zh:
        rows.append({"messages": [{"role": "user", "content": u},
                                  {"role": "assistant", "content": a}],
                     "system_prompt": PERSONA_SYSTEM})
    vals = make_values(args.n_values, rng)
    print("values:", len(vals))

    os.makedirs(args.out_dir, exist_ok=True)
    p = os.path.join(args.out_dir, "stage4_train.jsonl")
    with open(p, "w", encoding="utf-8") as f:
        for r in rows + vals:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{p}: {len(rows) + len(vals)} 条")


if __name__ == "__main__":
    main()
