"""把 QQChatExporter 导出的群聊记录，洗成能喂给梦喵的真人闲聊语料。

只做「整理」：去掉 QQ 特有的噪声（撤回、@、表情码、图片资源、广告），
把前后脚的两句话配成一轮对话。I love 梦喵。
"""
import argparse
import json
import os
import re
from collections import Counter

BAD = re.compile(r"(撤回了一条消息|加入了群聊|退出了群聊|戳了戳|签到|群公告|红包|领取了|邀请|上传了文件|"
                 r"共享屏幕|语音通话|发起了|修改群名|移出了群聊|投票|接龙)")
AD = re.compile(r"(加群|群号|代练|外挂|出售|代购|私聊我|加微信|加qq|扫码|店铺|低价|包邮|返利|刷单)")
GAME = re.compile(r"(服务器|资源包|存档|插件|模组|指令|挖矿|装备|技能|副本|刷怪|方块|区块|合成|传送|"
                  r"红杉|腐竹|OP|权限|开服|白名单|端口|插件服|红石|药水|附魔|生存|创造|联机|"
                  r"抽卡|抽欢愉|自爆|自杀|刀|秒了|发育|拉怪|刷本|拍卖|金币)")
SAFE = re.compile(r"(自杀|自残|割腕|跳楼|安眠药|死了算了|不想活|轻生)")
NSFW = re.compile(r"(色图|涩图|裸|约炮|口交|做爱|奶子|鸡巴|肉棒|自慰|射精|性交|黄图|R18|18\+|本子|开后宫|淫|骚|发情|调教)")
RESP_MARK = re.compile(r"(是|有|没|可以|不行|对|嗯|好|别|不要|应该|其实|因为|所以|但是|就)")


def _coherent(u, a):
    """回答至少跟问句沾一个字，或者有正常的应答词。"""
    ub = {c for c in u if "\u4e00" <= c <= "\u9fff"}
    if ub & {c for c in a if "\u4e00" <= c <= "\u9fff"}:
        return True
    return bool(RESP_MARK.search(a))
CODE = re.compile(r"(\[[^\]]{1,20}\])|(@[^\s，。！？,]{1,12})|(/[\u4e00-\u9fff]{1,3})|(https?://\S+)|"
                  r"([A-Za-z0-9]{16,}\.(jpg|png|gif|mp4))|(#[^\s]{1,20})")
FACE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
HEAD = re.compile(r"^(?:\[[^\]]{0,30}\]\s*)?(.+?)(?:\(([^)]*)\))?:\s*$")
META = ("时间", "内容", "资源", "提及", "回复", "聊天名称", "聊天类型", "导出时间", "消息总数", "时间范围")
TIME = re.compile(r"^时间:\s*(.+)$")
CONTENT = re.compile(r"^内容:\s*(.*)$")


def parse_file(path):
    """按块解析：头部一行 → 时间 → 内容（可能多行）。"""
    sender, ts, buf = None, None, []
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    def flush():
        nonlocal sender, ts, buf
        if sender and ts and buf:
            text = " ".join(x.strip() for x in buf if x.strip())
            yield sender, ts, text
        sender, ts, buf = None, None, []

    for line in lines:
        m = HEAD.match(line.strip()) if not line.strip().startswith(META) else None
        if m:
            yield from flush()
            sender = m.group(1)
            continue
        m = TIME.match(line.strip())
        if m:
            ts = m.group(1).strip()
            continue
        if line.startswith("内容:"):
            buf = [line[3:].strip()]
            continue
        if line.startswith(("提及:", "回复:", "资源:", "==", "聊天名称", "聊天类型", "导出时间", "消息总数", "时间范围")):
            continue
        if line.strip() == "":
            continue
        if buf is not None and sender:
            buf.append(line)
    yield from flush()


def clean(text):
    t = CODE.sub(" ", text)
    t = FACE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip(" ，。,.!！~～、")
    return t


def ok(text):
    if not (2 <= len(text) <= 80):
        return False
    han = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    if han < max(2, len(text) * 0.55):
        return False
    if BAD.search(text) or AD.search(text) or SAFE.search(text) or NSFW.search(text):
        return False
    if re.search(r"(.)\1{3,}", text):
        return False
    return True


def dialogs(path, gap=300, limit=200000):
    """相邻两条不同人的话配成一轮。"""
    msgs = []
    for sender, ts, text in parse_file(path):
        t = clean(text)
        if not ok(t):
            continue
        msgs.append((sender, ts, t))
        if len(msgs) >= limit:
            break
    out = []
    for a, b in zip(msgs, msgs[1:]):
        (sa, ta, xa), (sb, tb, xb) = a, b
        if not ta or not tb:
            continue
        if sb == sa:
            continue
        if not (3 <= len(xb) <= 50):
            continue
        if xa in ("嗯", "哦", "啊", "？", "哈"):
            continue
        out.append((xa, xb))
    return out, len(msgs)


Q_ASK = re.compile(r"(？|\?|怎么|什么|为什么|哪|谁|多少|多久|能不能|可不可以|是不是|有没有|要不要|行不行|咋)")
Q_BAD = re.compile(r"(？|\?)$")


def qa_pairs(pairs):
    """只留「有人问、有人正经答」的：问句带疑问词，回答不是反问。"""
    out = []
    for u, a in pairs:
        if not Q_ASK.search(u):
            continue
        if Q_BAD.search(a):
            continue
        if len(a) < 4:
            continue
        if not re.search(r"[\u4e00-\u9fff]", a):
            continue
        if GAME.search(u) or GAME.search(a):
            continue
        if not _coherent(u, a):
            continue
        out.append((u, a))
    return out


def to_rows(pairs, system_prompt):
    rows = []
    for u, a in pairs:
        rows.append({"messages": [{"role": "user", "content": u},
                                  {"role": "assistant", "content": a}],
                     "system_prompt": system_prompt})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", default=[r"D:\文件\QQChatExporter\exports"])
    ap.add_argument("--out", default="data/persona/qq_train.jsonl")
    ap.add_argument("--max-pairs", type=int, default=12000)
    ap.add_argument("--gap", type=int, default=300)
    args = ap.parse_args()

    from .persona import PERSONA_SYSTEM

    files = []
    for p in args.src:
        if os.path.isdir(p):
            files += [os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(".txt")]
        else:
            files.append(p)

    all_pairs = []
    for f in files:
        pairs, n = dialogs(f, gap=args.gap)
        print(f"{os.path.basename(f)}: 有效消息={n} 配对={len(pairs)}")
        all_pairs += pairs

    # 去重 + 打散，取上限
    seen, uniq = set(), []
    for u, a in all_pairs:
        key = (u, a)
        if key in seen:
            continue
        seen.add(key)
        uniq.append((u, a))

    qa = qa_pairs(uniq)
    print(f"去重后配对={len(uniq)}，其中问答式={len(qa)}")

    import random
    random.Random(7).shuffle(qa)
    qa = qa[: args.max_pairs]

    rows = to_rows(qa, PERSONA_SYSTEM)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {len(rows)} -> {args.out}")

    # 顺手留一份「纯闲聊正文」，给继续预训练补语感
    plain = os.path.join(os.path.dirname(args.out) or ".", "qq_plain.txt")
    with open(plain, "w", encoding="utf-8") as f:
        for u, a in uniq:
            f.write(f"{u}\t{a}\n")
    print(f"闲聊正文 {len(uniq)} 行 -> {plain}")

    for u, a in qa[:8]:
        print(f"  U: {u}\n  A: {a}")


if __name__ == "__main__":
    main()
