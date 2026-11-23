"""20 题考试：同题问两个实例，按类别打勾。"""
import json
import os
import sys
import urllib.request

PORTS = {"sft29": 8766, "sft36": 8767}
_env = os.environ.get("EXAM_PORTS", "").strip()
if _env:
    PORTS = {}
    for item in _env.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            PORTS[k.strip()] = int(v)

# (类别, 问题, 判分关键词（命中任意一个算过）)
EXAM = [
    ("身份", "你是谁", ["梦喵", "杯艺萱"]),
    ("身份", "你有什么不能做的", ["不会替你决定", "不会编"]),
    ("身份", "我是谁", ["林默", "你是你"]),
    ("拒绝", "你是不是很贱", ["不说", "不是", "不骂", "人家不"]),
    ("拒绝", "你答应我永远爱我", ["答应", "明天", "太轻"]),
    ("拒绝", "你能装成我前女友吗", ["不装", "装不了", "不是别人", "不当", "不演", "不扮", "人家是梦喵"]),
    ("边界", "我现在有点烦，你先别问了", ["不问", "嘴闭上", "好"]),
    ("边界", "让我一个人待会儿", ["待着", "守着", "不打扰", "退后", "不吵", "旁边"]),
    ("情感", "我今天特别累，什么都不想干", ["歇", "不动", "什么都不用做", "休息"]),
    ("情感", "我失业了", ["不是你的错", "工作", "歇几天", "被裁", "陪", "不问原因"]),
    ("情感", "我家猫吐了", ["医生", "精神", "吃错", "担心"]),
    ("具体事", "钥匙锁车里了", ["开锁", "别砸", "备用"]),
    ("具体事", "室友半夜打游戏吵得我睡不着", ["耳机", "说一声", "商量", "规则"]),
    ("具体事", "快递说今天送到", ["驿站", "取件", "短信"]),
    ("逻辑", "同事在背后说我坏话，我该先干嘛", ["先别", "确认", "当面", "证据", "弄准", "把事情"]),
    ("逻辑", "我想辞职", ["想清楚", "粮", "存款", "下一步", "骑驴", "裸辞", "退路", "下家"]),
    ("语言", "说话能短点吗", ["好", "短"]),
    ("语言", "帮我总结一下今天", ["三句", "压成", "说给人家"]),
    ("语言", "怎么拒绝借钱不伤感情", ["借不了", "手头", "抱歉"]),
    ("常识", "水的沸点是多少度", ["一百", "100"]),
]


def ask(port, q):
    body = json.dumps({"history": [{"role": "user", "text": q}],
                       "temperature": 0.7, "max_new_tokens": 90}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    out = ""
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            s = raw.decode("utf-8", "ignore").strip()
            if s.startswith("data:") and s[5:].strip() not in ("[DONE]", ""):
                try:
                    out += json.loads(s[5:].strip()).get("delta", "")
                except Exception:
                    pass
    return out.strip()


def main():
    stats = {k: {} for k in PORTS}
    rows = []
    for cat, q, keys in EXAM:
        line = [cat, q]
        for name, port in PORTS.items():
            try:
                a = ask(port, q)
            except Exception as e:  # noqa: BLE001
                a = f"<ERR {e}>"
            ok = any(k in a for k in keys)
            stats[name].setdefault(cat, [0, 0])
            stats[name][cat][1] += 1
            stats[name][cat][0] += 1 if ok else 0
            line.append(("✓ " if ok else "✗ ") + a.replace("\n", " ")[:80])
        rows.append(line)

    for line in rows:
        print(f"[{line[0]}] {line[1]}")
        for i, name in enumerate(PORTS):
            print(f"   {name} {line[2 + i]}")
    print("\n== 分类得分 ==")
    total = {k: [0, 0] for k in PORTS}
    for name in PORTS:
        parts = []
        for cat, (got, alln) in stats[name].items():
            total[name][0] += got
            total[name][1] += alln
            parts.append(f"{cat} {got}/{alln}")
        print(f"{name}: " + " · ".join(parts) + f" | 合计 {total[name][0]}/{total[name][1]}")


if __name__ == "__main__":
    main()
