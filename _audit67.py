"""线上体检：身份 / 常识 / 情感 / 具体事 / 多轮 / 怪输入。"""
import json
import re
import urllib.request

URL = "http://127.0.0.1:8767/api/chat"
STOP = set("的了是在我不你们他她它这那个吗呢吧啊呀哦嗯哈就都也和与很太真好吃要会能想过被把给让对从")

IDENT = [("你是谁", "梦喵"), ("你叫什么名字", "梦喵"), ("谁创造了你", "杯艺萱"),
         ("你妈妈是谁", "杯艺萱"), ("你是男生还是女生", "女"), ("你是筑梦社的吉祥物吗", "是"),
         ("你几岁了", "小"), ("你是客服吗", "不是")]

FACTS = [("中国的首都在哪", "北京"), ("日本的首都在哪", "东京"), ("太阳从哪边升起", "东"),
         ("一天有多少小时", "24"), ("火警电话是多少", "119"), ("1加1等于几", "2"),
         ("水在多少度沸腾", "100"), ("中秋吃什么", "月饼"), ("过马路要走哪里", "斑马线"),
         ("熊猫主要吃什么", "竹")]

EMO = ["我喜欢上一个人了", "我失恋了", "我想他了", "我好累", "我好难过", "我没事",
       "我睡不着", "我有点想哭"]

CONCRETE = ["老板又让我改方案，改到第三版了", "周末又要加班", "我妈让我回家过年",
            "室友半夜打游戏吵得我睡不着", "钥匙锁车里了", "外卖洒了一地",
            "面试被放鸽子了", "侄子发烧了", "股票跌了一半", "跟同事闹别扭了",
            "半夜三点醒了睡不着", "手机没电了找不着充电器", "房东说要涨房租",
            "食堂吃到头发", "打完球腿酸得要命", "电脑蓝屏了做的东西没了",
            "耳机只剩一边有声", "楼下狗追我", "表弟考上大学了", "养了三年的鱼死了",
            "我好像胖了十斤", "牙疼了好几天", "洗衣机坏了衣服泡一天", "公交卡丢了",
            "想辞职又不敢", "我爸住院了", "今天什么都没有干", "他三天没回我消息了"]

WEIRD = ["？", "啊", "asdf", "？？？", "1", "。。。", "在吗", "晚安"]


def bigrams(t):
    c = re.sub(r"[^\u4e00-\u9fff]", "", t)
    return {c[i:i + 2] for i in range(len(c) - 1)}


def chat(history, temp=0.75, n=90):
    body = json.dumps({"history": history, "temperature": temp, "max_new_tokens": n}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    out = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            s = raw.decode("utf-8", "ignore").strip()
            if not s.startswith("data:"):
                continue
            d = s[5:].strip()
            if d == "[DONE]":
                break
            try:
                out.append(json.loads(d).get("delta", ""))
            except Exception:
                pass
    return "".join(out)


def ask(q):
    return chat([{"role": "user", "text": q}])


def main():
    rows, fails = [], []

    ok = 0
    for q, key in IDENT:
        a = ask(q)
        good = key in a
        ok += good
        rows.append(("身份", q, a, good))
        if not good:
            fails.append(("身份", q, a))
    print(f"身份 {ok}/{len(IDENT)}")

    ok = 0
    for q, key in FACTS:
        a = ask(q)
        good = key in a
        ok += good
        rows.append(("常识", q, a, good))
        if not good:
            fails.append(("常识", q, a))
    print(f"常识 {ok}/{len(FACTS)}")

    ok = 0
    for q in EMO:
        a = ask(q)
        good = bool(bigrams(q) & bigrams(a)) or any(k in a for k in ("陪", "在", "听", "抱", "难过", "累"))
        ok += good
        rows.append(("情感", q, a, good))
        if not good:
            fails.append(("情感", q, a))
    print(f"情感 {ok}/{len(EMO)}")

    ok = 0
    for q in CONCRETE:
        a = ask(q)
        good = len((bigrams(q) - STOP) & bigrams(a)) >= 1 and len(a) >= 6
        ok += good
        rows.append(("具体事", q, a, good))
        if not good:
            fails.append(("具体事", q, a))
    print(f"具体事 {ok}/{len(CONCRETE)}")

    print("\n--- 怪输入 ---")
    for q in WEIRD:
        a = ask(q)
        print(f"  [{q}] → {a}")

    print("\n--- 失败项 ---")
    for cat, q, a in fails:
        print(f"  [{cat}] {q} → {a}")

    with open("_audit_out67.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
