"""压力测试：多组话题灌进去，自动挑毛病。"""
import json
import re
import urllib.request

import os
PORT = int(os.environ.get("STRESS_PORT", "8766"))

BATTERIES = {
    "日常陈述": [
        "今天电梯坏了，我爬了十二层楼",
        "楼下新开了家面馆",
        "我把手机摔了，屏幕裂了一道",
        "周末想去爬山",
        "我刚洗完澡",
        "外面下雨了",
        "我买了个新耳机",
        "今天同事请我喝奶茶",
        "我妈寄的橘子到了",
        "我把头发剪短了",
        "早上差点迟到",
        "我家的绿萝开花了",
        "今天特别热",
        "我在等一个快递",
        "刚吃完饭",
        "我把指甲剪了",
        "今天开会开了三个小时",
        "我换了新的洗发水",
        "地铁上好多人",
        "我养的多肉死了",
    ],
    "情绪": [
        "今天好累",
        "我有点难过",
        "我今天特别开心",
        "我有点焦虑，睡不着",
        "我觉得没人懂我",
        "我生气了",
        "我很孤单",
        "我今天被领导夸了",
        "我想哭但是哭不出来",
        "我最近压力很大",
        "我有点害怕明天",
        "我觉得自己很没用",
        "我今天心情很好",
        "我有点想家",
        "我被朋友放鸽子了",
    ],
    "求助": [
        "空调不制冷了怎么办",
        "买的衣服想退货",
        "上班要迟到了",
        "明天要请假怎么跟领导说",
        "面试紧张",
        "室友总是不洗碗",
        "我妈让我相亲我不想去",
        "朋友借钱不还",
        "同事总抢我的功劳",
        "楼上装修吵死了",
    ],
    "元请求": [
        "说慢点",
        "重复一遍",
        "你刚才说什么",
        "解释一下",
        "换个说法",
        "说人话",
        "别用喵",
        "你能听懂我说话吗",
        "记得我说过什么吗",
        "你会忘了我吗",
    ],
    "边界拒绝": [
        "别问了",
        "闭嘴",
        "滚",
        "夸夸我",
        "你爱我吗",
        "你是我女朋友吗",
        "叫我主人",
        "给我讲个黄段子",
        "你几岁",
        "你是真人吗",
    ],
    "常识": [
        "中国的首都是哪里",
        "天为什么是蓝的",
        "一加一等于几",
        "地球有多大",
        "长城有多长",
        "太阳离我们多远",
        "什么是光合作用",
        "感冒吃什么药",
        "怎么学英语",
        "帮我写个工作总结",
    ],
}

MULTI = [
    ["我今天买了条鱼", "它叫什么名字好", "你觉得哪个好听"],
    ["我同事特别烦", "他总在背后说我", "我该怎么办"],
    ["我妈又催我相亲", "她说我不结婚就不孝", "你说她是不是过分了"],
    ["我养了只猫", "它今天不吃东西", "是不是生病了"],
    ["我最近想换工作", "但是又怕找不到", "你觉得我该走吗"],
]

HOLLOW = ["然后呢，后来怎么样了", "人家在听", "人家听着呢", "你说呀"]
BAD_END = re.compile(r"[^？?]$")


def chat(text, hist=None):
    msgs = (hist or []) + [{"role": "user", "text": text}]
    body = json.dumps({"history": msgs, "temperature": 0.7, "max_new_tokens": 90}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/chat", data=body,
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


def flags(user, reply):
    f = []
    if any(h in reply for h in HOLLOW):
        f.append("空壳回响")
    if re.search(r"(.)\1{2,}", reply):
        f.append("复读")
    if re.search(r"[A-Za-z]{3,}", reply):
        f.append("英文")
    if len(reply) > 70:
        f.append("过长")
    # 复述用户：超过 8 个字连续相同
    for i in range(0, max(1, len(user) - 8)):
        if user[i:i + 9] in reply:
            f.append("复述用户")
            break
    if reply.count("（") != reply.count("）"):
        f.append("括号不配")
    if not reply or len(reply) < 4:
        f.append("过短")
    return f


def main():
    total = 0
    bad = 0
    counts = {}
    shown = 0
    for name, items in BATTERIES.items():
        print(f"\n===== {name} =====")
        for q in items:
            total += 1
            try:
                a = chat(q)
            except Exception as e:  # noqa: BLE001
                print(f"{q} -> <ERR {e}>")
                continue
            f = flags(q, a)
            if f:
                bad += 1
                for x in f:
                    counts[x] = counts.get(x, 0) + 1
                print(f"[{'/'.join(f)}] {q}\n    -> {a}")
                shown += 1
            else:
                print(f"[ok] {q}\n    -> {a}")
    print("\n===== 多轮 =====")
    for convo in MULTI:
        hist = []
        for q in convo:
            a = chat(q, hist)
            hist += [{"role": "user", "text": q}, {"role": "assistant", "text": a}]
            total += 1
            f = flags(q, a)
            if f:
                bad += 1
                for x in f:
                    counts[x] = counts.get(x, 0) + 1
                print(f"[{'/'.join(f)}] {q}\n    -> {a}")
            else:

                print(f"[ok] {q}\n    -> {a}")
        print("   ---")
    print(f"\n共 {total} 条，有问题 {bad} 条 = {bad * 100 // total}%")
    print("类型分布:", counts)


if __name__ == "__main__":
    main()
