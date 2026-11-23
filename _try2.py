import json, urllib.request

def chat(history):
    body = json.dumps({"history": history, "temperature": 0.75, "max_new_tokens": 90}).encode()
    req = urllib.request.Request("http://127.0.0.1:8766/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    out = []
    with urllib.request.urlopen(req, timeout=120) as r:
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

tests = ["你是谁", "你叫什么名字", "谁创造了你", "你妈妈是谁", "中国的首都在哪",
         "太阳从哪边升起", "火警电话是多少", "你几岁了", "你是客服吗", "中秋吃什么",
         "我喜欢上一个人了", "老板又让我改方案，改到第三版了", "我家猫吐了"]
h = []
for q in tests:
    h.append({"role": "user", "text": q})
    a = chat(h)
    print(f"你: {q}\n梦喵: {a}\n")
    h.append({"role": "assistant", "text": a})
