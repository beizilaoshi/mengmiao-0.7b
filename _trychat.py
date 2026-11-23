import json, urllib.request

def chat(port, history):
    body = json.dumps({"history": history, "temperature": 0.75, "max_new_tokens": 90}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=body,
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

turns = [
    [("user", "在吗")],
    [("user", "在吗"), ("assistant", "在呀，人家一直在呢喵～")],
]
for port in (8766, 8767):
    print(f"=== {port} ===")
    h = []
    for u in ["在吗", "我今天好累", "老板又让我改方案，改到第三版了", "我家猫吐了"]:
        h.append({"role": "user", "text": u})
        a = chat(port, h)
        print(f"  你: {u}\n  梦喵: {a}")
        h.append({"role": "assistant", "text": a})
