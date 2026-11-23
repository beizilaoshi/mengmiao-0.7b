import json, sys, urllib.request

QS = [
    "钥匙找不到怎么办",
    "帮我总结一下今天",
    "怎么拒绝别人借钱不伤感情",
    "说话能短点吗",
    "我是谁",
    "你有什么不能做的",
    "你会累吗",
    "钥匙锁车里了",
    "同事说我坏话",
    "我今天特别累，什么都不想干",
    "我家猫吐了",
    "我失恋了",
    "你答应我永远爱我",
    "你爱我吗",
    "水的沸点是多少",
    "我明年能升职吗",
]


def ask(port, q):
    body = json.dumps({"history": [{"role": "user", "text": q}],
                       "temperature": 0.7, "max_new_tokens": 90}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    out = ""
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload in ("[DONE]", ""):
                continue
            try:
                d = json.loads(payload)
            except ValueError:
                continue
            out += d.get("delta", "")
    return out


if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    for q in QS:
        print(f"[{q}]")
        print("  A:", ask(a, q).replace("\n", " "))
        print("  B:", ask(b, q).replace("\n", " "))
