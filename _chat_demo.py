"""真人式多轮对话演示：走完整管道（表 + 记忆 + 模型），把整段对话打出来。

    python -X utf8 _chat_demo.py [port]
"""
import json
import os
import sys
import urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766

TURNS = [
    "在吗",
    "今天累死了",
    "下班路上闻到桂花香了",
    "我妈又让我去相亲",
    "她要我年底前必须定下来",
    "你说她是不是有点过分",
    "算了说点别的",
    "我最近想换工作",
    "但是又怕找不到",
    "你觉得我该走吗",
    "算了先不聊工作了",
    "给我讲个短的笑话吧",
    "你怎么了",
    "晚安",
]


def ask(hist, q):
    body = json.dumps({"history": hist + [{"role": "user", "text": q}],
                       "temperature": 0.7, "max_new_tokens": 90},
                      ensure_ascii=False).encode("utf-8")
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


def main():
    hist = []
    print(f"# port {PORT}\n")
    for q in TURNS:
        a = ask(hist, q)
        print("你：" + q)
        print("喵：" + (a or "<空>"))
        print()
        hist.append({"role": "user", "text": q})
        hist.append({"role": "assistant", "text": a})


if __name__ == "__main__":
    main()
