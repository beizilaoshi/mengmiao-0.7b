"""通过 8766 的网页接口跑几段多轮对话，看真实体验（含闸门效果）。"""
import json
import urllib.request

PORTS = {8766: "sft20(200M)", 8767: "sft10(100M)"}

DIALOGS = [
    ["在吗", "我今天特别累", "老板又让我改方案，改到第三版了", "你说他是不是故意整我"],
    ["我钥匙锁车里了", "怎么办啊急死了", "你有过这种时候吗"],
    ["我好像喜欢上一个人了", "可是他好像对谁都很好", "我是不是想多了"],
    ["为什么天是蓝的", "那月亮为什么晚上才出来", "算了你也不懂"],
    ["我家猫今天吐了", "是不是吃错东西了", "我要不要带它去医院"],
]


def ask(port, history):
    body = json.dumps({"history": history, "temperature": 0.75, "max_new_tokens": 90}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    text, buf = "", b""
    with urllib.request.urlopen(req, timeout=180) as r:
        for chunk in r:
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    return text
                try:
                    text += json.loads(payload).get("delta", "")
                except Exception:
                    pass
    return text


def main():
    for port, name in PORTS.items():
        print(f"\n===== {port} {name} =====")
        for turns in DIALOGS:
            print(f"\n--- 话题：{turns[0]}")
            history = []
            for i, u in enumerate(turns):
                history.append({"role": "user", "text": u})
                try:
                    reply = ask(port, history)
                except Exception as e:
                    reply = f"<ERR {e}>"
                print(f"  U{i}: {u}")
                print(f"  A{i}: {reply}")
                history.append({"role": "assistant", "text": reply})


if __name__ == "__main__":
    main()
