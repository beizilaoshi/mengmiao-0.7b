"""通过 HTTP 评一个「聊天后端」（Qwen 那条路的模型不读我们的 ckpt 格式）。

    $env:EVAL_PORT='8766'; python -X utf8 _qwen_eval.py

用 _gen_eval2 的 20 条留出说法 + _gen_eval 的 28 条，判分逻辑同 _gen_eval2.judge。
"""
import json
import os
import urllib.request

from _gen_eval import PROMPTS as P28
from _gen_eval2 import PROMPTS as P20, judge

PORT = int(os.environ.get("EVAL_PORT", "8766"))


def ask(q, temp=0.6, rp=1.15, max_new=90):
    body = json.dumps({"history": [{"role": "user", "text": q}], "temperature": temp,
                       "top_p": 0.9, "rep_penalty": rp, "max_new_tokens": max_new}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/chat", data=body,
                                headers={"Content-Type": "application/json"})
    buf = []
    with urllib.request.urlopen(req, timeout=180) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                continue
            try:
                j = json.loads(payload)
            except ValueError:
                continue
            if "delta" in j:
                buf.append(j["delta"])
    return "".join(buf).replace("\n", " ").strip()


def run(name, prompts):
    bad = []
    for q in prompts:
        try:
            a = ask(q)
        except Exception as exc:  # noqa: BLE001
            bad.append((q, f"<请求失败 {exc}>", "error"))
            continue
        why = judge(q, a)
        if why:
            bad.append((q, a, why))
    print(f"\n== {name}: 坏 {len(bad)}/{len(prompts)}")
    for q, a, why in bad:
        print(f"  [x:{why}] {q}\n      -> {a}")
    return len(bad), len(prompts)


def main():
    run("留出集 20 条", P20)
    run("原 28 条", P28)


if __name__ == "__main__":
    main()
