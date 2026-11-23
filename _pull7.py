"""拉 stage6 第二部分：人设多轮对话（中文 PersonaChat）+ 微博对话。

    python -X utf8 _pull7.py
"""
import os
import time

from huggingface_hub import hf_hub_download

OUT = "data/raw/stage6"


def get(repo, name, sub):
    dst = os.path.join(OUT, sub)
    os.makedirs(dst, exist_ok=True)
    t = time.time()
    p = hf_hub_download(repo, name, repo_type="dataset", local_dir=dst)
    print(f"[{time.strftime('%H:%M:%S')}] {name} {os.path.getsize(p)/1e6:.0f}MB "
          f"{time.time()-t:.0f}s", flush=True)


def main():
    get("TingchenFu/ChineseDialogue", "personalized_dialogue.jsonl", "chat")
    get("TingchenFu/ChineseDialogue", "weibo.jsonl", "chat")


if __name__ == "__main__":
    main()
