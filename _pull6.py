"""拉新语料 stage6：知乎长答（Zhihu-KOL）+ COIG-CQIA 人类写的中文问答。

    python -X utf8 _pull6.py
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
    for i in range(5):
        get("wangrui6/Zhihu-KOL",
            f"data/train-0000{i}-of-00005-" + SHA[i] + ".parquet", "zhihu_kol")
    get("m-a-p/COIG-CQIA", "COIG-CQIA-full.jsonl", "coig")


SHA = [
    "a1278ede4e8c5cdb",
    "1fc2da944397e9c2",
    "68ced004a1458143",
    "1dae36b67c12169f",
    "c374cc9fbda9fda7",
]

if __name__ == "__main__":
    main()
