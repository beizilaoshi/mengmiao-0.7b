"""拉 stage7 语料：COIG 已有、知乎 KOL 已有，再抓一片中文 fineweb-edu 网页文本。

    python -X utf8 _pull8.py
"""
import os

from huggingface_hub import hf_hub_download

BASE = os.path.join("data", "raw", "stage6")

TASKS = [
    ("opencsg/chinese-fineweb-edu", "IndustryCorpus/00000.parquet", os.path.join(BASE, "web")),
    ("opencsg/chinese-fineweb-edu", "IndustryCorpus/00001.parquet", os.path.join(BASE, "web")),
]


def main():
    for repo, fname, local in TASKS:
        os.makedirs(local, exist_ok=True)
        path = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", local_dir=local)
        print("ok", path, round(os.path.getsize(path) / 1e9, 2), "GB", flush=True)


if __name__ == "__main__":
    main()
