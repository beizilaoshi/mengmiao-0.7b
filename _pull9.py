"""再拉两片中文 fineweb-edu（为 1B token 语料准备）。

    python -X utf8 _pull9.py
"""
import os

from huggingface_hub import hf_hub_download

BASE = os.path.join("data", "raw", "stage6", "web")

TASKS = [
    ("opencsg/chinese-fineweb-edu", "IndustryCorpus/00002.parquet"),
    ("opencsg/chinese-fineweb-edu", "IndustryCorpus/00003.parquet"),
]


def main():
    os.makedirs(BASE, exist_ok=True)
    for repo, fname in TASKS:
        path = hf_hub_download(repo_id=repo, filename=fname, repo_type="dataset", local_dir=BASE)
        print("ok", path, round(os.path.getsize(path) / 1e9, 2), "GB", flush=True)


if __name__ == "__main__":
    main()
