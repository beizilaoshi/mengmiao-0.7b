"""拉 chinese-c4 的若干分片（全新、没用过的中文网页语料）。

    python -X utf8 _pull10.py 4
"""
import sys

from huggingface_hub import hf_hub_download

REPO = "shjwudp/chinese-c4"
OUT = "data/raw/stage6/c4"


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for i in range(n):
        name = f"data/chinese-c4-{i:04d}-of-0096.jsonl.zst"
        p = hf_hub_download(repo_id=REPO, filename=name, repo_type="dataset", local_dir=OUT)
        print("got", p, flush=True)


if __name__ == "__main__":
    main()
