import sys, time
from huggingface_hub import hf_hub_download

JOBS = [
    ("xywang1/NaturalConv", "dialog_release.json"),
    ("pleisto/wikipedia-cn-20230720-filtered", "wikipedia-cn-20230720-filtered.json"),
    ("XuShihao6715/counseling-cpsdd", "train.jsonl"),
]

for repo, fn in JOBS:
    t = time.time()
    try:
        p = hf_hub_download(repo, fn, local_dir="data/raw/stage5")
        import os
        mb = os.path.getsize(p) / 1024 / 1024
        print(f"OK {repo}/{fn} -> {mb:.1f}MB in {time.time()-t:.0f}s", flush=True)
    except Exception as e:
        print(f"FAIL {repo}/{fn}: {e}", flush=True)
