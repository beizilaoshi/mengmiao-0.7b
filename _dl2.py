import os, sys, time, urllib.request

BASE = "https://huggingface.co/datasets"
JOBS = [
    ("xywang1/NaturalConv", "dialog_release.json"),
    ("pleisto/wikipedia-cn-20230720-filtered", "wikipedia-cn-20230720-filtered.json"),
    ("XuShihao6715/counseling-cpsdd", "train.jsonl"),
]
OUT = "data/raw/stage5"
os.makedirs(OUT, exist_ok=True)

for repo, fn in JOBS:
    dest = os.path.join(OUT, fn)
    url = f"{BASE}/{repo}/resolve/main/{fn}"
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        print(f"SKIP {fn} ({os.path.getsize(dest)/1048576:.1f}MB)", flush=True)
        continue
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "mengmiao/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dest + ".part", "wb") as f:
            total = int(r.headers.get("content-length") or 0)
            got = 0
            last = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                got += len(chunk)
                if got - last > (64 << 20):
                    last = got
                    print(f"  {fn}: {got/1048576:.0f}MB / {total/1048576:.0f}MB", flush=True)
        os.replace(dest + ".part", dest)
        print(f"OK {fn} {os.path.getsize(dest)/1048576:.1f}MB in {time.time()-t0:.0f}s", flush=True)
    except Exception as e:
        print(f"FAIL {fn}: {e}", flush=True)
