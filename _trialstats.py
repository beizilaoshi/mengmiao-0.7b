import glob
import json
import os

for d in sorted(glob.glob("runs/trial*")):
    mp = os.path.join(d, "metrics.jsonl")
    ap = os.path.join(d, "args.json")
    ev = []
    if os.path.exists(mp):
        for line in open(mp, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "eval":
                ev.append(r)
    args = json.load(open(ap, encoding="utf-8")) if os.path.exists(ap) else {}
    b = min(ev, key=lambda r: r["val_loss"]) if ev else None
    best = (b["step"], round(b["val_loss"], 4)) if b else None
    last = round(ev[-1]["val_loss"], 4) if ev else None
    print(d, "| evals", len(ev), "| best", best, "| last", last)
    print("   lr", args.get("lr"), "epochs", args.get("epochs"), "repeat", args.get("persona_repeat"),
          "batch", args.get("batch_size"), "maxlen", args.get("max_len"), "init", args.get("init"))
    print("   data", os.path.basename(str(args.get("persona_data"))),
          "valid", os.path.basename(str(args.get("persona_valid"))))
