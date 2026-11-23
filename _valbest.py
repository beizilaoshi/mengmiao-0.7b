import json

rows = []
with open("runs/pretrain5/metrics.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("kind") == "eval":
            rows.append(r)
best = min(rows, key=lambda r: r["val_loss"])
print("evals", len(rows), "first", rows[0]["step"], round(rows[0]["val_loss"], 4))
print("best", best["step"], round(best["val_loss"], 4), "ppl", round(best["ppl"], 1))
