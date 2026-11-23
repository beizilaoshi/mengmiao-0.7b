import json, random
mix9 = "data/persona/mix9_train.jsonl"
qq = "data/persona/qq_train.jsonl"
rows = [json.loads(l) for l in open(mix9, encoding="utf-8")]
q = [json.loads(l) for l in open(qq, encoding="utf-8")] * 2
out = rows + q
random.Random(3).shuffle(out)
with open("data/persona/mix10_train.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("mix10 =", len(out), "(mix9", len(rows), "+ qq x2", len(q), ")")
