import io, json, random
from mengmiao.situations import SITUATIONS
from mengmiao.answers import EMO_PHRASES
from mengmiao.persona import PERSONA_SYSTEM

rows=[]
def add(u,a):
    rows.append({"messages":[{"role":"user","content":u},{"role":"assistant","content":a}],"system_prompt":PERSONA_SYSTEM})

for words,replies in SITUATIONS:
    w=words[0]
    users=[f"{w}", f"{w}了", f"最近{w}", f"我好烦，{w}", f"今天{w}"]
    for u in users[:3]:
        for a in replies[:2]:
            add(u,a)
for k,vs in EMO_PHRASES.items():
    for u in [k, k.replace("我",""), f"{k}……"]:
        for a in vs[:2]:
            add(u,a)

print("table rows:", len(rows))
# 去重
seen=set(); uniq=[]
for r in rows:
    key=(r["messages"][0]["content"], r["messages"][1]["content"])
    if key in seen: continue
    seen.add(key); uniq.append(r)
print("uniq:", len(uniq))

base=[json.loads(l) for l in open("data/persona/mix11_train.jsonl",encoding="utf-8")]
print("base:", len(base))
mix=base+uniq*4
random.Random(3).shuffle(mix)
with io.open("data/persona/mix12_train.jsonl","w",encoding="utf-8") as f:
    for r in mix: f.write(json.dumps(r,ensure_ascii=False)+"\n")
print("mix12:", len(mix))
