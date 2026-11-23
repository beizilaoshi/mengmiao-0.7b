import json, random, re
from mengmiao.facts import to_rows as facts_rows, FACTS
from mengmiao.identity import to_rows as id_rows, IDENTITY

ACT = re.compile(r"[（(][^）)]{1,40}[）)]")
def strip_actions(text):
    t = ACT.sub("", text).strip()
    t = re.sub(r"^[，,。；;、\s]+", "", t)
    return t.strip() or text

base = [json.loads(l) for l in open("data/persona/mix8_train.jsonl", encoding="utf-8")]
rng = random.Random(2029)
stripped = 0
for r in base:
    if rng.random() < 0.6:
        for m in r["messages"]:
            if m["role"] == "assistant":
                m["content"] = strip_actions(m["content"])
        stripped += 1

facts = facts_rows() * 60
ident = id_rows() * 30

out = base + facts + ident
rng.shuffle(out)
with open("data/persona/mix11_train.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

n = len(out)
print(f"mix11 = {n} | 基础 {len(base)} (剥动作 {stripped}) | 常识 {len(facts)} ({len(facts)/n:.1%}) | 身份 {len(ident)} ({len(ident)/n:.1%})")
print("常识+身份占比", f"{(len(facts)+len(ident))/n:.1%}")

# 验证集：常识/身份各留 60/20 条，不重复
v = [json.loads(l) for l in open("data/persona/mix8_valid.jsonl", encoding="utf-8")]
vf = facts_rows()[:40] + id_rows()[:20]
with open("data/persona/mix11_valid.jsonl", "w", encoding="utf-8") as f:
    for r in v + vf:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("valid =", len(v) + len(vf))
print("样例:", strip_actions("（尾巴轻轻贴过来）嗯……人家在听喵，你再多说一点好不好？"))
