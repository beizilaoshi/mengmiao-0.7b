import io
import re

p = "mengmiao/webchat.py"
s = io.open(p, encoding="utf-8").read()

if "from .life import Life" not in s:
    s = s.replace("from .memory import Memory", "from .life import Life\nfrom .memory import Memory", 1)

if "life=Life()" not in s:
    s = re.sub(r"(memory=Memory\(\))", r"\1, life=Life()", s, count=1)

# system prompt 里加一行「她现在几点、心情怎样」
if "life.context_line()" not in s:
    s = s.replace(
        "system = system + mem.context_block(last_q)",
        "system = system + mem.context_block(last_q)\n"
        "                life = STATE.get(\"life\")\n"
        "                if life is not None:\n"
        "                    system = system + life.context_line()",
        1,
    )

# 每轮更新她的状态
if "life.update(last_user" not in s:
    s = s.replace(
        "                        learned = mem.observe(last_user, text)",
        "                        life = STATE.get(\"life\")\n"
        "                        if life is not None:\n"
        "                            life.update(last_user, text)\n"
        "                        learned = mem.observe(last_user, text)",
        1,
    )

# /api/info 里带上问候语与心情
if '"greeting"' not in s:
    s = s.replace(
        '"params": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),',
        '"params": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),\n'
        '                "greeting": STATE.get("life").greet() if STATE.get("life") else "",',
        1,
    )

io.open(p, "w", encoding="utf-8").write(s)
print("patched", len(s))
