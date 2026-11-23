import io

p = "mengmiao/situations.py"
s = io.open(p, encoding="utf-8").read()
assert "SITUATIONS_EXTRA3" not in s
extra = '''
# ---- 第四批：查漏剩下的几个变体说法 ----
SITUATIONS_EXTRA3 = [
    (("存不下来", "攒不下来", "存不了钱"),
     ["存钱别等月底喵，发工资先转一小笔走，剩下的再花。"]),
    (("被误会", "误会我了", "被人误解", "他们误会"),
     ["被误会先别急着辩喵，把事实摆一次，信你的自然信，不信的说十遍也没用。"]),
    (("什么都不想做", "不想做任何事", "提不起劲", "没劲"),
     ["（安静地靠着你）什么都不想做，就先什么都不做喵。人家陪着你，缓过来再说。"]),
]
SITUATIONS.extend(SITUATIONS_EXTRA3)
'''
io.open(p, "w", encoding="utf-8").write(s + extra)
print("appended extra3")
