import io
p = "app/renderer.js"
s = io.open(p, encoding="utf-8").read()
s = s.replace(
    "    addMsg('bot', '（揉揉眼睛）你回来啦喵……人家一直在等你说话呢。');\n    refreshMemory();",
    "    addMsg('bot', info.greeting || '（揉揉眼睛）你回来啦喵……人家一直在等你说话呢。');\n    refreshMemory();\n    refreshLife();",
    1)
io.open(p, "w", encoding="utf-8").write(s)
print("ok", "refreshLife();" in s)
