import io
p="mengmiao/memory.py"
s=io.open(p,encoding="utf-8").read()
if "QUESTIONISH" not in s:
    s=s.replace('VALUE_SKIP = re.compile(', 'QUESTIONISH = re.compile(r"(是不是|有没有|对不对|好不好|吗|呢|吧|啊|呀|？|\\?)")\n\nVALUE_SKIP = re.compile(',1) if 'VALUE_SKIP = re.compile(' in s else s
    s=s.replace('            if VALUE_SKIP.search(value):', '            if VALUE_SKIP.search(value) or QUESTIONISH.search(value):',1)
io.open(p,"w",encoding="utf-8").write(s)
print("QUESTIONISH" in s)
