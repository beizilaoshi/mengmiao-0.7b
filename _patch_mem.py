import io
p="mengmiao/memory.py"
s=io.open(p,encoding="utf-8").read()
old='''    c = re.sub(r"[^\\u4e00-\\u9fff]", "", t or "")'''
new='''    if isinstance(t, (list, tuple)):
        t = "".join(x for x in t if isinstance(x, str))
    elif not isinstance(t, str):
        t = "" if t is None else str(t)
    c = re.sub(r"[^\\u4e00-\\u9fff]", "", t)'''
assert old in s, "pattern missing"
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8").write(s)
print("patched")
