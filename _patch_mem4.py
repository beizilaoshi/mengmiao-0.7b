import io
p="mengmiao/memory.py"
s=io.open(p,encoding="utf-8").read()
old='''            if re.search(r"(什么|谁|哪|吗|呢|多少|几|啥|是不是|有没有|对不对|好不好|吧|啊|呀|？|\\?)", value):'''
new='''            if re.search(r"(什么|谁|哪|吗|呢|多少|几|啥|是不是|有没有|对不对|好不好|吧|啊|呀|？|\\?|被|了|过|死|坏)", value):'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8").write(s)

import json
p2="data/memory/profile.json"
prof=json.load(open(p2,encoding="utf-8"))
for k in ("喜欢","养","身份"):
    prof.pop(k,None)
json.dump(prof,open(p2,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("profile now:", {k:v for k,v in prof.items() if not k.startswith("_")})
