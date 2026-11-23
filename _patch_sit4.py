import io, json
p="mengmiao/situations.py"
s=io.open(p,encoding="utf-8").read()
if '抱抱' not in s:
    add='''    (("抱抱", "抱我", "想被抱", "没人抱", "撒个娇"), [
        "（张开手臂）来呀喵……人家抱得到你的，把你整个圈进来。",
        "（把脑袋抵在你胸口）抱一会儿吧，什么都不用说，人家不松手。",
    ]),
'''
    anchor='''    (("害怕", "一个人在家", "不敢一个人"), ['''
    s=s.replace(anchor, add+anchor,1)
    io.open(p,"w",encoding="utf-8").write(s)

prof_path="data/memory/profile.json"
prof=json.load(open(prof_path,encoding="utf-8"))
prof.pop("身份",None)
json.dump(prof,open(prof_path,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
print("ok", prof)
