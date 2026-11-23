import io
p="mengmiao/situations.py"
s=io.open(p,encoding="utf-8").read()
add='''    (("多肉", "浇死", "花死了", "植物", "养死"), [
        "（凑近看）浇多了吧喵……（叹气）养东西就是这样，学费总要交的，别怪自己。",
        "（尾巴垂下来）养死过东西的人都懂这个难受喵……不是你不好，是它太娇气。",
    ]),
'''
anchor='''    (("酸奶", "冰箱", "喝了我的"), ['''
s=s.replace(anchor, add+anchor,1)
io.open(p,"w",encoding="utf-8").write(s)

p="mengmiao/memory.py"
s=io.open(p,encoding="utf-8").read()
old='''            if re.search(r"(什么|谁|哪|吗|呢|多少|几|啥|是不是|有没有|对不对|好不好|吧|啊|呀|？|\\?|被|了|过|死|坏)", value):'''
new='''            if re.search(r"(什么|谁|哪|吗|呢|多少|几|啥|是不是|有没有|对不对|好不好|吧|啊|呀|？|\\?|被|了|过|死|坏)", value):
                continue
            if key in ("身份", "喜欢", "养") and re.search(r"(没|不|很|太|有点)", value):'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8").write(s)
print("ok")
