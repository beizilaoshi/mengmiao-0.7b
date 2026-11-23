import io
p="mengmiao/memory.py"
s=io.open(p,encoding="utf-8").read()
old='''            if re.search(r"(什么|谁|哪|吗|呢|多少|几|啥)", value):'''
new='''            if re.search(r"(什么|谁|哪|吗|呢|多少|几|啥|是不是|有没有|对不对|好不好|吧|啊|呀|？|\\?)", value):'''
assert old in s
s=s.replace(old,new,1)
io.open(p,"w",encoding="utf-8").write(s)
print("ok")
