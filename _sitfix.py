import io
p = "mengmiao/situations.py"
s = io.open(p, encoding="utf-8").read()
add = '''    (("打游戏", "开黑", "吵"), [
        "半夜这么吵喵……（皱眉）你明天还要早起吧？先跟他商量一下时间。",
        "（尾巴垂下来）吵得睡不着最熬人了喵，要不要戴个耳塞顶一下。",
    ]),
    (("室友",), [
        "室友的事最磨人了喵，天天低头不见抬头见。",
    ]),
'''
s = s.replace('    # 家人\n', add + '\n    # 家人\n')
io.open(p, "w", encoding="utf-8").write(s)
print("ok")
