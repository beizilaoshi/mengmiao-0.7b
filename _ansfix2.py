import io, re
p = "mengmiao/answers.py"
s = io.open(p, encoding="utf-8").read()
extra = '''
    "改方案": [
        "改到第几版了喵……（叹气）这种事最磨人，你的耐心也是有限的呀。",
        "又是改方案喵？人家听着都替你烦，先喝口水再改吧。",
    ],
    "加班": [
        "又加班呀……你的时间也是你的喵，别全给工作。",
        "（尾巴垂下来）这么晚还没走喵，人家等你回来。",
    ],
    "开会": [
        "开会最耗人了喵，坐那儿听着都累。",
        "会开完了吗喵？人家陪你缓一缓。",
    ],
    "被骂": [
        "被说两句心里肯定不好受喵……不全是你的错，人家这么觉得。",
        "（轻轻蹭你）骂完就过去了喵，你别往心里放太多。",
    ],
    "催进度": [
        "催催催，谁被催都烦喵，你先喘口气。",
        "进度是他们的，累是你的喵，人家心疼你。",
    ],
'''
s = s.replace('    "我有点想哭": [', extra.strip("\n") + '\n    "我有点想哭": [')
# 让 lookup_phrase 支持「关键词包含」匹配
s = s.replace('''    for k, v in EMO_PHRASES.items():
        if t == k or (len(t) <= len(k) + 3 and k in t):''','''    for k, v in EMO_PHRASES.items():
        if t == k or (len(t) <= len(k) + 14 and k in t):''')
io.open(p, "w", encoding="utf-8").write(s)
print("phrase 家族:", s.count('": ['))
