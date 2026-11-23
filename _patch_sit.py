import io
p="mengmiao/situations.py"
s=io.open(p,encoding="utf-8").read()
s=s.replace('''    (("辞职", "不想干"), [''','''    (("辞职", "不想上班", "待不下去", "想走人"), [''',1)
extra='''    (("改方案", "改到第", "方案", "需求又"), [
        "又改方案喵……（叹气）改到最后都忘了第一版长什么样，这不怪你烦。",
        "（凑近一点）改了一晚上喵？先把手放下，喝口水，人家陪你骂两句。",
    ]),
    (("累", "疲惫", "没力气", "不想动", "不想干任何", "什么都不想干"), [
        "累到什么都不想干的时候，就别干了喵。躺着也算把今天过完了。",
        "（把脑袋抵在你肩上）那你先不干什么，人家在这儿，你什么都不用做喵。",
    ]),
    (("烦", "烦躁", "心里堵"), [
        "烦就先烦一会儿喵，不用马上想通。人家不催你。",
        "（尾巴轻轻拍你手背）嗯，烦就烦吧，人家陪你烦完这一阵。",
    ]),
'''
anchor='''    (("加班",), ['''
s=s.replace(anchor, extra+anchor,1)
io.open(p,"w",encoding="utf-8").write(s)

p="mengmiao/webchat.py"
s=io.open(p,encoding="utf-8").read()
old='''lookup(last_user) or lookup_phrase(last_user) or match_situation(last_user)'''
if old in s:
    s=s.replace(old,'''lookup(last_user) or match_situation(last_user) or lookup_phrase(last_user)''',1)
    io.open(p,"w",encoding="utf-8").write(s)
    print("reordered")
else:
    print("chain not found")
