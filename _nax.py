import re, json
from mengmiao import qqchat as q
POKE = re.compile(r"(拍了拍|揉了揉|戳了戳|摸了摸|亲了亲|抱了抱|捏了捏|踢了踢|拍了拍|的肩膀|的脸|的头)")
path = r"D:\文件\QQChatExporter\exports\group_纳西妲_1079904385_20261101_143943627.txt"
msgs=[]
for s,t,txt in q.parse_file(path):
    c=q.clean(txt)
    if q.ok(c): msgs.append(c)
from collections import Counter
print("纳西妲清洗后", len(msgs))
# 看看都在聊什么
kw = Counter()
for m in msgs:
    for k in ('图','画','模型','卡','抽','服务器','群','吃','睡','上班','累','难受','喜欢','猫'):
        if k in m: kw[k]+=1
print(kw.most_common())
print("--- 随机 12 条 ---")
import random
for m in random.Random(5).sample(msgs, 12):
    print("  ", m[:60])
