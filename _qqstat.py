import re
from mengmiao import qqchat as q

BOT = re.compile(r"(主人|萝莉|本鲸|小缇|缇安|缇宁|猫娘|亲亲|抱抱|贴贴|捏脸|色色|lora|提示词|出图|跑图|咒语|draw|模型|炼丹|novelai|sd|mj)", re.I)
JP = re.compile(r"[\u3040-\u30ff]")

def stats(path, label):
    msgs = []
    for s, t, txt in q.parse_file(path):
        c = q.clean(txt)
        if not q.ok(c):
            continue
        msgs.append((s, t, c))
    print(f"{label}: 原始过清洗 {len(msgs)}")
    good = [m for m in msgs if not BOT.search(m[2]) and not JP.search(m[2])]
    print(f"  去掉扮演/AI绘图/日文后 {len(good)}")
    lens = [len(m[2]) for m in good]
    print(f"  平均句长 {sum(lens)/max(1,len(lens)):.1f}")
    for m in good[:6]:
        print("   ", m[2][:50])

stats(r"D:\文件\QQChatExporter\exports\group_筑梦社_-_咖啡馆_638500178_20261101_144021226.txt", "筑梦社")
stats(r"D:\文件\QQChatExporter\exports\group_纳西妲_1079904385_20261101_143943627.txt", "纳西妲")
