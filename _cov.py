"""查漏：把一堆真实说法过一遍表链（不需要模型），列出没接住的。"""
from mengmiao.advice import answer as advice_answer
from mengmiao.answers import lookup, lookup_phrase
from mengmiao.private import answer as private_answer
from mengmiao.refuse import answer as refuse_answer
from mengmiao.situations import boundary, match

ITEMS = [
    # 工作
    "今天开会开到六点", "领导又给我派了新活", "我做的方案被否了", "同事请假活都压我这",
    "公司要裁员了,我好慌", "客户又改需求", "我投的简历没回音", "面试没过",
    "试用期要到了", "同事升职了我没有", "每天通勤两小时", "老板画大饼",
    # 学习
    "期末考要来了", "论文写不出来", "实验做不出来", "英语四级没过",
    "想考研但家里不让", "上课听不懂", "老师布置的作业太多了", "背书背不进去",
    # 家庭
    "我妈又打电话来催", "我爸身体不好", "过年回家要花钱", "家里让我考公务员",
    "我姐结婚我要随礼", "我妈总翻我东西", "跟爸妈说不通", "家里催我买房",
    # 感情
    "他好几天没回我消息", "我们吵架了", "他好像不喜欢我了", "异地恋好难",
    "分手了我还在想他", "他家里不喜欢我", "相亲对象很敷衍", "我喜欢的人有对象了",
    # 钱
    "这个月钱不够花", "信用卡要还了", "想存钱但存不下来", "买东西买贵了",
    "借钱给朋友要不回来", "房租又涨了", "工资太低", "花呗分期还不完",
    # 身体
    "最近总失眠", "腰疼", "眼睛干", "吃不下饭", "胃不舒服",
    "体检报告有异常", "牙齿疼", "老是掉头发",
    # 人际
    "朋友约我但我不想去", "同学聚会不想参加", "被拉进群聊很烦", "有人找我帮忙我不想帮",
    "室友太吵", "跟朋友闹别扭了", "被人误会了", "我不太会拒绝别人",
    # 生活
    "今天起晚了", "地铁好挤", "外卖送错了", "洗衣机不转了", "水管漏了",
    "停水了", "网断了", "空调坏了", "快递丢了", "电费好贵",
    # 情绪
    "最近什么都不想做", "感觉自己很失败", "好焦虑", "好孤独",
    "心里空空的", "突然很想哭", "压力好大", "觉得自己没朋友",
]


def chain(text):
    return (lookup(text) or boundary(text) or refuse_answer(text)
            or match(text) or lookup_phrase(text)
            or advice_answer(text) or private_answer(text))


def main():
    miss = []
    for t in ITEMS:
        hit = chain(t)
        if not hit:
            miss.append(t)
    print(f"共 {len(ITEMS)} 条，表链接住 {len(ITEMS) - len(miss)} 条，漏 {len(miss)} 条 = {len(miss)*100//len(ITEMS)}%")
    for t in miss:
        print(" -", t)


if __name__ == "__main__":
    main()
