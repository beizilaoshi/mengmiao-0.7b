"""查漏第二批：换一批没覆盖过的说法。"""
from mengmiao.advice import answer as advice_answer
from mengmiao.answers import lookup, lookup_phrase
from mengmiao.private import answer as private_answer
from mengmiao.refuse import answer as refuse_answer
from mengmiao.situations import boundary, match

ITEMS = [
    "今天下雨了但我没带伞", "天气突然变冷了", "太阳晒得人发晕",
    "我想学画画", "想学吉他", "报了健身房一直没去", "想开始跑步",
    "我家的狗拆家了", "猫抓坏了沙发", "养的花开了",
    "想出去旅游但没假", "抢不到火车票", "机票太贵了",
    "小孩不肯写作业", "孩子在幼儿园被欺负", "带娃好累",
    "同事抢我的功劳", "开会没人听我说话", "领导总在下班前派活",
    "邻居半夜装修", "楼上老是拖椅子", "楼下的狗一直叫",
    "网购被坑了", "退货退不了", "商家不发货",
    "外卖等了一个小时", "外卖洒了", "餐厅服务很差",
    "银行卡被冻结", "手机收到诈骗短信", "被人加微信推销",
    "地铁又晚点", "公交车等半天", "打车被绕路",
    "过年不想回家", "亲戚总问工资", "被催婚催得烦",
    "同学找我借钱", "老朋友渐渐不联系了", "加了很多人但没话聊",
    "每天都在刷手机", "熬夜改不掉", "早上起不来",
]


def chain(text):
    return (lookup(text) or boundary(text) or refuse_answer(text)
            or match(text) or lookup_phrase(text)
            or advice_answer(text) or private_answer(text))


def main():
    miss = [t for t in ITEMS if not chain(t)]
    print(f"共 {len(ITEMS)} 条，接住 {len(ITEMS)-len(miss)}，漏 {len(miss)} = {len(miss)*100//len(ITEMS)}%")
    for t in miss:
        print(" -", t)


if __name__ == "__main__":
    main()
