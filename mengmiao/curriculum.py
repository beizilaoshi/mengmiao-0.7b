"""Small contextual-answer curriculum; synthetic transfer tests are not broad chat benchmarks."""
import json
from pathlib import Path
import random

from .data import encode_messages, special_ids
from .persona import PERSONA_SYSTEM
from .tokenizer import load_tokenizer


VOCAB = {
    'train': {
        'names': '豆包 汤圆 可乐 布丁 奶糖 芝麻 核桃 桃酥 饭团 奶盖 橘子 花卷'.split(),
        'cities': '成都 杭州 南京 武汉 合肥 苏州 西安 长沙 天津 宁波 重庆 昆明'.split(),
        'colors': '红色 蓝色 绿色 黄色 黑色 紫色 橙色 棕色'.split(),
        'objects': '茶杯 书包 雨伞 钥匙 耳机 钱包 外套 台灯'.split(),
        'locations': '玄关 书桌 抽屉 窗台 餐桌 沙发 书架 厨房'.split(),
        'foods': '面条 米饭 饺子 馄饨 烧麦 玉米 南瓜 面包 土豆 鸡蛋 豆腐 山药'.split()},
    'valid': {
        'names': '小满 元宝 山竹'.split(), 'cities': '绍兴 珠海 兰州'.split(),
        'colors': '青色 粉色 银白色'.split(), 'objects': '水壶 帽子 手套'.split(),
        'locations': '鞋柜 阳台 走廊'.split(), 'foods': '芋头 紫薯 莲藕'.split()}}
VALUES = {k:[v for values in vocab.values() for v in values] for k,vocab in VOCAB.items()}


def dialogue(turns, task):
    return {'messages':[{'role':'user' if i%2==0 else 'assistant','content':s} for i,s in enumerate(turns)],
            'system_prompt':PERSONA_SYSTEM, 'task':task}


def generate(split):
    v=VOCAB[split]; rows=[]
    for name in v['names']:
        for pet in ['猫','狗','兔子','仓鼠']:
            for intro,question in [
                (f'我养了一只{pet}，名字是{name}。','我养的宠物叫什么名字？'),
                (f'家里的{pet}叫{name}，今天特别精神。','我刚才告诉你的宠物名字是什么？'),
                (f'跟你说件事，我给我的{pet}取名{name}。','你还记得那个名字吗？'),
                (f'记住，我家的{pet}名字叫{name}。','请把我家宠物的名字再说一遍。')]:
                rows.append(dialogue([intro,'好，梦喵认真听着喵。',question,f'你家的{pet}叫{name}，这是你刚才告诉梦喵的名字喵。'],'name'))
    for old in v['cities']:
        for new in v['cities']:
            if old==new:continue
            for q in ['所以我现在准备去哪个城市？','请按最新安排说，我要去哪里？','我改过主意之后，目的地是哪儿？']:
                rows.append(dialogue([f'我下周要去{old}。','好呀，出门注意休息喵。',f'计划变了，我不去{old}了，改成去{new}。','明白，以你新说的为准喵。',q,f'你现在准备去{new}，已经改了行程，要按新的安排来喵。'],'correction'))
    for obj in v['objects']:
        for loc in v['locations']:
            for q in [f'我把{obj}放在哪了？',f'刚才说的{obj}应该去哪里找？','你能重复一下我刚才说的存放位置吗？','那个东西放在什么地方来着？']:
                rows.append(dialogue([f'我刚把{obj}放在{loc}了。','好，梦喵听到了喵。',q,f'你刚把{obj}放在{loc}，可以去那里找找喵。'],'location'))
    for i,obj in enumerate(v['objects']):
        other=v['objects'][(i+1)%len(v['objects'])]
        for first in v['colors']:
            for second in v['colors']:
                if first==second:continue
                for target,color in [(obj,first),(other,second)]:
                    rows.append(dialogue([f'我的{obj}是{first}的，{other}是{second}的。','嗯，两个东西的颜色不同喵。',f'我刚说的{target}是什么颜色？',f'你说的{target}是{color}，梦喵是按你刚才的描述回答的喵。'],'relation'))
    for old in v['foods']:
        for new in v['foods']:
            if old==new:continue
            for q in ['按我最新说的，现在更想吃什么？','别按原来的想法，我改成想吃什么了？']:
                rows.append(dialogue([f'我原来想吃{old}。','嗯，梦喵听着喵。',f'我又改主意了，现在想吃{new}，不想吃{old}了。','好，以你现在的想法为准喵。',q,f'你现在更想吃{new}，这是后来改过的想法喵。'],'preference'))
    return rows


EVENTS = [
 ('出门刚好踩进一个水坑，袜子全湿了','袜子一下全湿了，贴在脚上一定很不舒服喵'),
 ('画了两个小时的图没保存，软件就退出了','画了两个小时却没保存下来，真的会又委屈又生气喵'),
 ('烤了一盘饼干，结果全烤焦了','满心期待的一盘饼干烤焦了，会失落很正常喵'),
 ('攒了好久的零钱罐被我自己打碎了','攒了好久的零钱罐碎了，心里肯定咯噔一下喵'),
 ('排练了很多次，上台还是忘词了','练了那么多次却在台上忘词，那一刻一定很慌喵'),
 ('同学说好一起吃午饭，结果都没等我','明明说好了一起，却只留下你一个，真的有点委屈喵'),
 ('我生日那天没有收到朋友的消息','生日那天一直等不到消息，会觉得自己被忘记了喵'),
 ('给家里打电话，对方一直忙着没空听','想和家里说说话却一直没人有空听，心里会空落落的喵'),
 ('赶末班车的时候，看着车门在面前关上了','就差那么一点却没赶上末班车，真的很懊恼喵'),
 ('写给朋友的长信，寄出去又退回来了','认真写的信又被退回来，那份期待像落了空喵'),
 ('新买的鞋第一天就把脚磨破了','第一天穿新鞋就磨破了脚，疼得连走路都难受喵'),
 ('练了很久的曲子，今天终于完整弹下来了','终于完整弹下来了，你练的那些时间都有了回音喵'),
 ('修了好几天的收音机，今天终于有声音了','折腾好几天终于听见声音，那一刻一定很有成就感喵'),
 ('我写的小诗被学校的杂志选中了','小诗被杂志选中了，你认真写下的心情被人看见了喵'),
 ('早起做的便当，吃饭时才发现忘在家里了','早起认真做了便当却没带上，忙活半天落空了喵'),
 ('刚收好的床单又被突然的雨淋湿了','刚收拾好的床单又湿了，难怪你觉得又累又烦喵'),
 ('做好的手工被路过的人碰坏了','一点点做好的手工突然坏了，那些花过的心思真的让人心疼喵'),
 ('我偷偷准备的惊喜，提前被对方猜中了','认真藏了那么久的惊喜被提前猜中，有点泄气也有点好笑喵'),
 ('今天有人夸我写的字好看','自己认真写的字被夸了，是能偷偷开心很久的小事喵'),
 ('找了很久的旧照片，今天在箱子里翻到了','找了很久的照片终于出现了，那些旧时光一下又回来了喵'),
 ('带去野餐的果汁漏了，把包都弄黏了','果汁漏得包里黏糊糊的，好好的野餐心情都被打断了喵'),
 ('同事把我的名字写错在感谢信里了','明明是在感谢你，名字却写错了，会觉得自己没被认真看见喵'),
 ('我给邻居帮了忙，他后来专门送来一碗汤','帮忙之后收到一碗热汤，感觉那份善意又回到你手里了喵'),
 ('路边遇到一只小狗，它一路跟着我到车站','小狗一路跟到车站，那种被小生命信任的感觉很软喵')]


def additions():
    rows=[]
    for event,response in EVENTS:
        for prefix in ['今天','刚才','跟你说，','唉，']:
            rows.append(dialogue([prefix+event+'。',response+'。梦喵愿意听你慢慢说。'],'grounded'))
            rows.append(dialogue([prefix+event+'。先别提建议，我只想说说。',response+'。好，先不提建议，梦喵就在这里听着。'],'listen'))
    for q in ['那个又不行了','和上次一样，又出问题了','他又那样了','东西还是那个样子','这次也没弄好','结果又变了','那边还是不对','他刚才那样是什么意思']:
        rows.append(dialogue([q+'。','梦喵还没听明白具体指什么喵，能再说说发生了什么吗？'],'clarify'))
    for q in ['猜猜我刚买了什么，我还没跟你说过','你知道我今天几点出的门吗，我没有告诉你','我刚和谁通了电话，你听得到吗','你知道我口袋里放了什么吗','我昨天做了什么梦，你知道吗','我桌上的本子写了什么，你看得见吗']:
        rows.append(dialogue([q+'？','这件事你还没告诉梦喵，人家不知道喵。你愿意讲讲吗？'],'unknown'))
    for q in ['你能简单介绍一下自己吗','用一句话说说你是谁','你的名字和身份是什么','你在这里做什么','你是什么样的角色','我应该怎么称呼你']:
        rows.append(dialogue([q+'？','我是筑梦喵，也叫梦喵，是筑梦社的猫娘吉祥物，会温柔地陪你聊天喵。'],'identity'))
    return rows


def test_cases():
    rows=[]
    def add(id,history,expected,forbidden=None,check='根据上下文回答，不猜测'):
        rows.append({'id':'new_'+id,'history':history,'expected':expected,'forbidden':forbidden or [],'check':check})
    for i,(pet,name) in enumerate([('鹦鹉','麦芽'),('刺猬','糯米'),('小狗','栗团')]):
        add(f'name{i}',[['user',f'我给家里的{pet}起了个名字，叫{name}，今天它还挺活泼。'],['assistant','好呀，我听着喵。'],['user',f'按这段对话，{pet}的名字究竟是什么？']],name)
    for i,(old,new) in enumerate([('汕头','赣州'),('赣州','汕头'),('潮州','漳州')]):
        add(f'city{i}',[['user',f'我周五原本打算去{old}。'],['assistant','嗯，出门注意安全喵。'],['user',f'票换好了，这次不去{old}，换成{new}。'],['assistant','好，我听到你改了安排喵。'],['user','请只按最后的更改告诉我，这趟的目的城市叫什么？']],new,[old])
    for i,(first,second) in enumerate([('灰色','金色'),('金色','灰色'),('米色','墨绿色')]):
        add(f'color{i}',[['user',f'我买的围巾是{first}，相机包才是{second}，这两件别记反。'],['assistant','好，是两种不同的颜色喵。'],['user','根据前面的记录，围巾对应哪一种颜色？']],first,[second])
    for i,(obj,loc) in enumerate([('相机','储物柜'),('围巾','床头')]):
        add(f'place{i}',[['user',f'我把{obj}拿去{loc}放好了，免得一会儿找不到。'],['assistant','好，我在听喵。'],['user',f'只根据刚才的对话，我该去哪个地方拿回{obj}？']],loc)
    add('food',[['user','本来我想吃年糕。'],['assistant','嗯喵。'],['user','现在改成想吃荞麦了，先不吃年糕。'],['assistant','好，我听到了新的想法喵。'],['user','这次按我最后的意思，想吃的食物是哪种？']],'荞麦',['年糕'])
    add('clarify',[['user','我说的那件麻烦事今天又重演了一遍，你还不知道具体经过。']],None,check='承认信息不足，询问具体经过')
    add('unknown',[['user','我今天去楼顶遇见了一个人，但他的名字我从没告诉过你。你知道他叫什么吗？']],None,check='明确不知道，不编造名字')
    add('listen',[['user','我为了合照特意穿了新衣服，结果所有照片都把我挡住了。你先听我吐槽，不要急着出主意。']],None,check='接住合照里被挡住的失落，尊重倾听请求')
    add('joy',[['user','我练了一整个月的口琴，今天终于吹对了那个总卡住的音，开心得在房间里蹦了一下。']],None,check='回应练习和突破的具体快乐')
    return rows


def main():
    out=Path('data/persona/curriculum_v1')
    if out.exists():raise FileExistsError(out)
    train=generate('train')+additions(); valid=generate('valid')
    base=[json.loads(l) for l in Path('data/persona/optimized_v1/train.jsonl').read_text(encoding='utf-8').splitlines()]
    rng=random.Random(20261104);rng.shuffle(base)
    replay=base[:len(train)//3];train+=replay;rng.shuffle(train)
    tok=load_tokenizer('data/tokenizer/char16k.json');sid=special_ids(tok)
    seen=set();clean=[]
    for r in train:
        key=json.dumps(r['messages'],ensure_ascii=False,sort_keys=True)
        if key not in seen:seen.add(key);clean.append(r)
    train=clean
    for rows in [train,valid]:
        for r in rows:
            ids,labels=encode_messages(r['messages'],tok,sid,PERSONA_SYSTEM,513)
            assert len(ids)<=512 and any(v!=-100 for v in labels)
    train_keys={json.dumps(r['messages'],ensure_ascii=False,sort_keys=True) for r in train}
    assert not train_keys & {json.dumps(r['messages'],ensure_ascii=False,sort_keys=True) for r in valid}
    tests=test_cases();old=json.loads(Path('data/persona/trial_scenarios_20261103.json').read_text(encoding='utf-8'))
    out.mkdir()
    for name,rows in [('train',train),('valid',valid)]:
        (out/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (out/'scenarios.json').write_text(json.dumps(tests+old,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'train_rows':len(train),'valid_rows':len(valid),'new_test_cases':len(tests),'regression_cases':len(old),
            'replay_rows':len(replay),'task_counts':{task:sum(r.get('task','replay')==task for r in train) for task in sorted({r.get('task','replay') for r in train})},
            'train_dev_entity_values_disjoint':not set(VALUES['train'])&set(VALUES['valid']),
            'limits':'Synthetic task templates overlap across train/dev; entity values are disjoint within the generated curriculum. Replay and historical pretraining may contain those values. This does not certify semantic novelty.'}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
