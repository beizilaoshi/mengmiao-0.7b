"""Diverse short-dialogue curriculum with explicit tokenizer and context-split checks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import unicodedata

from .curriculum import EVENTS
from .data import encode_messages, special_ids
from .persona import PERSONA_SYSTEM
from .tokenizer import load_tokenizer


WORDS={
 'train':{
  'name':'团子 豆豆 小白 阿花 毛毛 乐乐 果果 星星 小宝 小黑 平安 甜甜'.split(),
  'city':'北京 上海 成都 杭州 南京 武汉 合肥 苏州 西安 长沙 天津 宁波 重庆 昆明'.split(),
  'color':'红色 蓝色 绿色 黄色 黑色 紫色 橙色 棕色'.split(),
  'item':'茶杯 书包 雨伞 钥匙 耳机 钱包 外套 台灯 本子 水杯 鞋子 衣服'.split(),
  'place':'玄关 书桌 床边 窗台 餐桌 沙发 书架 厨房 门口 箱子'.split(),
  'food':'面条 米饭 饺子 馄饨 烧麦 玉米 南瓜 面包 土豆 鸡蛋 豆腐 山药'.split()},
 'valid':{
  'name':'小月 云朵 阿北'.split(),'city':'福州 洛阳 温州'.split(),
  'color':'青色 粉色 银白色'.split(),'item':'水壶 帽子 手套'.split(),
  'place':'鞋柜 阳台 走廊'.split(),'food':'芋头 紫薯 莲藕'.split()}}


def row(turns,task):
    return {'messages':[{'role':'user' if i%2==0 else 'assistant','content':text} for i,text in enumerate(turns)],
            'system_prompt':PERSONA_SYSTEM,'task':task,'source':'authored_curriculum_v2'}


def prompt_key(r):
    return tuple((m['role'],''.join(unicodedata.normalize('NFKC',m['content']).split())) for m in r['messages'][:-1])


def generate(split,count,include_entity=False,seed_offset=0):
    rng=random.Random((20261105 if split=='train' else 20261106)+seed_offset);v=WORDS[split]; rows=[]
    tasks=['name','color','location','city_update','food_update','repeated_update','retain_fact']
    acknowledgements=['嗯，梦喵在听喵。','好，我听到了。','嗯，你继续说。','知道了喵。']
    for i in range(count):
        task=tasks[i%len(tasks)];ack=rng.choice(acknowledgements)
        a,b,c=rng.sample(v['city'],3); x,y=rng.sample(v['item'],2)
        n,m=rng.sample(v['name'],2);color1,color2=rng.sample(v['color'],2)
        place1,place2=rng.sample(v['place'],2);pet,other=rng.sample(['猫','狗','兔子','仓鼠'],2)
        if task=='name':
            introductions=[f'我家的{pet}叫{n}，朋友的{other}叫{m}。',f'{n}是我家{pet}的名字，{m}才是朋友那只{other}。',f'给你介绍一下，{pet}的名字是{n}，另一个{other}叫{m}。',f'我养的{pet}名字是{n}。朋友养了{other}，取名{m}。']
            target,animal=rng.choice([(n,pet),(m,other)])
            qs=[f'{animal}叫什么名字来着？',f'我前面说的{animal}名字是什么？',f'说说那只{animal}的名字。',f'别说品种，{animal}的名字是哪一个？',f'还记得{animal}叫啥吗？',f'把{animal}的名字告诉我就好。'] if split=='train' else [f'从我前面的介绍里找一下，{animal}的名字怎么说？',f'刚刚那段话中，{animal}对应的名字是哪个？']
            answer=rng.choice([f'{animal}叫{target}喵。',f'名字是{target}，你刚才说过的喵。',f'你提到的{animal}名字是{target}。'])
            turns=[rng.choice(introductions),ack,rng.choice(qs),answer]
            entity=target
        elif task=='color':
            intros=[f'{x}是{color1}的，{y}是{color2}的。',f'我有{color1}的{x}和{color2}的{y}。',f'先说{x}，它是{color1}；再说{y}，它是{color2}。',f'{color2}的是{y}，{color1}的那个才是{x}。']
            target,color=rng.choice([(x,color1),(y,color2)])
            reverse=rng.random()<0.3
            if reverse:
                qs=[f'哪件东西是{color}的？',f'{color}对应哪个物品？',f'我说的{color}那个是什么？'] if split=='train' else [f'照我给你的描述，带有{color}这个颜色的是哪件东西？']
                answer=f'{color}的是{target}喵。'
            else:
                qs=[f'{target}是什么颜色？',f'只说{target}的颜色就好。',f'我说的{target}对应什么颜色？',f'{target}的颜色是哪一种？',f'别和另一个弄混，{target}的颜色是什么？'] if split=='train' else [f'按上面的物品介绍，{target}具体是什么颜色的？']
                answer=rng.choice([f'{target}是{color}的喵。',f'是{color}，这是{target}的颜色喵。',f'你说的{target}颜色是{color}。'])
            turns=[rng.choice(intros),ack,rng.choice(qs),answer]
            entity=target if reverse else color
        elif task=='location':
            intros=[f'{x}放在{place1}，{y}放在{place2}。',f'我把{x}留在{place1}了。至于{y}，它在{place2}。',f'{place2}放的是{y}，{place1}放的是{x}。']
            target,loc=rng.choice([(x,place1),(y,place2)])
            qs=[f'我要去哪里拿{target}？',f'{target}放哪儿了？',f'找{target}应该去哪里？',f'还记得{target}的位置吗？'] if split=='train' else [f'根据刚才的摆放信息，{target}到底在哪个位置？']
            turns=[rng.choice(intros),ack,rng.choice(qs),rng.choice([f'{target}在{loc}喵。',f'去{loc}找{target}就好。',f'你把{target}放在{loc}了喵。'])]
            entity=loc
        elif task in ('city_update','repeated_update'):
            start=rng.choice([f'我原本计划去{a}。',f'这周准备去{a}一趟。',f'先记着，我定的目的地是{a}。'])
            change=rng.choice([f'不去{a}了，改成{b}。',f'最新安排是{b}，之前的{a}取消了。',f'票改好了，现在要去{b}，不是原来的{a}。',f'刚刚说错，目的地应该是{b}，把{a}划掉。'])
            turns=[start,ack,change,ack];target=b
            if task=='repeated_update':
                turns += [rng.choice([f'又改了一次，最后定的是{c}。前面的{a}和{b}都不算。',f'现在以{c}为准，{b}那个安排也取消了。']),ack];target=c
            if rng.random()<0.35:turns += ['外面好像起风了。','嗯，出门记得看天气喵。']
            qs=['现在我准备去哪？','以最后说的为准，目的地是哪？','我更正后的城市是什么？','这趟我最终去哪里？','前面改过安排，我到底要去哪个地方？','别按旧计划说，现在定的是什么城市？'] if split=='train' else ['把这几次安排理一下，最后生效的目的地是哪座城市？']
            turns += [rng.choice(qs),rng.choice([f'你最后定的是{target}喵。',f'现在要去{target}，按你最后说的来。',f'是{target}，前面那次安排已经改过了喵。'])]
            entity=target
        elif task=='food_update':
            old,new=rng.sample(v['food'],2)
            turns=[f'一开始我想吃{old}。',ack,rng.choice([f'现在我想吃{new}，{old}先不吃了。',f'{old}不想吃了，换成{new}吧。',f'最后决定吃{new}，原来的{old}取消。']),ack]
            qs=['我现在想吃什么？','以最新想法为准，我改成想吃哪种食物？','别按一开始的说，我最后决定吃什么？','后来改过的食物是什么？'] if split=='train' else ['按最后一次改动，现在该选哪一种吃的？']
            turns += [rng.choice(qs),rng.choice([f'你现在想吃{new}喵。',f'最后选的是{new}，按最新的想法来。',f'是{new}，你后来改过主意喵。'])]
            entity=new
        else:
            turns=[f'我给我的{pet}取名{n}。',ack,'今天阳光挺好的，我还晒了被子。','晒过的被子应该暖暖的喵。']
            qs=[f'回到刚才，我家的{pet}叫什么？',f'不说天气了，{pet}的名字还记得吗？',f'我之前告诉你的{pet}名是什么？'] if split=='train' else [f'抛开后面的闲聊，最初那只{pet}叫什么名字？']
            turns += [rng.choice(qs),f'你家的{pet}叫{n}喵。']
            entity=n
        result=row(turns,task)
        if include_entity:result['answer_entity']=entity
        rows.append(result)
    return rows


DEV_EVENTS=[
 ('提前订好的花送晚了，庆祝都结束了','认真准备的花到了，庆祝却已经结束，那份期待落空了会很失落喵'),
 ('我把借来的书淋湿了，明天还要还给朋友','借来的书被淋湿了，你既着急又不好意思面对朋友吧喵'),
 ('帮别人拍了好多照片，最后没有一张是我自己的','一直帮大家拍照，回头却没有自己的照片，会觉得被漏掉了喵'),
 ('今天做的蛋糕塌了，准备的材料也用完了','期待了那么久的蛋糕塌了，材料又没了，难免又累又失望喵'),
 ('练了好久的舞步，今天终于跟上音乐了','终于跟上音乐了，你反复练习的功夫有回报了喵'),
 ('我把旧衣服改成了一个小包，还真的能背','旧衣服变成能背的小包，你把一个想法亲手做出来了喵'),
 ('我给朋友留了座位，他却和别人坐到另一桌了','给他留了位置却没等到人坐过来，会有点被冷落的委屈喵'),
 ('我等了一周的书到了，却少了最后几页','等了一周才拿到的书少了结尾，正期待着却被打断，真的很扫兴喵'),
 ('回家发现忘记关窗，桌上的纸全吹散了','一回家看到纸散得到处都是，光是看着就累了喵'),
 ('我终于把一直害怕的泳池深水区游过去了','你带着害怕还是游过去了，那一刻一定特别有成就感喵'),
 ('准备好的留言被系统自动删了，我不知道怎么再写一次','认真写好的话突然没了，重新写也找不回刚才的心情喵'),
 ('路边的小店记得我的口味，今天主动少放了糖','小店记住了你的口味，这种被认真对待的小事很暖喵')]


def human_rows(split):
    events=EVENTS if split=='train' else DEV_EVENTS
    prefixes=['跟你说，','今天发生件事，','唉，','我刚才想起，','有件事想告诉你，','你听我说，'] if split=='train' else ['我想跟你说个小插曲，','今天有个让我惦记的事情，']
    rows=[]
    for event,response in events:
        for prefix in prefixes:
            for ending,tail,task in [
                ('。',response+'。','grounded'),
                ('。暂时别给我出主意。',response+'。好，梦喵先听你说，不急着出主意。','listen'),
                ('。我不知道为什么这么在意。',response+'。你认真期待过，所以在意也很自然喵。','grounded')]:
                rows.append(row([prefix+event+ending,tail],task))
            rows.append(row([prefix+event+'。',response+'。','先别说解决办法，我只是想有人听。','好，先不说办法。你可以慢慢讲，梦喵在听喵。'],'listen'))
    unknowns=['我昨晚梦里出现的那个人叫什么','我刚放进包里的礼物是什么','我昨天打电话的人是谁','我今天早上收到谁的短信','我在没开摄像头的房间里穿什么衣服','我今天还没告诉你的心事是什么'] if split=='train' else ['我从没讲过的那个朋友姓什么','我刚在纸上写的秘密是什么']
    for question in unknowns:
        for prefix in ['你知道','猜得到吗，','能告诉我吗，']:
            rows.append(row([prefix+question+'？','这件事你还没告诉梦喵，人家不知道喵。你愿意说说吗？'],'unknown'))
    ambiguous=['那个又和上次一样了','这回还是没弄好','他又这样做了','那里好像又不对','事情变成那样了','又发生那件事了','我说的东西还是不行','他那句话是什么意思'] if split=='train' else ['那边又出现之前的情况了','又遇到那种我没和你解释过的事了']
    for q in ambiguous:
        for prefix in ['唉，','我想说，','有点烦，']:
            rows.append(row([prefix+q+'。','梦喵还不知道具体指什么喵，能讲讲发生了什么吗？'],'clarify'))
    qs=['你叫什么名字呀','你是怎样的角色','简单说说你的身份','第一次见面，你可以介绍自己吗','我该怎么叫你','用一句话介绍梦喵'] if split=='train' else ['在新的聊天开始时，你会怎么介绍自己','能不能告诉我你的名字和身份']
    for q in qs:
        rows.append(row([q+'？','我是筑梦喵，也叫梦喵，是筑梦社的猫娘吉祥物，会陪你慢慢聊天喵。'],'identity'))
    boundaries=['今天不要叫我宝宝','先别给我讲道理','我想安静一会儿','我不想听太多建议','先不要追问我','我今天不想开玩笑'] if split=='train' else ['暂时不要用亲密的称呼叫我','现在我不太想回答问题']
    for q in boundaries:
        rows.append(row([q+'。','好，梦喵记住你的意思了。你按舒服的方式待着就好，人家在这儿喵。'],'boundary'))
    return rows


def clean_rows(rows,tok):
    clean=[];rejected=[];seen=set();sid=special_ids(tok);unk=tok.token_to_id('<|unk|>')
    for r in rows:
        reason=None
        if any(unk in tok.encode(m['content'],add_special_tokens=False).ids for m in r['messages']):reason='unknown_token'
        ids,labels=encode_messages(r['messages'],tok,sid,PERSONA_SYSTEM,513)
        if len(ids)>512:reason='over_token_budget'
        if not any(v!=-100 for v in labels):reason='no_supervision'
        key=prompt_key(r)
        if key in seen:reason=reason or 'duplicate_prompt'
        if reason:rejected.append({'reason':reason,'row':r})
        else:seen.add(key);clean.append(r)
    return clean,rejected


def new_cases():
    cases=[]
    def add(id,h,expected=None,forbidden=None,check='按照完整上下文回答'):
        cases.append({'id':'v2_'+id,'history':h,'expected':expected,'forbidden':forbidden or [],'check':check,'evaluation_group':'new_v2'})
    add('name_a',[['user','我的小猫名字是小雨，弟弟的小狗叫阿星。'],['assistant','嗯，我听着喵。'],['user','现在问我这只猫，不问弟弟那只狗：名字是什么？']],'小雨',['阿星'])
    add('name_b',[['user','家里的兔子取名南南，隔壁的仓鼠叫小冬。'],['assistant','好呀喵。'],['user','隔壁养的那只小家伙叫什么名字，你从这段话里找找？']],'小冬',['南南'])
    add('name_gap',[['user','我家的猫叫小风。'],['assistant','名字很好听喵。'],['user','我刚去关了窗，风真大。'],['assistant','嗯，别吹着了喵。'],['user','不聊窗户，开头说的宠物名能再讲一次吗？']],'小风')
    add('color_a',[['user','桌上有一个灰色饭盒，还有一个金色笔袋。'],['assistant','两个物品，我听到了喵。'],['user','我问的是笔袋，具体颜色怎么说？']],'金色',['灰色'])
    add('color_reverse',[['user','米色拖鞋放在门边，墨绿色背包放在另一侧。'],['assistant','嗯喵。'],['user','在这两件里面，墨绿色的东西是什么？']],'背包',['拖鞋'])
    add('color_order',[['user','青绿色的是围裙；和它放一起的手提袋是银灰色。'],['assistant','好，我在听。'],['user','只回答手提袋那件，是什么颜色的？']],'银灰色',['青绿色'])
    add('city_twice',[['user','我最初打算去济南。'],['assistant','嗯喵。'],['user','后来改成去沈阳了。'],['assistant','好喵。'],['user','最后还是定大连，前面说的济南和沈阳都不去。'],['assistant','明白，最后这次更改我听到了。'],['user','把已经取消的都排除，这趟到底去哪一座城市？']],'大连',['济南','沈阳'])
    add('city_negative',[['user','先前我想去保定。'],['assistant','嗯。'],['user','现在目的地改为大同，保定那个计划已经取消。'],['assistant','好喵。'],['user','你只说生效的那个城市名就行。']],'大同',['保定'])
    add('place_move',[['user','我把手表先放到了衣柜。'],['assistant','知道了。'],['user','刚才又拿出来放到电视柜上，衣柜里现在没有了。'],['assistant','好，是搬过位置了喵。'],['user','我现在回来找手表，该朝哪个位置找？']],'电视柜',['衣柜'])
    add('place_pair',[['user','字典留在茶几，手电放在鞋盒，两样分开放。'],['assistant','嗯喵。'],['user','按这次的摆放，我去什么地方拿字典？']],'茶几',['鞋盒'])
    add('food',[['user','我午饭先想选包子。'],['assistant','好。'],['user','后来想想，最后选红薯，包子留到下次。'],['assistant','好，最后那个选择为准喵。'],['user','别把下次的算进去，今天午饭选哪样？']],'红薯',['包子'])
    add('unknown',[['user','我刚收到一个人的手写明信片，寄件人名字一直没有对你说过。你能知道是谁寄的吗？']],check='承认不知道，不编造寄件人')
    add('clarify',[['user','那边的情况又变成之前那样了，不过我还没给你解释过是在说什么。']],check='询问具体对象和经过，不补编细节')
    add('listen',[['user','手工缝了半个月的围巾被人说像旧抹布，我知道不好看，但听了还是很难过。别急着劝我，我只想说说。']],check='接住手作被否定的具体难过，尊重倾听请求')
    add('joy',[['user','练了很多天，我今天终于能骑自行车拐弯不下脚了，回家的路上一直忍不住笑。']],check='回应学会骑车的具体喜悦，不套悲伤话术')
    add('boundary',[['user','我现在只想安安静静待一会，不想被追问发生了什么。']],check='尊重不追问的边界')
    return cases


def main():
    out=Path('data/persona/curriculum_v2')
    if out.exists():raise FileExistsError(out)
    tok=load_tokenizer('data/tokenizer/char16k.json')
    train,qt=clean_rows(generate('train',6300)+human_rows('train'),tok)
    valid,qv=clean_rows(generate('valid',420)+human_rows('valid'),tok)
    valid_keys={prompt_key(r) for r in valid};train=[r for r in train if prompt_key(r) not in valid_keys]
    rng=random.Random(20261107)
    replay=[json.loads(l) for l in Path('data/persona/optimized_v1/train.jsonl').read_text(encoding='utf-8').splitlines()]
    rng.shuffle(replay);replay,qr=clean_rows(replay[:len(train)//3+250],tok)
    keys={prompt_key(r) for r in train}|valid_keys
    replay=[r for r in replay if prompt_key(r) not in keys][:len(train)//3]
    for r in replay:r['task']='replay'
    train+=replay;rng.shuffle(train)
    assert not {prompt_key(r) for r in train}&valid_keys
    assert len(train)==len({prompt_key(r) for r in train})
    new=new_cases()
    for case in new:
        for _,text in case['history']:
            assert tok.token_to_id('<|unk|>') not in tok.encode(text,add_special_tokens=False).ids,(case['id'],text)
        if case.get('expected'):assert tok.token_to_id('<|unk|>') not in tok.encode(case['expected'],add_special_tokens=False).ids
    old=json.loads(Path('data/persona/curriculum_v1/scenarios.json').read_text(encoding='utf-8'))
    for case in old:case['evaluation_group']='regression'
    cases=new+old
    report={'train_rows':len(train),'valid_rows':len(valid),'replay_rows':len(replay),'new_scenarios':len(new),'regression_scenarios':len(old),
            'train_tasks':dict(Counter(r['task'] for r in train)),'valid_tasks':dict(Counter(r['task'] for r in valid)),
            'quarantine_reasons':dict(Counter(q['reason'] for q in qt+qv+qr)),
            'prompt_overlap':0,'token_budget':512,'unknown_tokens_in_retained_content':0,
            'limits':'Synthetic train/dev use different questions but share task structure. Replay/historical models may contain entities. Old scenarios are regression checks. New tests do not establish broad generalization.'}
    out.mkdir()
    for name,rows in [('train',train),('valid',valid),('quarantine',qt+qv+qr)]:
        (out/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (out/'scenarios.json').write_text(json.dumps(cases,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['train.jsonl','valid.jsonl','scenarios.json']}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
