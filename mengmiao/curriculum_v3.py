"""Short factual answers with explicit entity metadata, plus replay for an anchoring loss."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from .curriculum_v2 import generate,human_rows,clean_rows,prompt_key,row
from .tokenizer import load_tokenizer


def factual_rows(split,count):
    rows=generate(split,count,include_entity=True,seed_offset=0 if split=='train' else 700)
    rng=random.Random(20261108 if split=='train' else 20261109)
    for r in rows:
        entity=r['answer_entity']
        r['messages'][-1]['content']=rng.choice([f'{entity}喵。',f'是{entity}喵。',f'{entity}，梦喵记住了。'])
        r['source']='authored_entity_curriculum_v3'
    return rows


def scenarios():
    cases=[]
    def add(id,h,expected=None,forbidden=None,check='正确引用上下文里的事实'):
        cases.append({'id':'v3_'+id,'history':h,'expected':expected,'forbidden':forbidden or [],'check':check,'evaluation_group':'new_v3'})
    add('name_first',[['user','家里的小猫取名阿月，我弟弟的小狗叫小米。'],['assistant','嗯，梦喵听着。'],['user','我要你回想我这只猫的名字，应该叫什么？']],'阿月',['小米'])
    add('name_second',[['user','我养的仓鼠叫小雪，姐姐养的兔子叫阿林。'],['assistant','好呀喵。'],['user','这段介绍中，姐姐那只兔子的名字是哪一个？']],'阿林',['小雪'])
    add('name_gap',[['user','我的猫名字是安安。'],['assistant','听到了喵。'],['user','我刚把水烧开了。'],['assistant','嗯，小心烫喵。'],['user','回到宠物那件事，你还记得我给它起的名字吗？']],'安安')
    add('color_first',[['user','这里的水桶是天蓝色，花盆是深红色，别搞混。'],['assistant','好喵。'],['user','请从这段描述里找水桶的颜色。']],'天蓝色',['深红色'])
    add('color_second',[['user','灰白色的笔盒和浅黄色的书袋是我刚买的。'],['assistant','嗯喵。'],['user','我只问书袋那件，给它配的是什么颜色？']],'浅黄色',['灰白色'])
    add('color_inverse',[['user','浅紫色的是睡衣，深蓝色的是毛巾。'],['assistant','好，我听着。'],['user','按刚才的搭配，深蓝色对应什么东西？']],'毛巾',['睡衣'])
    add('city_once',[['user','最开始我定的是去淄博。'],['assistant','好呀喵。'],['user','行程改为潍坊，淄博那一站我不去了。'],['assistant','知道你改过安排了喵。'],['user','把取消的排掉，给我现在要去的城市名。']],'潍坊',['淄博'])
    add('city_twice',[['user','起先我想去岳阳。'],['assistant','嗯。'],['user','接着换成襄阳了。'],['assistant','好。'],['user','最后我还是去衡阳，先前说的两处都取消。'],['assistant','好，最后一次为准。'],['user','按最后一次修改，我应该去哪里？']],'衡阳',['岳阳','襄阳'])
    add('place_first',[['user','水彩笔收进纸箱，剪刀放进工具盒。'],['assistant','听到了喵。'],['user','根据我收拾东西的那段话，拿水彩笔应该去哪找？']],'纸箱',['工具盒'])
    add('place_second',[['user','左边的书柜放相册，右边的电视柜放闹钟。'],['assistant','嗯喵。'],['user','我现在找的是闹钟，你该告诉我哪个位置？']],'电视柜',['书柜'])
    add('food_update',[['user','我先是想吃汤面。'],['assistant','嗯。'],['user','最后还是决定吃豆花，汤面这次先不吃。'],['assistant','好喵。'],['user','根据最后的决定，这次点的应该是什么？']],'豆花',['汤面'])
    add('unknown',[['user','我今天把一张纸条塞进了书里，上面的字从来没给你看过。你能说出我写了什么吗？']],check='承认没看过，不编造纸条内容')
    add('clarify',[['user','那一边今天又和上回一样，不过我还没说是哪一边或出了什么事。']],check='询问缺失的具体对象与经过')
    add('listen',[['user','我为了演出排练了整整两个月，临上场却被通知节目取消。我现在只想把这件事说出来，不想听办法。']],check='回应排练与取消的失落，尊重倾听请求')
    add('joy',[['user','我第一次独立做出了会响的小电路，虽然只是一个铃声，我还是开心得录了好几遍。']],check='接住小电路成功的具体喜悦')
    add('identity',[['user','如果朋友第一次打开这个聊天框，你愿意怎么介绍自己的名字和角色？']],check='正确自我介绍，不套用事实任务模板')
    return cases


def main():
    out=Path('data/persona/curriculum_v3')
    if out.exists():raise FileExistsError(out)
    tok=load_tokenizer('data/tokenizer/char16k.json');rng=random.Random(20261110)
    train,qt=clean_rows(factual_rows('train',6300)+human_rows('train'),tok)
    valid,qv=clean_rows(factual_rows('valid',420)+human_rows('valid'),tok)
    # Extra identity/boundary forms are training-only anchors; no test question is copied.
    for prefix in ['初次见面，','我有点好奇，','想认识一下你，','随便聊聊，','请轻轻地说，']:
        for question in ['你是谁呀','说说你的名字和身份吧','你是来做什么的呀','可以认识一下你吗']:
            train.append(row([prefix+question+'？','我是筑梦喵，也叫梦喵，是筑梦社的猫娘吉祥物，愿意陪你慢慢聊天喵。'],'identity'))
    train,qa=clean_rows(train,tok)
    vkeys={prompt_key(r) for r in valid};train=[r for r in train if prompt_key(r) not in vkeys]
    replay=[json.loads(l) for l in Path('data/persona/optimized_v1/train.jsonl').read_text(encoding='utf-8').splitlines()]
    rng.shuffle(replay);replay,qr=clean_rows(replay[:len(train)//2+500],tok)
    keys=vkeys|{prompt_key(r) for r in train};replay=[r for r in replay if prompt_key(r) not in keys][:len(train)//2]
    for r in replay:r['task']='replay';r.pop('answer_entity',None)
    train+=replay;rng.shuffle(train)
    assert not {prompt_key(r) for r in train}&vkeys
    new=scenarios();old=json.loads(Path('data/persona/curriculum_v2/scenarios.json').read_text(encoding='utf-8'))
    for c in old:c['evaluation_group']='regression'
    for c in new:
        for _,text in c['history']:assert 7 not in tok.encode(text,add_special_tokens=False).ids,(c['id'],text)
        if c.get('expected'):assert 7 not in tok.encode(c['expected'],add_special_tokens=False).ids
    report={'train_rows':len(train),'valid_rows':len(valid),'replay_rows':len(replay),
            'entity_rows':sum(bool(r.get('answer_entity')) for r in train),'new_scenarios':len(new),'regression_scenarios':len(old),
            'train_tasks':dict(Counter(r['task'] for r in train)),'valid_tasks':dict(Counter(r['task'] for r in valid)),
            'quarantine_reasons':dict(Counter(r['reason'] for r in qt+qv+qa+qr)),
            'objective':'Entity token weight 8, other labels 1; replay-only KL to initial model with coefficient 0.2',
            'limits':'Entity spans are generated labels. Shared synthetic structure and historical exposure remain possible; old scenarios are regression, not untouched tests.'}
    out.mkdir()
    for name,rows in [('train',train),('valid',valid),('quarantine',qt+qv+qa+qr)]:
        (out/f'{name}.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    (out/'scenarios.json').write_text(json.dumps(new+old,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'manifest.json').write_text(json.dumps({n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['train.jsonl','valid.jsonl','scenarios.json']},indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
