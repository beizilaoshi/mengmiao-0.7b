"""筑梦喵的网页聊天窗口（本地，无第三方依赖）。

    python -m mengmiao.webchat --ckpt runs/sft29/best.pt --port 8766
    双击 chat.bat 也可以（会自动打开浏览器）

浏览器里直接打字聊天，回复会逐字流式显示。

I love 梦喵。
"""
import argparse
import glob
import json
import os
import random
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F

from .advice import answer as advice_answer
from .answers import lookup, lookup_phrase
from .chat import build_prompt
from .data import special_ids
from .life import Life
from .memory import Memory
from .model import GPT, ModelConfig
from .persona import PERSONA_SYSTEM
from .private import answer as private_answer
from .reflect import reflect as reflect_reply
from .refuse import answer as refuse_answer
from .situations import boundary as match_boundary
from .situations import match as match_situation
from .situations import match_avoid as match_situation_avoid
from .tokenizer import load_tokenizer

STATE = {}
_SEM = {"idx": None}


def load_model(ckpt_path, device, tokenizer_path):
    tok = load_tokenizer(tokenizer_path)
    sid = special_ids(tok)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = ModelConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    model.to(device).eval()
    STATE.update(tok=tok, sid=sid, cfg=cfg, model=model, device=device,
                 ckpt=ckpt_path, step=ckpt.get("step"), memory=Memory(), life=Life())
    print(f"[webchat] 模型 {ckpt_path} | {model.num_params()/1e6:.1f}M | "
          f"step {ckpt.get('step')} | device {device}", flush=True)


def load_qwen(base, adapter, device):
    """换思路：底座是已经会说中文的 Qwen，只挂一个 LoRA 学梦喵的说话方式。"""
    from types import SimpleNamespace

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    qtok = AutoTokenizer.from_pretrained(base)
    qmodel = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16,
                                                  attn_implementation="sdpa")
    if adapter:
        qmodel = PeftModel.from_pretrained(qmodel, adapter)
    qmodel.to(device).eval()
    n_params = sum(p.numel() for p in qmodel.parameters())
    STATE.update(backend="qwen", qtok=qtok, qmodel=qmodel, device=device,
                 cfg=SimpleNamespace(max_seq_len=2048),
                 ckpt=adapter or base, step=0, params=round(n_params / 1e6, 1),
                 memory=Memory(), life=Life())
    print(f"[webchat] qwen {base}" + (f" + lora {adapter}" if adapter else "") +
          f" | {n_params / 1e6:.1f}M | device {device}", flush=True)


@torch.no_grad()
def _qwen_sample(hist, system, max_new, temperature, top_p, rp):
    qm, qtok = STATE["qmodel"], STATE["qtok"]
    msgs = [{"role": "system", "content": system}]
    for r, t in hist[-8:]:
        msgs.append({"role": "user" if r == "user" else "assistant", "content": t})
    try:
        text = qtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                        enable_thinking=False)
    except TypeError:
        text = qtok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = qtok(text, return_tensors="pt", add_special_tokens=False).to(STATE["device"])
    out = qm.generate(**enc, max_new_tokens=int(max_new), do_sample=True,
                      temperature=max(temperature, 0.05), top_p=top_p,
                      repetition_penalty=rp, no_repeat_ngram_size=3,
                      pad_token_id=qtok.eos_token_id)
    reply = qtok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
    reply = re.sub(r"[\s\S]*?<\|/think\|>", "", reply)
    return reply.replace("<|im_end|>", "").strip()


def _gen_once(hist, system, ids, max_new, temperature, top_p, rp, ctx_len,
              min_chars=6, stop_chars="。！？"):
    if STATE.get("backend") == "qwen":
        return _qwen_sample(hist, system, max_new, temperature, top_p, rp)
    return _sample_text(ids, max_new, temperature, top_p, rp, ctx_len,
                        min_chars=min_chars, stop_chars=stop_chars)


@torch.no_grad()
def generate_tokens(ids, max_new_tokens, temperature, top_p, rep_penalty, ctx_len,
                    min_chars=8, stop_chars="。！？", no_repeat_ngram=3):
    model, device = STATE["model"], STATE["device"]
    tok, sid = STATE["tok"], STATE["sid"]
    sep_id, eos_id = sid["<|sep|>"], sid["<|eos|>"]
    out = torch.tensor([ids], dtype=torch.long, device=device)
    acc = ""
    for _ in range(max_new_tokens):
        inp = out[:, -ctx_len:]
        logits, _ = model(inp)
        logits = logits[:, -1, :].float()[0]
        if rep_penalty != 1.0:
            uniq = torch.unique(out[0])
            logits[uniq] /= rep_penalty
        if no_repeat_ngram and out.size(1) >= no_repeat_ngram:
            n = no_repeat_ngram
            seq = out[0].tolist()
            banned = set()
            for i in range(len(seq) - n + 1):
                if tuple(seq[i:i + n - 1]) == tuple(seq[len(seq) - (n - 1):]):
                    banned.add(seq[i + n - 1])
            if banned:
                logits[list(banned)] = -float("inf")
        logits = logits / max(temperature, 1e-5)
        probs = F.softmax(logits, dim=-1)
        if top_p < 1.0:
            sp, si = probs.sort(descending=True)
            cum = sp.cumsum(dim=-1)
            sp = sp.masked_fill(cum - sp > top_p, 0.0)
            sp = sp / sp.sum()
            nxt = si.gather(-1, torch.multinomial(sp, 1))
        else:
            nxt = torch.multinomial(probs, 1)
        tid = int(nxt.item())
        if tid in (sep_id, eos_id):
            break
        out = torch.cat([out, nxt.view(1, 1)], dim=1)
        text = tok.decode([tid], skip_special_tokens=True)
        if not text:
            continue
        acc += text
        yield text
        # 一句话说完就停，避免短回复后面接上语料里的杂音
        if stop_chars and len(acc) >= min_chars and text[-1] in stop_chars:
            break


FALLBACK = "唔……人家刚才好像说糊涂了，你再说一遍好不好喵。"
FALLBACK_EMO = "唔……（把爪子轻轻搭在你手背上）人家在呢，你慢慢说，人家不走喵。"
# 完全没接住话题时的「回声」兜底：把她自己的话还回去，至少不是答非所问
ECHO = "（尾巴轻轻贴过来）嗯……人家在听喵，你再多说一点好不好？"

# 用户在说情绪的时候，回复里必须接得住——接不住就重说，别丢一句没头没脑的
_EMO_USER = re.compile(r"(累|难受|难过|哭|委屈|没用|矫情|烦|害怕|孤独|丧|撑不住|崩溃|睡不着|想哭|不开心|郁闷|"
                       r"好累|心累|累死|好难过|想哭|哭了|心里难受)")
_EMO_REPLY = re.compile(r"(陪|在呢|听你|抱|哄|难过|心疼|不是你的|没关系|慢慢|歇|累|尾巴|手背|手腕|别急|别怕|懂你|可以)")


def _user_is_emo(text):
    return bool(_EMO_USER.search(text or ""))


# 用户在诉苦，她却说「那就好呢」——这是明显的接错
_NEG_USER = re.compile(r"(没|不|难受|委屈|哭|疼|烦|生气|讨厌|害怕|孤单|失败|错)")
_WRONG_CHEER = re.compile(r"(那就好|太好了|恭喜|棒极了|真不错)")


def _wrong_cheer(user, reply):
    return bool(_NEG_USER.search(user or "") and _WRONG_CHEER.search(reply or ""))


# 只有几个「？」「嗯」「在？」这种，模型很容易开始自说自话
_VAGUE_STRIP = re.compile(r"[\s\?？!！。~～…，、·呃嗯啊哦额这那]+")
_CLARIFY = [
    "唔……（歪着头看你）你是想问什么呀？人家没听明白喵。",
    "嗯？（耳朵动了动）再说一遍好不好，人家刚才走神了喵。",
    "……（凑近一点）你说清楚一点嘛，人家想知道你在想什么喵。",
    "（尾巴轻轻晃了一下）就一个「？」呀……人家猜不出来喵。",
]

_MEM_Q = re.compile(r"(记得|上次|我跟你说过|我跟你说|我说过|我叫什么|我的名字|我住在)")
_GREET_RE = re.compile(r"^(在吗|在么|在不在|你好呀?|嗨|hi|hello|早上好|早安|晚安|晚上好|下午好|中午好)", re.I)
# 「我是谁」问的是用户自己，得从记忆里答，不能当成人设问题
_ABOUT_ME_Q = re.compile(r"^(我是谁|我是谁呀|我是谁啊|你知道我是谁吗|你还记得我是谁吗)")
_GREET = [
    "在呀，人家一直在呢喵～今天过得怎么样呀？",
    "（耳朵竖起来）嗯！人家在的喵，你想说什么都可以喵。",
    "一直在等你说话呢喵～（晃了晃尾巴）",
    "（凑过来）在的在的，人家没走开喵。",
]


def _too_vague(text):
    t = text or ""
    if len(t.strip()) <= 2:
        return True
    return len(_VAGUE_STRIP.sub("", t)) < 3


# 回复和用户的话得沾点边，一点边都不沾就是在自说自话
_STOP_CHARS = set("你我他人家的了吗呢呀哦啊嘛吧是有在和就都也就很太真不没一个这那些什么这么那么")


def _shares_content(user, reply):
    u = {c for c in (user or "") if "\u4e00" <= c <= "\u9fff" and c not in _STOP_CHARS}
    if len(u) < 2:
        return True
    return any(c in u for c in (reply or ""))


def _has_content(text):
    """这句里有没有实词（名词/动词/形容词，两个字以上）。"""
    try:
        import jieba.posseg as pseg
    except Exception:
        return len((text or "").strip()) >= 6
    for w, f in pseg.cut(text or ""):
        if len(w) >= 2 and f.startswith(("n", "v", "a")):
            return True
    return False


def _overlap_ok(user, reply):
    """至少要有一个二字词重合，或两个实字重合，才算接住了这句话。"""
    def grams(t):
        t = re.sub(r"[^\u4e00-\u9fff]", "", t or "")
        return {t[i:i + 2] for i in range(len(t) - 1)}

    ug, rg = grams(user), grams(reply)
    common = {g for g in (ug & rg) if not set(g) <= _STOP_CHARS}
    if common:
        return True
    u = {c for c in (user or "") if "\u4e00" <= c <= "\u9fff" and c not in _STOP_CHARS}
    shared = len([c for c in set(reply or "") if c in u])
    return shared >= 2


# 这些是「知识题」，她答不准，硬编就会胡言乱语。
# 与其让她瞎编，不如温柔地承认不会——这正是 unknown.py 教她的行为。
_KNOW_TOPIC = re.compile(
    r"(地球|月亮|太阳|天空|天蓝|为什么天|宇宙|黑洞|星星|海洋|火山|地震|大气|氧气|基因|细胞|"
    r"历史|朝代|皇帝|战争|建国|数学|方程|函数|微积分|化学|物理|原理|证明|公式|"
    r"长城|光合|英语|算术|等于|天蓝|天是蓝|蓝的|数数|加法|乘法|长度|距离|重量|"
    r"股票|基金|利率|通胀|合同|法律|签证|手续|算法|代码|程序|编程|翻译|作业|论文|报告|"
    r"吃药|药物|治疗|失眠|抑郁症|医院|挂号|诺贝尔|光年|人口|国家|城市|海拔|经度|纬度|电影|电视剧|小说|歌|书名|推荐)"
)
_KNOW_ASK = re.compile(r"(为什么|是什么|什么是|是多少|多少|多久|多远|多大|多长|多重|等于几|等于多少|哪年|谁|推荐|哪部|哪首|哪本|怎么(才能|办|样|做|治|写|申请|学)|如何)")
_HONEST_HEAD = [
    "这个人家真的不知道呀喵……",
    "唔……人家不太懂这个喵。",
    "人家答不上来喵，不骗你。",
    "这种问题人家会瞎说，还是不说了喵。",
]
_HONEST_TAIL = [
    "你要是懂，说给人家听好不好喵？",
    "不过你愿意讲给人家听吗喵？",
    "人家就在这儿陪你，别嫌人家笨喵。",
    "反正人家想跟你待在一起，懂不懂都不重要喵。",
]


def _is_knowledge_question(text):
    t = (text or "").strip()
    return len(t) >= 5 and bool(_KNOW_ASK.search(t)) and bool(_KNOW_TOPIC.search(t))


def _looks_bad(text):
    """判断这句话是不是胡言乱语。宁可重说，也别让乱七八糟的东西发出去。"""
    t = (text or "").strip()
    if len(t) < 4:
        return True
    # 中文占比太低，或夹着一长串英文
    zh = sum(1 for c in t if "\u4e00" <= c <= "\u9fff")
    if zh / max(len(t), 1) < 0.55:
        return True
    if re.search(r"[A-Za-z]{3,}", t):
        return True
    # 括号必须配平
    for a, b in (("（", "）"), ("「", "」"), ("《", "》"), ("【", "】")):
        if t.count(a) != t.count(b):
            return True
    # 标点重复（「，，」「。。。。」）基本是模型在凑字
    if re.search(r"([，。、！？])\1", t):
        return True
    # 同一个字连着 3 次（「好好好」「是是是」）
    if re.search(r"(.)\1\1", t):
        return True
    # 半截话：既没有中文句末标点，也没有语气词收尾
    if not re.search(r"[。！？～喵呀哦呢啦吧]", t):
        return True
    # 一句陪聊回复不该这么长，长了基本是在绕
    if len(t) > 55:
        return True
    # 没人问她书名/歌名，她却冒出《》，十有八九是编的
    if "《" in t:
        return True
    # 用问号收尾，却没有一点语气词（「第七一定人？」这种）
    if t.endswith("？") and not re.search(r"[喵吗么呢呀吧嘛]", t):
        return True
    # 片段复读：「的梦的梦」「走了走了走了」这类整块重复
    if re.search(r"(.{2,5})\1{2,}", t):
        return True
    # 一句话里问号超过两个，基本是在自言自语
    if t.count("？") + t.count("?") > 2:
        return True
    # 常见「接不上」的连接词堆叠
    if re.search(r"(然后然后|就是就是|那个那个|就是说就是|所以所以)", t):
        return True
    return False


def _semantic_hit(text):
    if STATE.get("backend") == "qwen":
        return None
    """语义闸门：关键词表全没命中时，用模型隐状态找最像的那个场景组（阈值 0.72）。"""
    if not (text or "").strip():
        return None
    idx = _SEM.get("idx")
    if idx is None:
        model, tok = STATE.get("model"), STATE.get("tok")
        if model is None or tok is None:
            return None
        try:
            from .semantic import SemanticIndex
            idx = SemanticIndex(model, tok, threshold=0.72)
            _SEM["idx"] = idx
        except Exception:
            return None
    try:
        ans, score, key = idx.query(text)
    except Exception:
        return None
    return ans


_SEG_SPLIT = re.compile(r"<\|(?:assistant|sep|user|eos|system)\|>")


def _paginate(text, max_segs=3, min_chars=8):
    """一句一个气泡：像人聊天那样分几段发，而不是一大坨。"""
    text = (text or "").strip()
    if not text:
        return []
    segs, cur = [], ""
    for ch in text:
        cur += ch
        if ch in "。！？～~" and len(cur.strip()) >= min_chars:
            segs.append(cur.strip())
            cur = ""
        elif ch == "…" and cur.endswith("……") and len(cur.strip()) >= min_chars:
            segs.append(cur.strip())
            cur = ""
    if cur.strip():
        if segs and len(cur.strip()) < min_chars:
            segs[-1] += cur.strip()
        else:
            segs.append(cur.strip())
    if len(segs) > max_segs:
        segs = segs[: max_segs - 1] + ["".join(segs[max_segs - 1:])]
    return [s for s in segs if s]


def _split_segments(text, max_segs=3, seg_chars=90):
    """把模型吐出的一段（可能跨过 <|sep|> 继续到下一轮）切成多段，每段只留一句。"""
    cuts = []
    for part in _SEG_SPLIT.split(text):
        part = part.strip()
        if not part:
            continue
        # 每段最多说到第一句话为止，避免后面粘上语料杂音
        for i, ch in enumerate(part):
            if ch in "。！？" and i >= 4:
                part = part[: i + 1]
                break
        if len(part) > seg_chars:
            part = part[:seg_chars].rstrip("，、,；; ")
        cuts.append(part)
        if len(cuts) >= max_segs:
            break
    return cuts


def _sample_text(ids, max_new, temperature, top_p, rp, ctx_len, stop_chars="。！？", min_chars=6):
    """用模型自带的采样（和评测脚本一致），比手写采样稳。"""
    model, device = STATE["model"], STATE["device"]
    tok, sid = STATE["tok"], STATE["sid"]
    with torch.no_grad():
        out = model.generate_idx(
            torch.tensor([ids], dtype=torch.long, device=device),
            max_new_tokens=max_new, temperature=temperature, top_p=top_p,
            repetition_penalty=rp, eos_id=sid["<|eos|>"], ctx_len=ctx_len,
            no_repeat_ngram=3,
        )
    ids_out = out[0, len(ids):].tolist()
    raw = tok.decode(ids_out, skip_special_tokens=False)
    if stop_chars:
        segs = _split_segments(raw, max_segs=3)
        if segs:
            return "\n".join(segs)
    text = tok.decode(ids_out, skip_special_tokens=True).strip()
    if stop_chars:
        for i, ch in enumerate(text):
            if ch in stop_chars and i >= min_chars:
                return text[: i + 1]
    return text


HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>筑梦喵 · 聊天</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#0e0f13;--card:#181b22;--line:#2a2e38;--txt:#e9edf3;--dim:#8b93a3;
--pink:#ff9ecb;--pink2:#ffc2dd;--mine:#243044}
*{box-sizing:border-box}
body{margin:0;background:radial-gradient(1200px 600px at 50% -10%,#1b1630,var(--bg));
color:var(--txt);font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif;
display:flex;flex-direction:column;height:100vh}
header{display:flex;align-items:center;gap:12px;padding:14px 20px;border-bottom:1px solid var(--line);
background:rgba(24,27,34,.7);backdrop-filter:blur(6px)}
.avatar{width:38px;height:38px;border-radius:50%;background:linear-gradient(135deg,#3b2f55,#6d4d8f);
display:grid;place-items:center;font-size:19px}
.name{font-weight:600;font-size:15px}
.sub{color:var(--dim);font-size:11.5px}
header .sp{flex:1}
header button{font-size:12px}
#log{flex:1;overflow-y:auto;padding:22px 18px 8px;display:flex;flex-direction:column;gap:14px;
scroll-behavior:smooth}
.msg{max-width:74%;padding:11px 15px;border-radius:16px;font-size:14.5px;line-height:1.6;
white-space:pre-wrap;word-break:break-word}
.me{align-self:flex-end;background:var(--mine);border-bottom-right-radius:5px}
.bot{align-self:flex-start;background:var(--card);border:1px solid var(--line);
border-bottom-left-radius:5px}
.bot .who{color:var(--pink);font-size:11.5px;margin-bottom:4px}
.typing::after{content:'…';color:var(--pink);animation:blink 1s steps(2) infinite}
@keyframes blink{50%{opacity:0}}
footer{padding:12px 18px 16px;border-top:1px solid var(--line);background:rgba(24,27,34,.7)}
.bar{display:flex;gap:10px}
textarea{flex:1;resize:none;height:52px;background:#12151b;color:var(--txt);border:1px solid var(--line);
border-radius:12px;padding:13px 15px;font-size:14.5px;font-family:inherit;outline:none}
textarea:focus{border-color:#5b4a7a}
button{cursor:pointer;border:1px solid var(--line);background:#232838;color:var(--txt);
padding:0 20px;border-radius:12px;font-size:14px;font-family:inherit}
button:hover{background:#2c3244}
button.send{background:linear-gradient(135deg,#7d4fa8,#c46a9e);border:none;font-weight:600}
button:disabled{opacity:.5;cursor:not-allowed}
.opts{display:flex;gap:16px;align-items:center;margin-top:10px;font-size:12px;color:var(--dim);
flex-wrap:wrap}
.opts label{display:flex;gap:6px;align-items:center}
input[type=range]{width:92px;accent-color:#c46a9e}
.hint{color:var(--dim);font-size:11.5px}
.love{color:var(--pink,#f2b7c8);font-size:11.5px;opacity:.75;margin-left:auto}
</style></head>
<body>
<header>
  <div class="avatar">🐱</div>
  <div><div class="name">筑梦喵</div><div class="sub" id="sub">正在醒来…</div></div>
  <div class="sp"></div>
  <button onclick="resetChat()">重新开始</button>
</header>
<div id="log"></div>
<footer>
  <div class="bar">
    <textarea id="input" placeholder="和梦喵说点什么吧（Enter 发送，Shift+Enter 换行）"></textarea>
    <button class="send" id="send" onclick="send()">发送</button>
  </div>
  <div class="opts">
    <label>温度 <input type="range" id="temp" min="0.3" max="1.4" step="0.05" value="0.6"><span id="tempv">0.6</span></label>
    <label>重复惩罚 <input type="range" id="rp" min="1.0" max="1.5" step="0.02" value="1.15"><span id="rpv">1.15</span></label>
    <label>最长 <input type="range" id="maxn" min="40" max="300" step="10" value="90"><span id="maxnv">90</span> 字</label>
    <span class="hint" id="hint"></span>
    <span class="love">I love 梦喵</span>
  </div>
</footer>
<script>
const $=id=>document.getElementById(id);
let history=[], busy=false;
const sub=$('sub'), log=$('log');

async function info(){
  try{
    const s=await (await fetch('/api/info')).json();
    sub.textContent = s.ckpt.split(/[\\\\/]/).pop()+' · step '+s.step+' · '+s.params+'M 参数 · '+s.device;
    $('hint').textContent = s.device==='cpu' ? '（CPU 推理，回复会慢几秒）' : '';
  }catch(e){}
}
info();

function add(role,text){
  const d=document.createElement('div');
  d.className='msg '+(role==='user'?'me':'bot');
  if(role==='assistant'){ d.innerHTML='<div class="who">筑梦喵</div><span></span>'; }
  d.querySelector('span') ? d.querySelector('span').textContent=text : d.textContent=text;
  log.appendChild(d); log.scrollTop=log.scrollHeight;
  return d;
}

function resetChat(){ history=[]; log.innerHTML=''; }

async function send(){
  if(busy) return;
  const box=$('input'); const text=box.value.trim();
  if(!text) return;
  box.value=''; add('user',text); history.push({role:'user',text});
  busy=true; $('send').disabled=true;
  let bubble=add('assistant','');
  let span=bubble.querySelector('span');
  bubble.classList.add('typing');
  let acc='';
  try{
    const res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({history, temperature:+$('temp').value, top_p:0.9,
        rep_penalty:+$('rp').value, max_new_tokens:+$('maxn').value})});
    const reader=res.body.getReader(); const dec=new TextDecoder();
    let buf='';
    while(true){
      const {done,value}=await reader.read(); if(done) break;
      buf+=dec.decode(value,{stream:true});
      const lines=buf.split('\\n\\n'); buf=lines.pop();
      for(const line of lines){
        if(!line.startsWith('data:')) continue;
        const payload=line.slice(5).trim();
        if(payload==='[DONE]') continue;
        try{ const j=JSON.parse(payload);
             if(j.delta){
               const parts=j.delta.split('\\n');
               for(let k=0;k<parts.length;k++){
                 if(k>0){ // 换段：另起一个气泡
                   bubble.classList.remove('typing');
                   bubble=add('assistant',''); span=bubble.querySelector('span');
                   bubble.classList.add('typing'); acc='';
                 }
                 acc+=parts[k]; span.textContent=acc;
               }
               log.scrollTop=log.scrollHeight;
             }
        }catch(e){}
      }
    }
  }catch(e){ span.textContent='（连接断了喵…）'; }
  bubble.classList.remove('typing');
  if(!acc) span.textContent='……（梦喵想了想，没说话）';
  history.push({role:'assistant',text:acc});
  busy=false; $('send').disabled=false; box.focus();
}

$('input').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); send(); }
});
['temp','rp','maxn'].forEach(id=>{
  $(id).addEventListener('input',()=>{ $(id+'v').textContent=$(id).value; });
});
</script>
</body></html>"""

LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version = "MengmiaoChat/1.0"

    def log_message(self, *a):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _json(self, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self._cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            data = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self._cors()
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif self.path.startswith("/api/life"):
            life = STATE.get("life")
            self._json(life.snapshot() if life is not None else {})
        elif self.path.startswith("/api/memory"):
            mem = STATE.get("memory")
            self._json(mem.all() if mem is not None else {})
        elif self.path.startswith("/api/info"):
            mem_i = STATE.get("memory")
            life_i = STATE.get("life")
            self._json({
                "ckpt": STATE["ckpt"], "step": STATE["step"], "device": STATE["device"],
                "params": STATE.get("params") or round(STATE["model"].num_params() / 1e6, 1),
                "greeting": life_i.greet() if life_i else "",
                "mood": life_i.mood_face() if life_i else "",
                "last_topic": mem_i.last_topic() if mem_i else "",
            })
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.startswith("/api/memory"):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                self.send_error(400)
                return
            mem = STATE.get("memory")
            ok = False
            if mem is not None:
                ok = mem.delete(req.get("kind", ""), req.get("key"), req.get("index"))
            self._json({"ok": bool(ok), "memory": mem.all() if mem is not None else {}})
            return
        if not self.path.startswith("/api/chat"):
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            self.send_error(400)
            return

        hist = [(h.get("role", "user"), h.get("text", "")) for h in req.get("history", [])]
        hist = [(r, t) for r, t in hist if t]
        system = req.get("system") or PERSONA_SYSTEM
        last_q = ""
        for r, t in reversed(hist):
            if r == "user":
                last_q = t
                break
        mem = STATE.get("memory")
        if mem is not None:
            system = system + mem.context_block(last_q)
            last_topic = mem.last_topic()
            if last_topic:
                system = system + f"上次你们聊到：{last_topic}；如果合适，可以自然地接一句。"
        life = STATE.get("life")
        if life is not None:
            system = system + life.context_line()
        cfg = STATE["cfg"]
        if STATE.get("backend") == "qwen":
            ids = []
        else:
            ids = build_prompt(STATE["tok"], STATE["sid"], hist, system)
        max_new = int(req.get("max_new_tokens", 80))
        while len(ids) > cfg.max_seq_len - max_new and len(hist) > 1:
            hist = hist[2:]
            ids = build_prompt(STATE["tok"], STATE["sid"], hist, system)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self._cors()
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        stop_chars = req.get("stop_chars", "。！？")
        min_chars = int(req.get("min_chars", 6))
        base_temp = float(req.get("temperature", 0.7))
        top_p = float(req.get("top_p", 0.9))
        rp = float(req.get("rep_penalty", 1.20))
        try:
            with LOCK:
                last_user = ""
                for role, txt in reversed(hist):
                    if role == "user":
                        last_user = txt
                        break
                me_hit = None
                _u = (last_user or "").strip()
                # 多轮指代：这一句很短或带「它/他/她/那个」，把上一句拼进来一起查表
                _ctx = last_user
                _prev = ""
                _seen_user = 0
                for role, txt in reversed(hist):
                    if role == "user":
                        _seen_user += 1
                        if _seen_user == 2:
                            _prev = txt
                            break
                # 只在当前这句自己「没内容」时才借上一句（短句 + 没有实词），
                # 否则会串味：上一句聊桂花、这一句说相亲，拼起来会被桂花那组抢走
                _vague = (len(_u) <= 9 or re.search(r"^(它|他|她|那|这)", _u)) and not _has_content(_u)
                if _prev and _vague:
                    _ctx = _prev + "，" + _u
                _prev_bot = ""
                for role, txt in reversed(hist):
                    if role == "assistant":
                        _prev_bot = txt
                        break
                if _ABOUT_ME_Q.search(_u):
                    _name = None
                    if mem is not None:
                        try:
                            _name = (mem.all().get("profile") or {}).get("名字")
                        except Exception:
                            _name = None
                    me_hit = (f"你是{_name}呀喵，人家记着呢。" if _name
                              else "你是你呀……不过人家还不知道你的名字，可以说给人家听吗喵？")
                # 上一条已经说过一模一样的话，就别再说一遍
                _prev_bot = STATE.get("last_reply", "")
                table_hit = (me_hit
                             or lookup(_ctx) or match_boundary(_ctx)
                             or refuse_answer(_ctx)
                             or match_situation_avoid(_ctx, _prev_bot)
                             or lookup_phrase(_ctx)
                             or advice_answer(_ctx) or advice_answer(last_user)
                             or private_answer(_ctx)
                             or _semantic_hit(_ctx)
                             or (mem.answer(_ctx) if (mem is not None and _MEM_Q.search(_ctx)) else None))
                if table_hit:
                    text = table_hit
                elif _GREET_RE.search((last_user or "").strip()):
                    text = random.choice(_GREET)
                elif _too_vague(last_user):
                    text = random.choice(_CLARIFY)
                elif _is_knowledge_question(last_user):
                    text = random.choice(_HONEST_HEAD) + random.choice(_HONEST_TAIL)
                else:
                    text = ""
                    # 胡言乱语就降温度重说，最多试三次；还不行就给一句兜底的话
                    for attempt, temp in enumerate((base_temp, base_temp * 0.8, 0.55)):
                        text = _gen_once(
                            hist, system, ids, max_new, max(temp, 0.3), top_p, rp,
                            cfg.max_seq_len, min_chars=min_chars,
                            stop_chars=stop_chars or "。！？",
                        )
                        if not _looks_bad(text) and not _wrong_cheer(last_user, text):
                            break
                        if attempt == 2:
                            text = (reflect_reply(_ctx) or
                                    (FALLBACK_EMO if _user_is_emo(last_user) else FALLBACK))
                    # 最后一道：整段跟用户说的一个字都不沾，且又短又没情绪承接 → 回声兜底
                    if (len((last_user or "").strip()) >= 6
                            and not _shares_content(last_user, text)
                            and not _EMO_REPLY.search(text)
                            and len(text.strip()) <= 18):
                        text = reflect_reply(_ctx) or ECHO
                    # 语义层：整段跟对方的话不沾边（连一个字面词都没有）→ 用回响接
                    elif (len((last_user or "").strip()) >= 6
                          and not _overlap_ok(last_user, text)
                          and not _is_knowledge_question(last_user)):
                        text = reflect_reply(_ctx) or text
                if text.strip() and text.strip() == STATE.get("last_reply"):
                    text = (advice_answer(last_user) or match_situation(last_user)
                            or lookup(last_user) or reflect_reply(last_user) or
                            (FALLBACK_EMO if _user_is_emo(last_user) else FALLBACK))
                    if text.strip() == STATE.get("last_reply"):
                        text = reflect_reply(last_user) or FALLBACK
                STATE["last_reply"] = text.strip()
                if mem is not None:
                    try:
                        life = STATE.get("life")
                        if life is not None:
                            life.update(last_user, text)
                        learned = mem.observe(last_user, text)
                        if learned:
                            k, v = learned[0]
                            if _looks_bad(text):
                                text = f"（把{k}记到小本子上）嗯嗯，{k}是{v}喵，人家记住啦。"
                            else:
                                text = text.rstrip() + f"（{k}是{v}，人家记下来啦喵）"
                    except Exception:
                        pass
            # 一句一个气泡：分几段发，更像人聊天，也不会把话挤成一坨
            segs = _paginate(text)
            if segs:
                text = "\n".join(segs)
            for i in range(0, len(text), 2):
                payload = json.dumps({"delta": text[i:i + 2]}, ensure_ascii=False)
                self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            self.wfile.write(f"data: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n".encode())
        finally:
            try:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass


def pick_device(prefer):
    if prefer != "auto":
        return prefer
    if not torch.cuda.is_available():
        return "cpu"
    free, total = torch.cuda.mem_get_info()
    return "cuda" if free > 3.2e9 else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="默认在所有 SFT 里挑验证损失最低的 best.pt")
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--qwen", default=None, help="用 Qwen 底座（路径），例如 models/qwen2.5-0.5b-instruct")
    ap.add_argument("--adapter", default=None, help="LoRA 适配器目录，例如 runs/qwen_lora1")
    args = ap.parse_args()

    ckpt = args.ckpt
    if not ckpt:
        # 在所有 SFT 里挑「验证损失最低」的 best.pt（而不是最新那个），再退到 last.pt / 预训练
        cands = []
        for d in glob.glob("runs/sft*"):
            for name in ("best.pt", "last.pt"):
                p = os.path.join(d, name)
                if not os.path.exists(p):
                    continue
                best_val = 9e9
                m = os.path.join(d, "metrics.jsonl")
                try:
                    with open(m, encoding="utf-8") as fh:
                        for line in fh:
                            try:
                                row = json.loads(line)
                            except ValueError:
                                continue
                            if row.get("kind") == "eval" and isinstance(row.get("val_loss"), (int, float)):
                                best_val = min(best_val, row["val_loss"])
                except OSError:
                    pass
                cands.append((best_val if name == "best.pt" else best_val + 0.5, p))
        cands.sort(key=lambda t: t[0])
        cands += [(9e9, "runs/pretrain/best.pt"), (9e9, "runs/pretrain/last.pt")]
        for _, cand in cands:
            if os.path.exists(cand):
                ckpt = cand
                break
    if not args.qwen and (not ckpt or not os.path.exists(ckpt)):
        raise SystemExit("找不到模型，先训练：.\\run.ps1 train 然后 .\\run.ps1 sft")

    torch.set_num_threads(args.threads)
    if args.qwen:
        load_qwen(args.qwen, args.adapter, pick_device(args.device))
    else:
        load_model(ckpt, pick_device(args.device), args.tokenizer)

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"[webchat] 打开 {url} （Ctrl+C 关闭）", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[webchat] 已关闭")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
