"""三层记忆：短期对话、可抽取的事实画像、长期事件摘要。

模型只有 1024 上下文，所以记忆不能整段塞——只把「跟这句话有关的」几行
拼进 system prompt。存成纯 JSON，能直接打开看、也能在界面里删。
I love 梦喵。
"""
import json
import os
import re
import time

MAX_PROFILE = 80
MAX_EPISODES = 300

# (正则, 键名, 是否只保留第一段)  —— 从用户原话里抽稳定的个人信息
EXTRACTORS = [
    (re.compile(r"我叫([\u4e00-\u9fffA-Za-z]{1,10})"), "名字"),
    (re.compile(r"我是([\u4e00-\u9fff]{2,12})(?:的学生|的人|的|$)"), "身份"),
    (re.compile(r"我在([\u4e00-\u9fff]{2,12})(?:上班|工作|读书|上学)"), "去处"),
    (re.compile(r"我住在([\u4e00-\u9fff]{2,12})"), "住处"),
    (re.compile(r"我养了?(?:一只|一条|一个)?([\u4e00-\u9fff]{1,8})"), "养"),
    (re.compile(r"我喜欢([\u4e00-\u9fff]{1,12})"), "喜欢"),
    (re.compile(r"我讨厌([\u4e00-\u9fff]{1,12})"), "讨厌"),
    (re.compile(r"我最(?:爱|喜欢)([\u4e00-\u9fff]{1,12})"), "最爱"),
    (re.compile(r"我今年([0-9一二三四五六七八九十]{1,3})岁"), "年龄"),
    (re.compile(r"我的生日是?([0-9]{1,2}月[0-9]{1,2}[日号])"), "生日"),
    (re.compile(r"我在(?:做|学)([\u4e00-\u9fff]{2,10})"), "在做"),
]

STOP = set("的了是在我不你们他她它这那个吗呢吧啊呀哦嗯哈就都也和与很太真好吃要会能想过被把给让对从")


def _norm(t):
    return re.sub(r"[\s，。！？、；：,.!?~～]+", "", t or "")


def _bigrams(t):
    if isinstance(t, (list, tuple)):
        t = "".join(x for x in t if isinstance(x, str))
    elif not isinstance(t, str):
        t = "" if t is None else str(t)
    c = re.sub(r"[^\u4e00-\u9fff]", "", t)
    return {c[i:i + 2] for i in range(len(c) - 1)}


class Memory:
    def __init__(self, root="data/memory"):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.profile_path = os.path.join(root, "profile.json")
        self.episodes_path = os.path.join(root, "episodes.json")
        self.turns_path = os.path.join(root, "turns.jsonl")
        self.profile = self._load(self.profile_path, {})
        self.episodes = self._load(self.episodes_path, [])
        self.turn_count = 0

    @staticmethod
    def _load(path, default):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def _save(self):
        with open(self.profile_path, "w", encoding="utf-8") as f:
            json.dump(self.profile, f, ensure_ascii=False, indent=2)
        with open(self.episodes_path, "w", encoding="utf-8") as f:
            json.dump(self.episodes[-MAX_EPISODES:], f, ensure_ascii=False, indent=2)

    # ---------- 写入 ----------
    def observe(self, user_text, reply):
        """每轮结束后调用：抽事实、记事件。"""
        with open(self.turns_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": int(time.time()), "u": user_text, "a": reply},
                               ensure_ascii=False) + "\n")
        self.turn_count += 1

        changed = False
        learned = []
        for rx, key in EXTRACTORS:
            m = rx.search(user_text or "")
            if not m:
                continue
            value = m.group(1).strip()
            if len(value) < 1 or value in ("什么", "这个", "那个", "你"):
                continue
            if re.search(r"(什么|谁|哪|吗|呢|多少|几|啥|是不是|有没有|对不对|好不好|吧|啊|呀|？|\?|被|了|过|死|坏)", value):
                continue
            if key in ("身份", "喜欢", "养") and re.search(r"(没|不|很|太|有点)", value):
                continue
            if self.profile.get(key) != value:
                self.profile[key] = value
                self.profile.setdefault("_updated", {})[key] = int(time.time())
                changed = True
                learned.append((key, value))

        # 事件：用户说了件具体的事（有情绪或生活细节），记一行摘要
        if len(user_text or "") >= 8 and re.search(
                r"(今天|昨天|明天|刚才|最近|这周|上周|加班|生病|住院|吵架|辞|考试|面试|搬家|回家|过年|难受|开心|难过)",
                user_text):
            ep = {"t": int(time.time()), "text": user_text.strip()[:60]}
            if not any(e["text"] == ep["text"] for e in self.episodes[-50:]):
                self.episodes.append(ep)
                changed = True

        if changed:
            self._save()
        return learned

    # ---------- 读取 ----------
    def last_topic(self):
        """上一次聊到的具体事，给「跨天连续性」用。"""
        if self.episodes:
            return self.episodes[-1]["text"]
        try:
            lines = open(self.turns_path, encoding="utf-8").read().splitlines()
            if lines:
                return json.loads(lines[-1]).get("u", "")
        except OSError:
            pass
        return ""

    def recent(self, n=5):
        out = []
        try:
            lines = open(self.turns_path, encoding="utf-8").read().splitlines()[-n:]
            for line in lines:
                out.append(json.loads(line))
        except OSError:
            pass
        return out

    def context_block(self, query, max_lines=4):
        """挑跟当前这句话有关的记忆，拼成几行 system 提示。"""
        lines = []
        keys = [k for k in self.profile if not k.startswith("_")]
        q = _bigrams(query)
        scored = []
        for k in keys:
            v = str(self.profile[k])
            score = len(q & _bigrams(v + k)) if q else 0
            if score:
                scored.append((score, k, v))
        scored.sort(reverse=True)
        for _, k, v in scored[:max_lines]:
            lines.append(f"你记得：{k}是{v}")

        if len(lines) < max_lines and self.episodes and q:
            eps = sorted(((len(q & _bigrams(e["text"])), e["text"]) for e in self.episodes),
                         reverse=True)[:2]
            for score, text in eps:
                if score >= 1:
                    lines.append(f"你记得他说过：{text}")
        return ("\n" + "\n".join(lines)) if lines else ""

    def answer(self, query):
        """记忆类问题直接用存下来的事实回答——模型太小，靠它自己回忆不可靠。"""
        q = _norm(query)
        if not q or not self.profile:
            return None
        asks = [
            (("我叫什么", "我的名字", "你知道我叫", "我名字是啥"), "名字", "你叫{v}呀，人家记着呢喵。"),
            (("我几岁", "我多大", "我的年龄"), "年龄", "你{v}岁喵，人家记在小本子上啦。"),
            (("我住哪", "我住在哪", "我在哪住"), "住处", "你住在{v}喵，人家记得。"),
            (("我喜欢什么", "我最喜欢什么", "我爱吃什么"), "喜欢", "你喜欢{v}呀，人家记得喵。"),
            (("我养了什么", "我养的是"), "养", "你养了{v}喵，人家记得。"),
            (("我做什么工作", "我在做什么", "我做什么的"), "在做", "你在做{v}喵，人家记得。"),
        ]
        for keys, field, tpl in asks:
            if any(k in q for k in keys) and self.profile.get(field):
                return tpl.format(v=self.profile[field])
        if any(k in q for k in ("你记得我吗", "你还记得我", "记得我说过", "你记得我说")):
            if self.episodes:
                return f"记得呀，你说过「{self.episodes[-1]['text'][:24]}」喵，人家一直收着呢。"
        if any(k in q for k in ("你记得什么", "你都记得", "记住了什么")):
            bits = [f"{k}是{v}" for k, v in list(self.profile.items())[:5] if not k.startswith("_")]
            if bits:
                return "人家记得：" + "、".join(bits) + "喵。"
        return None

    def all(self):
        return {
            "profile": {k: v for k, v in self.profile.items() if not k.startswith("_")},
            "episodes": self.episodes[-50:],
            "turns": self.turn_count,
        }

    def delete(self, kind, key=None, index=None):
        if kind == "profile" and key:
            self.profile.pop(key, None)
        elif kind == "episode" and index is not None:
            try:
                self.episodes.pop(int(index))
            except Exception:
                return False
        elif kind == "all":
            self.profile = {}
            self.episodes = []
        else:
            return False
        self._save()
        return True
