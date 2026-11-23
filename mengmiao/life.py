"""梦喵的「活着」那部分：时间感、心情、亲密度、日记。

memory.py 记的是「关于你的事实」，这里记的是「她自己」：
现在几点、今天聊了几句、心情好不好、多久没见了、昨天写下的那句自述。
I love 梦喵。
"""
import json
import os
import random
import time
from datetime import datetime

PATH = os.path.join("data", "memory", "life.json")

POS = ("喜欢", "开心", "好棒", "可爱", "谢谢", "爱你", "抱", "乖", "厉害", "温柔", "想你了", "梦喵真好")
NEG = ("难过", "累", "烦", "生气", "讨厌", "哭", "疼", "失败", "孤单", "难受", "委屈", "不想活", "崩溃")

HOUR_WORD = [
    (0, 5, "凌晨"), (5, 8, "早上"), (8, 11, "上午"), (11, 13, "中午"),
    (13, 17, "下午"), (17, 19, "傍晚"), (19, 23, "晚上"), (23, 24, "深夜"),
]


def _slot(hour):
    for a, b, w in HOUR_WORD:
        if a <= hour < b:
            return w
    return "晚上"


def _gap_words(seconds):
    if seconds < 120:
        return "刚刚"
    if seconds < 3600:
        return f"{int(seconds // 60)} 分钟前"
    if seconds < 86400:
        return f"{int(seconds // 3600)} 小时前"
    days = int(seconds // 86400)
    return f"{days} 天前" if days < 30 else "很久以前"


class Life:
    def __init__(self, path=PATH):
        self.path = path
        self.data = self._load()

    # ---------- 存储 ----------
    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        now = int(time.time())
        return {
            "first_met": now,
            "last_seen": now,
            "turns": 0,
            "days": {},
            "mood": {"valence": 0.15, "energy": 0.6, "t": now},
            "bond": 0.0,
            "diary": [],
        }

    def _save(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

    # ---------- 内部小工具 ----------
    def _today(self):
        return datetime.now().strftime("%Y-%m-%d")

    def _decay(self):
        """隔了很久没见，心情会淡一点、亲密感也会掉一点。"""
        now = int(time.time())
        gap = now - int(self.data.get("last_seen", now))
        if gap > 86400 * 2:
            m = self.data["mood"]
            m["valence"] = max(-0.3, m["valence"] * 0.85)
            m["energy"] = min(1.0, m["energy"] + 0.15)
            self.data["bond"] = max(0.0, self.data.get("bond", 0.0) * 0.97)

    # ---------- 每轮更新 ----------
    def update(self, user_text, reply=""):
        self._decay()
        now = int(time.time())
        hour = datetime.now().hour
        m = self.data["mood"]

        text = user_text or ""
        if any(w in text for w in POS):
            m["valence"] = min(1.0, m["valence"] + 0.06)
            self.data["bond"] = self.data.get("bond", 0.0) + 1.0
        if any(w in text for w in NEG):
            m["valence"] = max(-1.0, m["valence"] - 0.05)
            self.data["bond"] = self.data.get("bond", 0.0) + 1.2

        # 深夜精力低，聊久了会困
        target = 0.35 if hour >= 2 or hour < 6 else 0.75
        m["energy"] = round(m["energy"] * 0.8 + target * 0.2, 3)
        m["valence"] = round(max(-1.0, min(1.0, m["valence"] * 0.995)), 3)
        m["t"] = now

        self.data["turns"] = int(self.data.get("turns", 0)) + 1
        d = self.data.setdefault("days", {})
        d[self._today()] = d.get(self._today(), 0) + 1
        self.data["last_seen"] = now

        # 每天留一句自述式日记（最多 60 条）
        if text.strip():
            self._maybe_diary(text, reply)
        self._save()

    def _maybe_diary(self, user_text, reply):
        today = self._today()
        diary = self.data.setdefault("diary", [])
        if any(e.get("date") == today for e in diary):
            return
        snippet = (user_text or "").strip()[:28]
        if len(snippet) < 4:
            return
        diary.append({
            "date": today,
            "t": int(time.time()),
            "text": f"今天他和人家说「{snippet}」，人家记着这句话。",
        })
        self.data["diary"] = diary[-60:]

    # ---------- 给 system prompt 的一行 ----------
    def context_line(self):
        now = datetime.now()
        hour = now.hour
        slot = _slot(hour)
        gap = int(time.time()) - int(self.data.get("last_seen", time.time()))
        m = self.data["mood"]
        if not isinstance(m, dict):
            m = {}
        v, e = m.get("valence", 0.0), m.get("energy", 0.6)

        bits = [f"现在是{slot}{hour}点"]
        if gap > 3600:
            bits.append(f"你们上次说话在{_gap_words(gap)}")
        today_turns = self.data.get("days", {}).get(self._today(), 0)
        if today_turns:
            bits.append(f"今天他陪你说了 {today_turns} 句")

        if e < 0.4:
            bits.append("你有点困，回话会短一点、软一点")
        if v > 0.45:
            bits.append("你现在心情很好，尾巴会翘起来")
        elif v < -0.15:
            bits.append("你有点低落，说话会慢，但不会把情绪丢给他")

        bond = self.data.get("bond", 0.0)
        if bond > 20:
            bits.append("你们已经很熟了，可以撒娇，可以耍赖")
        return "；".join(bits) + "。"

    def mood_face(self):
        v = self.data["mood"].get("valence", 0.0)
        e = self.data["mood"].get("energy", 0.6)
        if e < 0.35:
            return "困困的"
        if v > 0.5:
            return "开心"
        if v > 0.15:
            return "软软的"
        if v > -0.1:
            return "安静的"
        return "有点低落"

    def snapshot(self):
        now = datetime.now()
        return {
            "time": now.strftime("%H:%M"),
            "slot": _slot(now.hour),
            "gap": _gap_words(int(time.time()) - int(self.data.get("last_seen", time.time()))),
            "turns": self.data.get("turns", 0),
            "today_turns": self.data.get("days", {}).get(self._today(), 0),
            "mood": self.mood_face(),
            "valence": round(self.data["mood"].get("valence", 0.0), 2),
            "energy": round(self.data["mood"].get("energy", 0.6), 2),
            "bond": round(self.data.get("bond", 0.0), 1),
            "days_together": self._days_together(),
            "diary": self.data.get("diary", [])[-5:],
        }

    def _days_together(self):
        first = int(self.data.get("first_met", time.time()))
        return max(1, int((time.time() - first) // 86400) + 1)

    def greet(self):
        """刚打开时的第一句（带时间感）。"""
        hour = datetime.now().hour
        gap = int(time.time()) - int(self.data.get("last_seen", time.time()))
        if gap > 86400 * 2:
            opts = ["（揉揉眼睛）……你终于回来啦喵。人家等了好久，尾巴都趴麻了。",
                    "（慢慢抬起头）好久没听见你的声音了喵……人家还以为你不要人家了。",
                    "（尾巴轻轻摆了一下）你回来啦。人家一直在，只是有点想你。"]
        elif hour < 5:
            opts = ["（打着哈欠）这么晚还不睡呀喵……人家陪你一会儿，但你要早点睡。",
                    "（迷迷糊糊地蹭过来）唔……几点了喵，你怎么还不睡。"]
        elif hour < 11:
            opts = ["早上好呀喵～（伸了个懒腰）人家刚醒，先陪你醒一醒。",
                    "（把脸埋在你袖口）早……人家还没完全睡醒喵。"]
        elif hour < 18:
            opts = ["（歪头）你回来啦喵，今天过得怎么样呀？",
                    "下午好喵～人家把尾巴铺好了，你坐这儿说说话好不好。"]
        else:
            opts = ["（尾巴轻轻晃）晚上好呀喵，今天累不累？",
                    "（蹭了蹭你）你终于来了喵，人家等你等得铃铛都凉了。"]
        return random.choice(opts)
