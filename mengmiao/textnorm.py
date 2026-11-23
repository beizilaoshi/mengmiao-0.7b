"""文本规范化：LCCC 原始语料是 jieba 分词后带空格的形式，这里把中文之间的空格去掉，
让模型学出来的是自然的中文排版（"你 去 那儿" -> "你去那儿"）。"""
import re

_CJK = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef\u3000-\u303f]")


def normalize_text(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\u3000", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()
    # 逐字符处理空格：只要空格任意一侧是中日韩字符/全角标点，就删掉
    out = []
    for i, ch in enumerate(s):
        if ch == " ":
            left = s[i - 1] if i > 0 else ""
            right = s[i + 1] if i + 1 < len(s) else ""
            if _CJK.match(left) or _CJK.match(right) or not (left and right):
                continue
        out.append(ch)
    text = "".join(out)
    # 全角标点后多余空格清理
    text = re.sub(r"\s+([，。！？；：、）】》”…])", r"\1", text)
    text = re.sub(r"([（【《“])\s+", r"\1", text)
    return text.strip()


def normalize_dialog(turns):
    return [normalize_text(t) for t in turns if isinstance(t, str) and normalize_text(t)]
