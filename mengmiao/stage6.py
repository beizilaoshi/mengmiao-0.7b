"""stage6 语料：知乎长答、人类写的中文问答、人设多轮、微博对话。

这几个源都是「人写的」，和之前那批 AI 生成的东西不一样，用来喂基座的语感和逻辑。
"""
import json
import os
import re

CJK = r"\u3400-\u4dbf\u4e00-\u9fff"
SPACE_BETWEEN_CJK = re.compile(rf"(?<=[{CJK}])\s+(?=[{CJK}])")
MULTI_SPACE = re.compile(r"\s{2,}")


def clean(s):
    """去掉分词器留下的字间空格，顺手把换行压平。"""
    if not isinstance(s, str):
        return ""
    s = s.replace("\u3000", " ")
    s = MULTI_SPACE.sub(" ", s)
    for _ in range(4):
        s = SPACE_BETWEEN_CJK.sub("", s)
    return s.strip()


def zst_text(path, min_chars=150, max_chars=1600, max_docs=None):
    """chinese-c4 那种 `jsonl.zst`：每行一个 {"text": ...}，逐篇流式读。"""
    import zstandard as zstd

    dctx = zstd.ZstdDecompressor()
    n = 0
    with open(path, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            buf = b""
            for chunk in iter(lambda: reader.read(1 << 20), b""):
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    yield from _one_line(line, min_chars, max_chars)
                    n += 1
                    if max_docs and n >= max_docs:
                        return
            if buf.strip():
                yield from _one_line(buf, min_chars, max_chars)


def _one_line(line, min_chars, max_chars):
    try:
        rec = json.loads(line)
    except Exception:
        return
    t = clean(rec.get("text") or rec.get("content") or "")
    if len(t) < min_chars:
        return
    yield t[:max_chars]


def kol_dialogs(path, min_q=6, max_a=1400):
    """知乎问答 parquet：问题当 user，回答当 assistant。"""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for i in range(pf.num_row_groups):
        tbl = pf.read_row_group(i, columns=["INSTRUCTION", "RESPONSE"])
        cols = tbl.to_pydict()
        for q, a in zip(cols["INSTRUCTION"], cols["RESPONSE"]):
            q, a = clean(q), clean(a)
            if len(q) < min_q or len(a) < 40:
                continue
            yield [q[:300], a[:max_a]]


def web_text(path, min_chars=150, max_chars=1600):
    """中文网页正文 parquet（chinese-fineweb-edu）：一行一篇，按段截断后当长文喂。"""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for i in range(pf.num_row_groups):
        tbl = pf.read_row_group(i, columns=["text"])
        for t in tbl.to_pydict()["text"]:
            t = clean(t)
            if len(t) < min_chars:
                continue
            yield t[:max_chars]


def jsonl_dialogs(path, min_turns=2, max_chars=1600):
    """每行一个 JSON 数组的对话文件（人设多轮 / 微博）。"""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                turns = json.loads(line)
            except ValueError:
                continue
            if not isinstance(turns, list):
                continue
            out = [clean(t) for t in turns if isinstance(t, str)]
            out = [t for t in out if len(t) >= 2][:8]
            if len(out) < min_turns:
                continue
            total = sum(len(t) for t in out)
            if total > max_chars:
                out = [t[:400] for t in out]
            yield out


def jsonl_qa(path, min_q=4, max_a=1200):
    """COIG-CQIA 这类 instruction/response 的问答，尽量兼容几种字段名。"""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            q = a = ""
            for k in ("instruction", "input", "question", "query", "prompt"):
                v = rec.get(k)
                if isinstance(v, str) and len(v.strip()) >= min_q:
                    q = v
                    break
            for k in ("output", "response", "answer", "target", "completion"):
                v = rec.get(k)
                if isinstance(v, str) and len(v.strip()) >= 40:
                    a = v
                    break
            if not q or not a:
                conv = rec.get("conversations") or rec.get("messages")
                if isinstance(conv, list) and len(conv) >= 2:
                    parts = []
                    for m in conv:
                        if isinstance(m, dict):
                            t = m.get("value") or m.get("content") or ""
                            if isinstance(t, str):
                                parts.append(clean(t))
                        elif isinstance(m, str):
                            parts.append(clean(m))
                    parts = [p for p in parts if len(p) >= 2][:6]
                    if len(parts) >= 2:
                        yield parts
                    continue
                continue
            yield [clean(q)[:300], clean(a)[:max_a]]
