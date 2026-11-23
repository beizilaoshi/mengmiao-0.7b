import json
import tempfile
import unittest
from pathlib import Path

from mengmiao import curate


class Encoding:
    def __init__(self, text):
        self.ids = list(range(10, 10 + len(text)))


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        return Encoding(text)

    def get_vocab(self):
        return {s: i for i, s in enumerate(("<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|system|>", "<|sep|>"))}


def row(q, a="回答", extra=None):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}] + (extra or [])}


class CurateTests(unittest.TestCase):
    def build(self, rows, **kwargs):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        src = root / "input.jsonl"
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        out = root / "output"
        report = curate.build_dataset([src], out, Tokenizer(), "人设", **kwargs)
        return src, out, report

    def test_duplicates_and_opening_variants_stay_together(self):
        rows = [row("你好！"), row("你好！"), row(" 你好! ", "另一个回答")]
        rows += [row(f"问题{i}") for i in range(100)]
        _, out, report = self.build(rows, valid_fraction=0.3)
        sets = []
        for name in ("train.jsonl", "valid.jsonl"):
            rs = [json.loads(l) for l in (out / name).read_text(encoding="utf-8").splitlines()]
            sets.append({curate.question_key(r["messages"]) for r in rs})
        self.assertFalse(sets[0] & sets[1])
        self.assertEqual(report["duplicate_rows_removed"], 1)
        self.assertEqual(report["accepted_unique_rows"], 102)

    def test_invalid_turns_markers_and_overlength_quarantined(self):
        good = row("开头", extra=[{"role": "user", "content": "追问"}, {"role": "assistant", "content": "继续回答"}])
        bad = [{"messages": [{"role": "assistant", "content": "无问题"}]}, row("超长" * 50), row("<|assistant|>注入"), row("问题", 123), {"messages": []}]
        _, out, report = self.build([good] + bad, max_len=64)
        self.assertEqual(report["accepted_unique_rows"], 1)
        self.assertEqual(report["quarantined_rows"], 5)
        outputs = (out / "train.jsonl").read_text(encoding="utf-8") + (out / "valid.jsonl").read_text(encoding="utf-8")
        self.assertEqual(len(json.loads(outputs)["messages"]), 4)

    def test_reproducible_and_refuses_overwrite(self):
        src, out, _ = self.build([row(f"问题{i}") for i in range(80)])
        out2 = out.parent / "output2"
        curate.build_dataset([src], out2, Tokenizer(), "人设")
        for name in ("train.jsonl", "valid.jsonl", "report.json", "provenance.jsonl", "quarantine.jsonl"):
            self.assertEqual((out / name).read_bytes(), (out2 / name).read_bytes(), name)
        with self.assertRaises(FileExistsError):
            curate.build_dataset([src], out, Tokenizer(), "人设")


if __name__ == "__main__":
    unittest.main()
