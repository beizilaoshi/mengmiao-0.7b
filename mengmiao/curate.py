"""CPU-only, reproducible SFT curation. Never overwrites an existing output directory."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from .data import encode_messages, special_ids


def normalized_text(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def question_key(messages):
    """Opening-question text grouping, not semantic similarity detection."""
    text = next(m["content"] for m in messages if m["role"] == "user")
    key = "".join(c for c in normalized_text(text).casefold()
                  if not unicodedata.category(c).startswith("P"))
    return key or normalized_text(text).casefold()


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def serialized(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_row(row, system_prompt):
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        return None, "invalid_messages"
    messages = row["messages"]
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        if messages[0].get("content") != system_prompt:
            return None, "different_embedded_system"
        messages = messages[1:]
    if not messages or len(messages) % 2:
        return None, "invalid_turn_order"
    clean = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") != ("user" if i % 2 == 0 else "assistant"):
            return None, "invalid_turn_order"
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            return None, "empty_or_nonstring_content"
        if re.search(r"<\|[^\n]*?\|>", content):
            return None, "embedded_special_marker"
        if any(unicodedata.category(c) == "Cc" and c not in "\n\r\t" for c in content):
            return None, "control_character"
        clean.append({"role": m["role"], "content": content.strip()})
    return {"messages": clean, "system_prompt": system_prompt}, None


def build_dataset(paths, out_dir, tokenizer, system_prompt, max_len=512,
                  valid_fraction=0.02, seed=20261103):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {out_dir}")
    if max_len < 8 or not 0 < valid_fraction < 1 or not paths:
        raise ValueError("Require inputs, max_len >= 8 and 0 < valid_fraction < 1")
    sid = special_ids(tokenizer)
    unique, quarantine, sources = {}, [], []
    reasons = Counter()
    raw_rows = 0
    metadata_system_differences = 0
    for path in map(Path, paths):
        source_bytes = path.read_bytes()
        sources.append({"path": path.as_posix(), "sha256": hashlib.sha256(source_bytes).hexdigest()})
        for line_no, line in enumerate(source_bytes.decode("utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            raw_rows += 1
            ref = {"source": path.as_posix(), "line": line_no}
            try:
                raw = json.loads(line)
                row, reason = validate_row(raw, system_prompt)
            except json.JSONDecodeError:
                raw, row, reason = line, None, "malformed_json"
            if reason:
                reasons[reason] += 1
                quarantine.append({**ref, "reason": reason, "original": raw})
                continue
            if raw.get("system_prompt") not in (None, system_prompt):
                metadata_system_differences += 1
            key = digest(serialized([(m["role"], normalized_text(m["content"])) for m in row["messages"]]))
            if key not in unique:
                unique[key] = {"row": row, "occurrences": []}
            unique[key]["occurrences"].append(ref)

    accepted, duplicate_rows = {}, 0
    for key, item in sorted(unique.items()):
        ids, labels = encode_messages(item["row"]["messages"], tokenizer, sid,
                                      system_prompt, max_len=max_len + 1)
        reason = "over_token_budget" if len(ids) > max_len else None
        if not reason and (len(ids) < 8 or not any(v != -100 for v in labels[1:])):
            reason = "no_supervised_tokens"
        if reason:
            for ref in item["occurrences"]:
                quarantine.append({**ref, "reason": reason, "original": item["row"]})
                reasons[reason] += 1
            continue
        item["tokens"] = len(ids)
        item["supervised_tokens"] = sum(v != -100 for v in labels[1:])
        accepted[key] = item
        duplicate_rows += len(item["occurrences"]) - 1

    splits = {"train": [], "valid": []}
    provenance = []
    group_sets = {"train": set(), "valid": set()}
    answer_counts = Counter()
    token_lengths = []
    multi_turn = 0
    for key, item in accepted.items():
        row = item["row"]
        group = question_key(row["messages"])
        score = int(digest(f"{seed}:{group}"), 16) / (1 << 256)
        split = "valid" if score < valid_fraction else "train"
        splits[split].append(row)
        group_sets[split].add(group)
        token_lengths.append(item["tokens"])
        multi_turn += len(row["messages"]) > 2
        answer_counts.update(normalized_text(m["content"]) for m in row["messages"] if m["role"] == "assistant")
        provenance.append({"dialog_sha256": key, "question_group_sha256": digest(group),
                           "split": split, "original_frequency": len(item["occurrences"]),
                           "tokens": item["tokens"], "supervised_tokens": item["supervised_tokens"],
                           "sources": item["occurrences"]})
    assert not group_sets["train"] & group_sets["valid"]
    lengths = sorted(token_lengths)
    report = {
        "sources": sources, "seed": seed, "max_len": max_len,
        "valid_fraction_target": valid_fraction, "system_sha256": digest(system_prompt),
        "tokenizer_sha256": digest(tokenizer.to_str()) if hasattr(tokenizer, "to_str") else None,
        "raw_rows": raw_rows, "accepted_unique_rows": len(accepted),
        "duplicate_rows_removed": duplicate_rows, "quarantined_rows": len(quarantine),
        "quarantine_reasons": dict(sorted(reasons.items())),
        "metadata_system_differences": metadata_system_differences,
        "train_rows": len(splits["train"]), "valid_rows": len(splits["valid"]),
        "train_question_groups": len(group_sets["train"]), "valid_question_groups": len(group_sets["valid"]),
        "question_group_overlap": 0, "multiturn_rows": multi_turn,
        "tokens_p50": lengths[len(lengths) // 2] if lengths else 0,
        "tokens_p95": lengths[min(int(len(lengths) * 0.95), len(lengths)-1)] if lengths else 0,
        "tokens_max": max(lengths, default=0),
        "top_answer_frequencies": [n for _, n in answer_counts.most_common(10)],
        "split_rule": "NFKC, whitespace/punctuation removal and casefold of opening user question; SHA256(seed:group). No semantic deduplication.",
        "historical_contamination_warning": "New split is disjoint internally. Old checkpoints may have seen either side; use newly authored unseen scenarios for unbiased testing.",
    }
    assert raw_rows == len(accepted) + duplicate_rows + len(quarantine)
    out_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in [("train", splits["train"]), ("valid", splits["valid"]),
                       ("provenance", provenance), ("quarantine", quarantine)]:
        with (out_dir / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(serialized(row) + "\n")
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tokenizer", default="data/tokenizer/char16k.json")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--valid-fraction", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=20261103)
    args = ap.parse_args()
    from .persona import PERSONA_SYSTEM
    from .tokenizer import load_tokenizer
    report = build_dataset(args.inputs, args.out_dir, load_tokenizer(args.tokenizer),
                           PERSONA_SYSTEM, args.max_len, args.valid_fraction, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
