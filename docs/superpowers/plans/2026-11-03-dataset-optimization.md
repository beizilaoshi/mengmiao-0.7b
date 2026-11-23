# Dataset Optimization Implementation Plan

> Execute inline using superpowers:executing-plans. User authorized data-only implementation; no further scope or approval request is needed.

**Goal:** Produce a reproducible, deduplicated SFT dataset with disjoint normalized opening-question groups, preserving original inputs.
**Architecture:** A standalone CPU builder validates and deduplicates JSONL messages, checks the current tokenizer's 512-token budget including persona, and splits by stable opening-question hash. It exports train/valid, quarantine and provenance/audit reports to a new directory.
**Tech Stack:** Python standard library, existing tokenizers and mengmiao.data.encode_messages.
**Spec:** docs/optimization-design-2026-11-03.md, restricted by user to data optimization only.

## Global Constraints

- No edits to training, inference, tokenizer or original datasets; no training launch.
- Preserve valid multi-turn conversations and distinct answers; no fabricated data or claimed semantic deduplication.
- Current SFT applies PERSONA_SYSTEM globally; budget checks must match that behavior.
- All new outputs go to data/persona/optimized_v1; refuse an existing destination.

## Review Focus

- Invalid roles, odd turn order, non-string content and malformed JSON are quarantined with source/line/reason.
- Duplicate text and metadata order must not create train/valid duplicates; preserve canonical original row and frequency provenance.
- Full-width punctuation/case/spacing variants of opening questions must share a split.
- Long prompts with no remaining answer and embedded special markers must not enter outputs.
- Rebuilding identical inputs produces identical data and report; pre-existing outputs must never be overwritten.

## Task 1: Dataset builder

- [x] Add unittest cases for validation, duplicates, question grouping, token budget and safe output.
- [x] Run tests and confirm missing builder causes failure.
- [x] Implement mengmiao/curate.py, exposing build_dataset(paths, out_dir, tokenizer, system_prompt, max_len=512, valid_fraction=0.02, seed=20261103).
- [x] Run unit tests; use actual tokenizer in integration verification.

## Task 2: Build and inspect

- [x] Build from mix12_train.jsonl plus mix11_valid.jsonl, preserving both sources.
- [x] Independently verify role order, duplicates, normalized opening-question split intersection and every row's token budget.
- [x] Rebuild to a temporary directory and compare output hashes; check original input hashes.
- [x] Write dataset README with counts, limits, provenance, GitHub references, optional future training command and historical contamination caveat.
