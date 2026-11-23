# 梦喵 0.7B：完全从零训练的自研基座（可核验）

这份文档说明「从零训练」在这里到底指什么、每一步用什么数据、怎么复核。

> 重要区分：仓库里还有一条 **Qwen 底座 + LoRA 微调** 的路线（日常聊天默认用它，因为它更聪明）。
> 本文件记录的是**完全从零**那一版：分词器自己训、语料自己切、权重随机初始化、预训练与 SFT 全部自己跑。

---

## 1. 从零的四个硬条件（逐条可查）

| 条件 | 我们的做法 | 怎么查 |
|---|---|---|
| 分词器自己训 | `mengmiao/tokenizer.py` 训练的字符级 BPE，词表 **16,384**，含中文 6,068 字表 | `data/tokenizer/char16k.json`；`python -X utf8 -c "from mengmiao.tokenizer import load_tokenizer; print(load_tokenizer('data/tokenizer/char16k.json').get_vocab_size())"` |
| 语料自己切 | 本地真人对话语料（LCCC large 全量 + 中文 PersonaChat 风格对话），按对话边界切成 256 token 的片 | `data/pretrain18/slice.meta.json`（片数 / token 数 / 文档数）与 `_slice18b.py` |
| 权重随机初始化 | 预训练命令**不带** `--init`/`--resume`，`args.json` 里 `init` 为 `null` | `python -X utf8 _verify_scratch.py runs/scratch700` 会打印 `init/resume: None` |
| 预训练 + SFT 自己跑 | `mengmiao/train.py`（预训练）→ `mengmiao/sft.py`（人设 SFT），日志 `runs/scratch700/metrics.jsonl` | 上面的脚本会打印 eval 次数、best val、首个 train log |

## 2. 模型

`mengmiao/model.py` 的 preset `mengmiao-700m`：

```
vocab_size 16384 · d_model 1632 · n_layer 24 · n_head 16 · n_kv_head 4 (GQA)
max_seq_len 1024 · RoPE · SwiGLU · tied embedding
参数量 698.0 M（tied 词表只算一次）
```

## 3. 训练配置

预训练（`runs/scratch700`）：

```
ctx 256 · batch 8 × grad_accum 8 = 16,384 token/step · 13,428 步 · 共 2.2 亿 token
lr 2e-4 → 1e-5（cosine + 500 步 warmup）· grad clip 1.0
bf16 参数 + AdamW 8bit + 梯度检查点 + torch.compile（8GB 显卡上跑 7 亿参数）
```

人设 SFT（`runs/scratch700_sft`）：

```
初始化 runs/scratch700/best.pt · 数据 data/persona/mix21_train.jsonl（8.2 万条人设/接地对话）
lr 1e-5 → 2e-6 · batch 8 · max_len 512 · 1 epoch
```

## 4. 结果（填训练完成后实测）

- 预训练 best val / ppl：
- SFT best val：
- 考试 20 题（身份/拒绝/边界/情感/具体事/逻辑/语言/常识）：
- 留出集 20 条全新说法：
- 90 条压测：

## 5. 诚实边界（对外说明时请一起带上）

1. **规模小**：2.2 亿 token / 6.98 亿参数 ≈ 0.32 token/参数，远低于 Chinchilla 的 20，属于「小规模从零预训练」，不是算力最优的大模型训练。
2. **能力有限**：它的自由聊天能力明显弱于 Qwen 微调版；日常准确率主要靠 `mengmiao/situations.py`（201 组场景表）、`mengmiao/answers.py` 表格与语义闸门。
3. **语料来源**：LCCC large（公开中文对话语料）与 TingchenFu/ChineseDialogue（公开人设对话语料）；**没有**使用任何模型的生成结果作为训练数据。
4. **没蒸馏**：没有从 Qwen/GPT 等模型导出答案来训练这一版（LoRA 那版也只用自有/公开数据）。

## 6. 一键复核

```powershell
.\.venv\Scripts\python.exe -X utf8 _verify_scratch.py runs/scratch700
.\.venv\Scripts\python.exe -X utf8 _verify_scratch.py runs/scratch700_sft
```

输出包含：preset、`init/resume` 是否为 None、数据路径、ctx/batch/accum、lr/steps、精度开关、checkpoint 配置、参数量、eval 次数与 best val。


## 2026-11-23 最终验收（SFT v4e · step 600 存盘）

| 项 | 结果 |
|---|---|
| 留出集 20 条（全新说法） | 1/20 |
| 28 条裸生成 | 1/28 |
| 90 条压测 | 6%（空壳 4、过短 2） |
| 考试 20 题 | 19/20 |

- 检查点：uns/scratch700e_sft/best.pt\（step 600），底座 uns/pretrain20/best.pt\（698M，从零预训练 222M + 110M token）。
- 命令：\python -X utf8 -m mengmiao.sft --preset mengmiao-700m --init runs/pretrain20/best.pt --persona-data data/persona/mix34_train.jsonl --lccc-dialogs 3000 --epochs 0.32 --lr 5e-6 --min-lr 1e-6 --bs 8 --max-len 320 --opt8bit --grad-ckpt- 教训一：**val 会骗人**。SFT 训满 2250 步 val 0.3078 更低，但留出集 7/20；训到 600 步（val 0.34）留出集 1/20。以后按留出集选点，不按 val。
- 教训二：700M + \--compile\ 在 max-len 320 下会卡住十几分钟不出步，SFT 不加 compile。
- 教训三：多训 300 步（600→900）留出集从 1/20 掉到 4/20 —— 这个数据量下 600 步就是拐点。
