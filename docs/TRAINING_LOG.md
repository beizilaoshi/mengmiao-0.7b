# 筑梦喵 AI —— 从零训练的中文闲聊小模型

不是微调别人的大模型：**分词器、模型结构、训练代码、人设数据全部在这个文件夹里从零写起**。
目标只有一个：能像「筑梦喵」一样聊天——杯艺萱的女儿、筑梦社的吉祥物，温柔、句尾带喵、自称「梦喵」或「人家」。
不会写代码、不会算数学、被问到不认识的事就老实说不知道。

## 当前成品（截至 2026-11-07）

| 项目 | 值 |
| --- | --- |
| 模型 | **185.6M 参数**，20 层，d_model 896，16 头 / 4 组 KV（GQA），SwiGLU，RoPE，RMSNorm |
| 上下文 | 512 token（训练）／聊天时按需截断 |
| 分词器 | 字符级 BPE，词表 16384，约 1.72 字/token |
| 基座 | `runs/pretrain10`（300M 新对话语料）→ `runs/pretrain11`（8,000 步，val **3.9422**） |
| 人设模型 | `runs/sft42/best.pt`（val **0.4045**，去重后的 mix20），网页与桌面默认都是它 |
| 场景表 | `SITUATIONS` **173 组** + `BOUNDARY` 6 组 + `ADVICE` 48 组 |
| 显卡 | RTX 5060 8GB，ctx256/bs4/累积16 ≈ 每步 16K token，约 12K token/s |

已经踩过的三条硬结论：

1. **100M 装不下「听懂」**：训练内场景能答，换一种说法就崩。所以升到 185.6M。
2. **光靠模型不行，要靠表**：200M 在没见过的句法上必然瞎编，所以推理端有一整套「表 + 闸门」（见下文）。
   现在的分工是：**表负责正确，模型负责语气**。
3. **继续预训练收益已到顶**：同一份 706M token 反复过会越训越差（pretrain9 val 3.8898），换 300M 新语料也只到 3.9422，裸测（不经过表）照样串味。
   所以现在的提升路线是「扩表 + 语义检索」，不是堆训练步数。

## 怎么起

```powershell
# 网页聊天（8766）
.\.venv\Scripts\python.exe -m mengmiao.webchat --ckpt runs/sft42/best.pt --port 8766 --no-browser
# 训练监控面板（8765）
.\.venv\Scripts\python.exe -m mengmiao.monitor --run-dir runs/sft42 --port 8765 --no-browser
# 桌面壳（Electron，自动拉起 8766）
cd app; npm start
```

- 桌面壳默认模型写在 `app/main.js` 的 `CKPT`（现在是 `runs/sft42/best.pt`），可用环境变量 `MENGMIAO_CKPT` 覆盖。
- 不传 `--ckpt` 时，`webchat.py` 会扫 `runs/sft*/metrics.jsonl`，自动挑 val_loss 最低的 `best.pt`。
- Electron 启动前必须清掉 `ELECTRON_RUN_AS_NODE`，否则会当成 node 跑。

## 代码结构

```
mengmiao/
  tokenizer.py   字符级 BPE（char16k，16384）
  data.py        拼 token 流、SFT 样本、loss mask（历史坑：y 要左移一位）
  model.py       GPT：RoPE + GQA + SwiGLU + RMSNorm，presets 含 mengmiao-200m
  slices.py      语料切片（每片独立成段，窗口不跨片）→ slice256.bin
  train.py       预训练（metrics.jsonl + PAUSE 暂停 + --slice-len）
  sft.py         人设 SFT / 微调（--init 只载权重，不继承 step/optimizer）
  prep.py        stage5 语料 → token 流
  webchat.py     网页聊天服务（8766，SSE 逐字）
  monitor.py     训练监控面板（8765，/api/runs /api/stats /api/pause /api/resume）
  chat.py        命令行聊天

  # 人设与语料
  persona.py     PERSONA_SYSTEM + PAIRS 198 条 + make_dialogues
  stage2/3/4/5.py 公开陪伴语料、百科常识、知乎、维基的清洗
  curriculum_v5.py 自我认知/逻辑/语言 课程语料
  unknown.py     「我不知道」问答
  facts.py       常识表 344 条
  identity.py    自我认知 137 条
  values.py      三观问答
  clean.py       去重降噪
  curate.py      离线质检（group-disjoint split / quarantine）

  # 推理端「表」与闸门（核心）
  answers.py     FACTS+IDENTITY 建 TABLE（664 键），lookup / lookup_phrase
  situations.py  SITUATIONS 173 组 + BOUNDARY 6 组 + GENERIC 泛词 + match()
  advice.py      48 组实用建议 + 元请求（说话短点/说重点/怎么安慰…）
  semantic.py    语义闸门：模型隐状态 → 每个场景组一个向量，余弦 ≥0.72 就认「听懂了」
  refuse.py      64 条拒绝 + 正则（骂我/承诺永远/装前女友/侮辱词/要黄的）
  private.py     别人私事/密码/新闻/算命/涨跌/你猜
  reflect.py     回响兜底（没听懂就接关键词回一句，不编）
  memory.py      画像 + episodes + turns.jsonl
  life.py        first_met/last_seen/bond/diary/mood
```

## 推理端闸门（为什么她不会瞎编）

命中链（`webchat.py`），任何一环命中就直接回表里的句子，不生成：

```
me_hit（我是谁）→ lookup（常识/身份）→ match_boundary（别问/想静静）
→ refuse_answer（拒绝）→ match_situation（场景）→ lookup_phrase（同义变体）
→ advice_answer（建议/元请求）→ private_answer（私事/预测）
→ _semantic_hit（隐状态最近场景，≥0.72）→ mem.answer（记忆）
```

都没命中才让模型生成，生成后再过三道校验：

| 校验 | 触发 | 处理 |
| --- | --- | --- |
| `_looks_bad` | 太短/中文占比低/混英文/括号不配平/复读/超长 | 降温重试 3 次，仍坏→兜底 |
| `_overlap_ok` | 回复与用户输入无二字词交集且无共享实字 | 换 `reflect` 回响 |
| `_is_knowledge_question` | 像知识题但表里没有 | 直接说不知道 |

兜底顺序：`reflect(用户名词)` → `FALLBACK_EMO` → `FALLBACK`。

## 训练怎么做（当前流水线）

```powershell
# 1) 语料切片（维基 + 知乎 + NaturalConv/CPSDD + LCCC）
python -m mengmiao.slices --slice-len 256 --stage5 --zhihu --wiki-chars 480000000 `
  --out data/pretrain9/slice256.bin

# 2) 预训练（可 --init 接着上一版；注意 --init 不继承步数）
python -X utf8 -m mengmiao.train --preset mengmiao-200m --init runs/pretrain7/best.pt `
  --data data/pretrain7/slice256.bin --val-data data/pretrain4/valid.bin --slice-len 256 `
  --ctx 256 --batch-size 4 --grad-accum 16 --max-steps 12000 --lr 4e-5 --min-lr 2e-6 `
  --out-dir runs/pretrain8

# 3) 人设 SFT（从人设最好的 ckpt 接，别从基座重来）
python -X utf8 -m mengmiao.sft --preset mengmiao-200m --init runs/sft42/best.pt `
  --persona-data data/persona/mix20_train.jsonl --persona-valid data/persona/mix11_valid.jsonl `
  --lccc-dialogs 8000 --out-dir runs/sft43 --epochs 1.0 --lr 3e-6 --min-lr 6e-7

# 4) 考试（20 题 8 类，两个端口对比）
python -X utf8 _exam.py      # PORTS 里改端口，输出分类得分
```

暂停：在根目录建空文件 `PAUSE`，训练会在下一个保存点存盘退出；继续用 `--resume`（会继承 step/optimizer，`--init` 不会）。

## 低层优化（都是实测数字，不是照抄的「最佳实践」）

| 改动 | 结果 | 结论 |
| --- | --- | --- |
| `torch.compile`（配 triton-windows 3.9.0） | 11,515 → **15,222 tok/s**，显存 3.91 → 3.48 GB | **开**，`train.py`/`sft.py` 都有 `--compile` |
| `AdamW(fused=True)` | 少一层 kernel 启动开销 | **开**（不支持时自动回落） |
| SDPA `enable_gqa=True` | 11,515 → 9,214 tok/s（反而慢、还多占 0.4GB） | **关**，走 `repeat_interleave` |
| 生成期 KV cache | 80 token：**39 tok/s**，比整段重算的 57–61 慢 | **关**（`forward(caches=)` 保留备用） |

坑：torch 2.11 在 Windows 上默认没装 triton，`torch.compile` 直接 `TritonMissing`。
装 `pip install triton-windows -i https://mirrors.aliyun.com/pypi/simple`（`cp312-abi3` 轮子在 3.13 上可用）就好了。
编译过的模型存盘要取 `getattr(model, "_orig_mod", model)`，否则 state_dict 的键名会带 `_orig_mod.` 前缀。

## 踩过的坑（留档）

- **PS 5.1 按 ANSI 读 UTF-8**：无 BOM 的中文脚本报 `string is missing the terminator`；脚本一律纯 ASCII。
- **`(Get-Content -Raw).Replace() | Set-Content -Encoding UTF8`** 会把 UTF-8 源码读坏 → `SyntaxError: unterminated string literal`。修法：gb18030 回转 + 整份重写。
- **SFT 的 y 必须左移**：早期 `y[r,:len(labels)]=labels` 让模型学「复制当前字」→ 复读「是是是是」。
- **SFT 多样性 > 数量**：同一句 paraphrase 复制 3 份会把模型训成复读机（sft21 塌过）。
- **CE 降了不等于会说话**：专项课程 val 0.7087 但自由生成仍崩。
- **DataLoader worker 与主进程 argv 相同**：Windows 上杀「重复进程」先看 ParentProcessId，否则会误杀训练。
- **监控面板的「继续训练」曾经只会还原一半参数**：它从 `args.json` 重建命令时漏了 `--opt8bit/--bf16-params/--grad-ckpt/--compile`，0.5B 一恢复就退回 fp32 → 显存爆掉、看起来像「卡死」；更糟的是那次恢复又把 `args.json` 覆盖成默认值。
  现在：`monitor.py` 的 `_training_cmd()` 会把所有参数（含布尔开关）带回来，`train.py` 在 `--resume` 时不再覆盖 `args.json`。
- **同一端口跑出两个 webchat 进程**：`Start-Process` 重复拉起时旧进程还在，两个模型各占一份显存，训练就容易 OOM。起服务前先按端口清干净。
- **bf16 主权重不能配小学习率**：`--bf16-params` 让 0.5B 能 bs16 跑起来，但 SFT 用 lr 3e-6 时，更新量小于 bf16 的精度、直接被舍入，loss 卡在 6.0 一动不动。SFT 必须用 fp32 主权重（`--opt8bit --grad-ckpt --compile` 照开），lr 1e-5 一跑就掉到 2.0。
- **基座换代要配低 lr**：从 pretrain8 用 4e-6 跑 SFT，val 直接 0.3144（sft35 崩）；改用 4e-7 才是对的档。
- **0.5B 只吃一次 SFT，再训一轮就退化**（2026-11-11 实测，`_gen_eval2.py` 20 条全新留出说法）：
  - `runs/sft56`（pretrain14 → mix20 一次 1 epoch，lr 1e-5）：val 0.3649、**留出集 0/20**、90 条压测 2%、考试 15/20 ← 现役
  - `runs/sft57`（sft56 再训 mix26 接地数据，lr 3e-6）：val 0.3415、**留出集 5/20**、28 条 9/28 ← 判无效，已删
  - 前面几轮同样规律（sft53 2/20、sft54 6/20、sft50 7/20、sft48 9/20）：**val 一直在降、留出集一直在坏**，即在背训练集。
  - 结论：这个尺寸的验收只看留出集；val 降不是好消息。
- **0.5B 从零训 313M token 就够用**：`data/pretrain14`（lccc_large 全量、313.5M token、随机初始化 19,500 步、约 11 小时）→ sft56 留出集 0/20，质量第一次追平 185M。
- **同一个 313M 语料再训一个 epoch 也没用**（2026-11-12，`runs/overnight9.ps1`）：`runs/pretrain15` best val 4.1746（vs pretrain14 4.2002，几乎没动）→ `runs/sft58` val 0.3658 ≈ sft56 0.3649，但**留出集 3/20、28 条 5/28**（sft56 是 0/20、5/28）→ 判无效，`sft58` 与 `pretrain15` 已删。
  - 结论：这条语料的信息量已经被榨干；想再涨必须换**没见过的真人对话**，而不是多过一遍。

## 下一步（待办）

- 继续「查漏 → 补表」：`_cov.py` 是一组 78 条真实说法的覆盖率体检（现在 78/78 接住），再换一批新说法接着查。
- `mengmiao/semantic.py` 的阈值（0.72）还可以按真实聊天记录再标定；关键词表没覆盖的组，靠它兜。
- `runs/sft42` 已是默认；若以后换基座，SFT 的 lr 要重新标（pre4e-6 太高、4e-7 才稳）。
