# 梦喵AI 0.7B · Mengmiao 0.7B

> 一个 **698M 参数、从零训练** 的中文闲聊小模型：自研分词器、自己切的语料、随机初始化、预训练 + 人设微调，全部在这台 8GB 显存的单卡上跑完。
> 角色设定：杯艺萱的女儿、筑梦社的吉祥物，温柔、句尾带「喵」，自称「梦喵 / 人家」。

**这不是把 Qwen 拿来微调。** 分词器是自研的字符级 BPE，权重从随机初始化开始，训练脚本就是仓库里的 `mengmiao/train.py` 和 `mengmiao/sft.py`。

---

## 一、它现在是什么水平（诚实版）

| 验收项 | 结果 | 说明 |
|---|---|---|
| 留出集 20 条（训练里没出现过的新说法） | **1/20 不合格** | 同一套题 Qwen2.5-0.6B 微调版是 0/20 |
| 28 条裸生成题库 | **1/28 不合格** | |
| 90 条日常压测（空壳回响/复读/过短） | **6%** | |
| 人设考试 20 题（8 类） | **19/20** | 分数里有相当一部分由「回答表」贡献，见下 |

预训练验证集：`val_loss 3.4100 / ppl 30.3`（step 3200，698M 参数，332M token 语料）。

**必须知道的边界**

- 语料只有 **332M token**（LCCC 真人对话 + 知乎长答 + COIG + 微博/PersonaChat 对话），对 698M 参数是 `0.47 token/参数`，远低于 Chinchilla 最优的 20 倍——**它记住的是语感，不是知识**。
- 没有蒸馏、没有用大模型合成数据。人设数据是手写模板 + 规则改写生成的。
- 结构上采用「**表优先、模型兜底**」：常见场景（201 组情境、身份/拒绝/边界/常识表）直接查表，模型只负责表没覆盖的自由聊天。所以考试分高不代表模型本体强，**裸生成才是它的真实水平**。
- 8GB 显存下 698M 是天花板，再大就跑不动了。

---

## 二、结构

```
语料                              模型
├─ LCCC 真人对话 (lccc_large)      ├─ 自研 char-16k BPE 分词器（16384 词表）
├─ 中文 PersonaChat 对话           ├─ GPT 式 decoder：RoPE + GQA(16/4) + SwiGLU
├─ 微博对话                        ├─ d_model 1632 × 24 层 = 698,001,504 参数
├─ 知乎长答 (Zhihu-KOL)            └─ max_seq_len 1024
└─ COIG-CQIA 人类问答
        │
        ├─ slices.py → 256 token 定长切片（uint16 存储）
        ├─ train.py  → 预训练（切片随机开窗、8bit AdamW、梯度检查点、bf16）
        └─ sft.py    → 人设 SFT（只对 assistant 段算 loss）
                │
                └─ webchat.py → 本地 SSE 聊天服务（8766）+ 表/闸门/记忆/生活状态
                        └─ app/ → Electron 桌面壳
```

---

## 三、快速开始

```bash
# 1. 依赖
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt      # torch / tokenizers / jieba / numpy ...

# 2. 权重（1.38GB，放在 Release 里，不进 git）
#    下载 release 里的 best.pt，放成：
#    runs/scratch700e_sft/best.pt

# 3. 起聊天服务
.venv\Scripts\python -X utf8 -m mengmiao.webchat --ckpt runs/scratch700e_sft/best.pt --port 8766
# 打开 http://127.0.0.1:8766/

# 4. 桌面壳（可选）
cd app && npm install && npm start
# 想让桌面壳用 Qwen 微调版聊天：set MENGMIAO_QWEN=1
```

分词器已随仓库提供：`data/tokenizer/char16k.json`（8,000+ 字符表，1.72 字/token）。

---

## 四、从零复现

```bash
# 切语料（256 token 一片，uint16 存盘）
python -X utf8 -m mengmiao.slices --slice-len 256 --lccc data/raw/lccc_large.jsonl.gz \
    --max-tokens 600000000 --out data/pretrain/slice256.bin

# 拆分训练集和验证集（每条切片含 256 个 token）
# 警告：脚本会覆盖同目录下已有的 train.bin、valid.bin，成功后删除输入切片文件。
# 运行前先备份 slice256.bin 及已有的 train.bin、valid.bin。
python -X utf8 _split12.py data/pretrain/slice256.bin 40000

# 预训练（8GB 卡上的实测配方：bs8 × accum8 = 16K token/步，4.3K tok/s）
python -X utf8 -m mengmiao.train --preset mengmiao-700m \
    --data data/pretrain/train.bin --val-data data/pretrain/valid.bin \
    --slice-len 256 --ctx 256 --batch-size 8 --grad-accum 8 \
    --max-steps 13569 --lr 2e-4 --min-lr 1e-5 --warmup 500 --grad-clip 1.0 \
    --eval-every 500 --save-every 500 \
    --opt8bit --grad-ckpt --bf16-params --compile --out-dir runs/pretrain

# 人设 SFT（0.32 epoch、600 步是这批数据的拐点，多训就过拟合）
python -X utf8 -m mengmiao.sft --preset mengmiao-700m --init runs/pretrain/best.pt \
    --persona-data data/persona/mix34_train.jsonl --persona-valid data/persona/mix11_valid.jsonl \
    --lccc-dialogs 3000 --epochs 0.32 --lr 5e-6 --min-lr 1e-6 --batch-size 8 --max-len 320 \
    --opt8bit --grad-ckpt --out-dir runs/sft
```

验收脚本（都走本地接口，不进模型内部）：

```bash
python -X utf8 _gen_eval2.py runs/scratch700e_sft/best.pt      # 20 条留出集
python -X utf8 _gen_eval.py  runs/scratch700e_sft/best.pt      # 28 条题库
python -X utf8 _stress.py                                       # 90 条压测（需服务在跑）
python -X utf8 _exam.py                                         # 20 题人设考试（需服务在跑）
```

---

## 五、踩过的坑（都写在 `docs/SCRATCH_0.7B.md`）

1. **val_loss 会骗人**：SFT 训满 2,250 步 val 0.3078，留出集 7/20；只训 600 步 val 0.34，留出集 1/20。选点必须看留出集。
2. **700M 的 SFT 别开 `torch.compile`**：max-len 320 时会卡十几分钟不出步。
3. **8GB 卡上 0.5B/0.7B 训练时，最多一个推理服务**：两个 0.5B 服务 + 训练 = 8.7GB > 8.1GB，会卡死在换页。
4. **bf16 主权重 + 小 lr 的 SFT 会零更新**：更新量小于 bf16 精度被舍入成零，loss 一动不动；SFT 用 fp32 主权重。
5. **词表 15 万 + 长序列的 logits 是显存杀手**：自研 16k 词表反而是显存优势，但换 Qwen 就必须 bs4/len256/梯度检查点。

---

## 六、仓库内容

```
mengmiao/            训练与推理全部代码（分词器/模型/切片/训练/SFT/闸门/记忆/桌面服务）
app/                 Electron 桌面聊天壳
data/tokenizer/      自研 char-16k BPE 分词器
docs/SCRATCH_0.7B.md 从零训练的判定条件、复核命令、验收数字
runs/                只保留最终 checkpooint 的 args.json / metrics.jsonl（权重在 Release）
_gen_eval*.py        留出集与题库评测
_stress.py           90 条压测
_exam.py             20 题人设考试
_slice*.py           语料切片（分批、跳过已用前缀）
```

---

## 七、许可

代码与权重：**MIT**。人设文本（杯艺萱 / 筑梦社 / 梦喵）仅为示例设定，可替换成你自己的角色——改 `mengmiao/persona.py` 的 `PERSONA_SYSTEM` 重新跑 SFT 即可。

---

*训练环境：Windows 11 · RTX 5060 8GB · Python 3.13 · PyTorch 2.11+cu128 · bf16*

---

## 八、权重下载与「下次接着训」

**权重（1.35GB，FP32 主权重）**

```
https://github.com/beizilaoshi/mengmiao-0.7b/releases/download/v0.1.0/mengmiao-0.7b-sft-best.pt
```

放成 `runs/scratch700e_sft/best.pt` 就能直接起服务；想从它继续跑预训练或再 SFT，把它当 `--init`：

```bash
# 继续预训练（需要自己切新语料）
python -X utf8 -m mengmiao.train --preset mengmiao-700m --init runs/scratch700e_sft/best.pt \
    --data data/pretrain/train.bin --val-data data/pretrain/valid.bin \
    --slice-len 256 --ctx 256 --batch-size 8 --grad-accum 8 --max-steps 3000 \
    --lr 3e-5 --min-lr 2e-6 --opt8bit --grad-ckpt --bf16-params --compile --out-dir runs/pretrain_next

# 再来一轮人设 SFT（注意：600 步是拐点，别训满）
python -X utf8 -m mengmiao.sft --preset mengmiao-700m --init runs/scratch700e_sft/best.pt \
    --persona-data data/persona/mix34_train.jsonl --persona-valid data/persona/mix11_valid.jsonl \
    --lccc-dialogs 3000 --epochs 0.32 --lr 5e-6 --min-lr 1e-6 --batch-size 8 --max-len 320 \
    --opt8bit --grad-ckpt --out-dir runs/sft_next
```

训练元信息（每一步的 loss / val）都在仓库里：`runs/pretrain20/metrics.jsonl`、`runs/scratch700e_sft/metrics.jsonl`。
人设数据构造脚本：`_mix32.py`、`_mix20.py`、`_slice20.py`（后两个依赖 `data/raw` 下的原始 jsonl.gz，需自行下载 LCCC / PersonaChat / 微博对话）。
