# 当前状态（2026-11-03 17:45）

一句话：200M 第二轮基座训完，线上跑 `runs/sft26/best.pt`；边界/接地做成表格直出；桌面 app 加了「她」的状态块与日记页。

## 服务
- 桌面软件：双击根目录 `启动梦喵.bat`（Electron 窗口，标题「筑梦喵」）
- 聊天 API：http://127.0.0.1:8766/（`/api/chat` SSE、`/api/info`、`/api/memory`、`/api/life`）
- 训练面板：http://127.0.0.1:8765/（`mengmiao.monitor --run-dir runs/pretrain --port 8765`）

## 模型
| 产物 | 说明 |
|---|---|
| `runs/pretrain6/best.pt` | 200M 第二轮基座，val 5.6711 @31200（ppl 290） |
| `runs/sft26/best.pt` | **线上模型**，mix12 数据，best 0.1895 @25200 |
| `runs/trial_boundary_grounded_20261103/best.pt` | 边界/接地专项实验，实体加权 val 1.2694→0.7087，暂不换线上 |

## 线上对话的响应顺序（`mengmiao/webchat.py`）
1. `answers.lookup`（常识/身份精确表）
2. `situations.boundary`（要空间/别追问 → 安静短句，不走模型）
3. `situations.match`（87 组生活细节接地）
4. `answers.lookup_phrase`（情绪短语）
5. `memory.answer`（记忆类问题）
6. 都没命中 → 模型生成 + 降噪闸门 + 回声兜底 + 记忆追加

## 记忆 / 跨天
- `data/memory/profile.json`（画像）、`episodes.json`（片段）、`turns.jsonl`（逐轮）、`life.json`（心情、羁绊、日记）
- `/api/life` 返回 mood/valence/energy/bond/days_together/diary
- `/api/info` 额外返回 `greeting`、`mood`、`last_topic`
- system prompt 里带「上次你们聊到：…」，让跨天接得上

## 复跑命令
- 人设 SFT：`python -m mengmiao.sft --preset mengmiao-200m --init runs/sft26/best.pt --persona-data data/persona/mix12_train.jsonl --persona-valid data/persona/mix11_valid.jsonl --persona-repeat 1 --lccc-dialogs 8000 --out-dir runs/sftXX --epochs 1.0 --lr 2e-6 --min-lr 5e-7 --batch-size 4 --max-len 512`
- 边界/接地专项：`python -m mengmiao.curriculum_v4` 后接 `python -m mengmiao.trial --out-dir runs/trial_XX --init runs/trial_entity_anchor_20261103/best.pt --train-data data/persona/curriculum_v4/train.jsonl --valid-data data/persona/curriculum_v4/valid.jsonl --scenarios data/persona/curriculum_v4/scenarios.json --steps 1200 --entity-weight 8 --anchor-weight 0.2 --last-answer-only`
- 数据策展（用户自写）：`python -m mengmiao.curate ...`，测试 `python -m pytest tests/test_curate.py -q`

## 还得记住的坑
- Windows 上 torch DataLoader worker 与主进程 argv 相同，判断重复启动要看 ParentProcessId
- `ELECTRON_RUN_AS_NODE=1` 会把 electron 变成 node，启动脚本必须清掉
- `monitor` 的 `?run=` 参数要 `unquote_plus` 解码，否则状态一直「未开始」
- `--persona-repeat` 默认 2，续训必须显式传 1
- ckpt 里 `config` 是 dict，`ModelConfig(**ck["config"])`
