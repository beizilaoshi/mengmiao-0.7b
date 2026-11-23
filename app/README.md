# 筑梦喵 · 桌面聊天（app/）

只做三件事：**对话、上下文管理、记忆**。原 cupbox 的其它功能（工具、QQ、音乐、宠物）一律没带过来。

## 怎么开

双击根目录的 `启动梦喵.bat`。

- 它会用 `E:\测试\node_modules\electron\dist\electron.exe` 打开 `app/`；
- 如果 8766 端口的模型服务没起来，`main.js` 会自动在后台拉起
  `.venv\Scripts\python.exe -m mengmiao.webchat --ckpt runs/sft23/best.pt --port 8766 --no-browser`；
- 没有 electron 时退回浏览器打开 <http://127.0.0.1:8766/>。

## 界面

- 左侧：立绘、状态（醒着 · step）、`记忆` / `日记` / `关于` 三个标签页、语气与最长滑条、重新开始。
- 右侧：对话区、输入框，底部写着 **I love 梦喵**。
- 记忆标签页里：`她记得的事`（画像）+ `最近听你说`（片段），每一项都能点 × 删掉，也能「全部忘掉」。
- 日记标签页里：`她写下的日子` —— `data/memory/life.json` 里每天一条，带日期。
- 立绘下面那两行状态：`她软软的 · 现在 傍晚 17:40`、`今天陪你说了 12 句 · 一起第 3 天`，再加一行 `上次你们聊到：…`（跨天接续用）。

## 记忆是怎么存的

`mengmiao/memory.py` 三层：

1. **画像** `data/memory/profile.json` —— 从你说的话里抽出来稳定事实（名字/住处/去处/养了什么/喜欢/讨厌/最爱/年龄/生日/身份/在做的事）。
2. **片段** `data/memory/episodes.json` —— 带情绪或事件的话原样记下来（加班、生病、见面、难过…）。
3. **流水** `data/memory/turns.jsonl` —— 每轮问答追加一行，给以后的检索/摘要用。

每轮对话会把相关记忆拼进 system prompt（`context_block`），所以她会「记得」你说过什么；
新学到事实时，回复尾巴会加一句「（住处是杭州西湖区，人家记下来啦喵）」。

HTTP 侧：`GET /api/memory` 读全部，`POST /api/memory` 删单条。

## 现在的模型

`runs/sft26/best.pt`（200M 参数，step 25200），基座是 `runs/pretrain6/best.pt`（val 5.6711）。
换模型可以设环境变量 `MENGMIAO_CKPT`，或直接改 `main.js` 里的 `CKPT`。
她不会解题、也不会背百科；问到不知道的会承认，遇到常见的生活话题会走「接地」固定回答。
