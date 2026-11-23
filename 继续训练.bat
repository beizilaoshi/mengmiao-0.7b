@echo off
cd /d D:\mengmiaoAI
if exist PAUSE del PAUSE
set PYTHONIOENCODING=utf-8
start "mengmiao-sft33" /min .venv\Scripts\python.exe -X utf8 -m mengmiao.sft --preset mengmiao-200m --init runs/sft29/best.pt --persona-data data/persona/mix18_train.jsonl --persona-valid data/persona/mix11_valid.jsonl --persona-repeat 1 --lccc-dialogs 8000 --out-dir runs/sft33 --epochs 1.0 --lr 8e-7 --min-lr 2e-7 --warmup 150 --batch-size 4 --max-len 512 --eval-every 400 --save-every 800 --resume runs/sft33/last.pt
timeout /t 8 >nul
start "mengmiao-monitor" /min .venv\Scripts\python.exe -X utf8 -m mengmiao.monitor --run-dir runs/sft33 --port 8765 --no-browser
timeout /t 6 >nul
start "mengmiao-chat" /min .venv\Scripts\python.exe -X utf8 -m mengmiao.webchat --ckpt runs/sft29/best.pt --port 8766 --no-browser
echo.
echo training resumed, panel http://127.0.0.1:8765 , chat http://127.0.0.1:8766
