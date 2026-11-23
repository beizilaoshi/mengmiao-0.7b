@echo off
chcp 65001 >nul
cd /d "%~dp0"
".venv\Scripts\python.exe" -m mengmiao.webchat --ckpt runs\sft\last.pt
pause
