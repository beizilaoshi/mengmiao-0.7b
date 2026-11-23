@echo off
chcp 65001 >nul
title 筑梦喵
rem 清掉这个变量，否则 electron 会当成 node 跑，起不来窗口
set ELECTRON_RUN_AS_NODE=
set ELECTRON="E:\测试\node_modules\electron\dist\electron.exe"
if exist %ELECTRON% (
  start "" %ELECTRON% "%~dp0app"
) else (
  echo 没找到 electron.exe，用浏览器打开界面：
  start "" "http://127.0.0.1:8766/"
)
