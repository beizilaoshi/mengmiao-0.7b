# 筑梦喵 一键脚本
#   .\run.ps1 setup      建环境 + 分词器 + 人设数据 + token 流（只需一次，已跑过）
#   .\run.ps1 train      预训练（可中断，下次 resume 接着跑）
#   .\run.ps1 resume     从 last.pt 续训
#   .\run.ps1 sft        人设微调
#   .\run.ps1 chat       聊天（= chat.ps1）
#   .\run.ps1 pause      暂停训练（创建 PAUSE 文件）
#   .\run.ps1 unpause    删除 PAUSE 文件
param([Parameter(Position=0)][string]$cmd = "train")

$py = ".\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"

switch ($cmd) {
  "setup" {
    & $py -m mengmiao.tokenizer --mode char --files data/raw/lccc_base_train.jsonl.gz `
        --out data/tokenizer/char16k.json --max-lines 400000 --n-chars 8000
    & $py -m mengmiao.persona --n 6000 --n-valid 300
    & $py -m mengmiao.prep --max-tokens 500000000 --max-dialogs 20000000
  }
  "train" {
    & $py -m mengmiao.train --data data/pretrain/train.bin --val-data data/pretrain/valid.bin `
        --out-dir runs/pretrain --batch-size 6 --grad-accum 16 --max-steps 10000
  }
  "resume" {
    & $py -m mengmiao.train --data data/pretrain/train.bin --val-data data/pretrain/valid.bin `
        --out-dir runs/pretrain --batch-size 6 --grad-accum 16 --max-steps 10000 `
        --resume runs/pretrain/last.pt
  }
  "sft" {
    & $py -m mengmiao.sft --init runs/pretrain/best.pt --out-dir runs/sft
  }
  "chat" {
    & $py -m mengmiao.chat --ckpt runs/sft/last.pt
  }
  "chatweb" {
    & $py -m mengmiao.webchat --ckpt runs/sft/last.pt
  }
  "monitor" {
    & $py -m mengmiao.monitor --run-dir runs/pretrain
  }
  "pause" {
    New-Item -ItemType File -Path PAUSE -Force | Out-Null
    Write-Host "已请求暂停：训练会在下一次保存点存盘退出。"
  }
  "unpause" {
    Remove-Item PAUSE -ErrorAction SilentlyContinue
    Write-Host "已删除 PAUSE，下次训练恢复正常。"
  }
  default {
    Write-Host "用法: .\run.ps1 [setup|train|resume|sft|chat|pause|unpause]"
  }
}
