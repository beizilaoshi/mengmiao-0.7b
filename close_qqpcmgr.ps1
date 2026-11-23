$ErrorActionPreference = 'Continue'
$log = 'D:\mengmiaoAI\close_qqpcmgr.log'
"=== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start (elevated=$([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) ===" |
    Out-File -FilePath $log -Encoding utf8

function L([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Out-File -FilePath $log -Append -Encoding utf8 }

# 1) 先停服务，避免托盘被杀后被服务重新拉起
foreach ($s in 'QQPCRtp', 'qmbsrv', '3018') {
    $svc = Get-Service -Name $s -ErrorAction SilentlyContinue
    if (-not $svc) { L "service $s not present"; continue }
    if ($svc.Status -eq 'Stopped') { L "service $s already stopped"; continue }
    try {
        Stop-Service -Name $s -Force -ErrorAction Stop
        L "service $s stopped -> $((Get-Service $s).Status)"
    } catch {
        L "FAIL stop service $s : $($_.Exception.Message)"
    }
}

# 2) 结束管家相关进程
$names = 'QQPCTray', 'QQPCMgr', 'qmlauncher', 'QMLauncher', 'QMFileSearchProxy64',
         'QQPCSoftMgr', 'QMFloatWidget', 'QMHealthAssistor', 'QMDL', 'QQPCWSCController',
         'QQPCSoftCmd', 'QMGarbageAutoClean', 'QMUsbGuard', 'QMBootTimeOptimizer'
$killed = 0
foreach ($n in $names) {
    foreach ($p in (Get-Process -Name $n -ErrorAction SilentlyContinue)) {
        try {
            $p.Kill()
            L "killed $($p.Name) pid=$($p.Id)"
            $killed++
        } catch {
            L "FAIL kill $($p.Name) pid=$($p.Id) : $($_.Exception.Message)"
        }
    }
}
L "kill attempts issued: $killed"

Start-Sleep -Seconds 2

# 3) 复核
$rem = Get-Process -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'QQPC|qmbsrv|qmlauncher|QMFileSearch|QMFloat|QMDL|QMFloatWidget' }
if ($rem) { L ("remaining processes: " + (($rem | ForEach-Object { "$($_.Name)($($_.Id))" }) -join ', ')) } else { L 'remaining processes: none' }
$svcs = Get-Service -Name QQPCRtp, qmbsrv, 3018 -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Name)=$($_.Status)" }
L ("services now: " + ($svcs -join ', '))
"=== done ===" | Out-File -FilePath $log -Append -Encoding utf8
