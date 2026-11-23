$out = @()
$out += "elevated: " + ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$out += "whoami: " + (whoami)
$out += (whoami /groups | Select-String 'S-1-16-12288|S-1-16-16384')
$out | Out-File 'D:\mengmiaoAI\elev_test.log' -Encoding utf8
try { Stop-Service QQPCRtp -Force -ErrorAction Stop; "stop QQPCRtp OK" } catch { "stop QQPCRtp FAIL: $($_.Exception.Message)" }
try { (Get-Process -Id 11224).Kill(); "kill tray OK" } catch { "kill tray FAIL: $($_.Exception.Message)" }
