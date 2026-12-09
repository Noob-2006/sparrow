# Round 4: cross-config agreement: dump with flags A, teacher-forced run with flags B. usage: xchk.ps1 NAME PROMPT NEW "A flags" "B flags"
param([string]$Name, [string]$Prompt, [int]$New, [string]$A, [string]$B)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD xchk $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', $Prompt, '--max-new', "$New", '--ignore-eos')
$fa = @($A.Trim() -split ' ' | ? { $_ }); $fb = @($B.Trim() -split ' ' | ? { $_ })
& .\target\c\release\moe.exe @c @fa --dump "$r\x_$Name" 2>&1 | Out-Null
Remove-Item "$r\x_$Name.bin" -ErrorAction SilentlyContinue
& .\target\c\release\moe.exe @c @fb --force "$r\x_$Name.json" --ids 2>&1 | % { "$_" } | Out-File -Encoding utf8 "$r\x_$Name.log"
"$Name [$A] vs [$B]: $(python -I bench\gate_cmp.py "$r\x_$Name.json" "$r\x_$Name.log")" | Out-File -Append -Encoding utf8 "$r\xchk.txt"
Remove-Item $lock -ErrorAction SilentlyContinue
