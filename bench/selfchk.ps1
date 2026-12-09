# Round 4: run-to-run agreement of one config (dump run A, teacher-forced run B). usage: selfchk.ps1 NAME PROMPT NEW [flags...]
param([string]$Name, [string]$Prompt, [int]$New, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$F)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD selfchk $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', $Prompt, '--max-new', "$New", '--ignore-eos') + @($F | ? { $_ })
& .\target\c\release\moe.exe @c --dump "$r\self_$Name" 2>&1 | Out-Null
Remove-Item "$r\self_$Name.bin" -ErrorAction SilentlyContinue
& .\target\c\release\moe.exe @c --force "$r\self_$Name.json" --ids 2>&1 | % { "$_" } | Out-File -Encoding utf8 "$r\self_$Name.log"
"$Name ($($F -join ' ')): $(python -I bench\gate_cmp.py "$r\self_$Name.json" "$r\self_$Name.log")" | Out-File -Append -Encoding utf8 "$r\selfchk.txt"
Remove-Item $lock -ErrorAction SilentlyContinue
