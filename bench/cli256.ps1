# Phase 0 helper: CLI decode at ~256K from a saved prefix (prefill once, then fast reruns).
# usage: powershell -File bench\cli256.ps1 OUT.txt [extra moe flags...]
param([string]$Out, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Extra)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD cli256 $(Get-Date -Format o)" | Set-Content $lock
$base = 'C:\dev\moe-engine\fast\bench_p256k'
$common = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p256k.txt', '--max-new', '512', '--ignore-eos')
if (-not (Test-Path "$base.meta") -and -not (Get-ChildItem "$base*" -ErrorAction SilentlyContinue)) {
    "=== save prefix $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
    & .\target\c\release\moe.exe @common --max-new 1 --save-prefix $base 2>&1 | % { "$_" } | Out-File -Append -Encoding utf8 $Out
}
"=== run: $($Extra -join ' ') $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
& .\target\c\release\moe.exe @common --load-prefix $base @Extra 2>&1 | % { "$_" } | Out-File -Append -Encoding utf8 $Out
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
