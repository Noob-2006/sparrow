# Round 4: MTP acceptance / speed of several configs on the 4K essay prompt (normal prefill). usage: acc4k.ps1 OUT "cfg" ...
param([string]$Out, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cfgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD acc4k $(Get-Date -Format o)" | Set-Content $lock
$common = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p4k.txt', '--max-new', '512', '--ignore-eos')
foreach ($c in $Cfgs) {
    $x = $c -split ' ' | ? { $_ }
    "=== run: $c" | Out-File -Append -Encoding utf8 $Out
    & .\target\c\release\moe.exe @common @x 2>&1 | % { "$_" } | ? { $_ -match '\[moe\] decode|rror|panic' } | % { $_ -replace '\| cache hit.*', '' } | Out-File -Append -Encoding utf8 $Out
}
Remove-Item $lock -ErrorAction SilentlyContinue
