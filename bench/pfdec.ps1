# Round 7: prefill (prompt file) + decode in one CLI run per config; prints prefill and decode lines.
param([string]$Out, [string]$Prompt, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cfgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD pfdec $(Get-Date -Format o)" | Set-Content $lock
foreach ($c in $Cfgs) {
    $all = $c -split ' ' | ? { $_ }
    $envs = @($all | ? { $_ -cmatch '^[A-Z_][A-Z0-9_]*=' }); $x = @($all | ? { $_ -cnotmatch '^[A-Z_][A-Z0-9_]*=' })
    foreach ($kv in $envs) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    "=== run: $c $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
    & .\target\c\release\moe.exe --max-context 262144 --effort off --prompt-file $Prompt --max-new 512 --ignore-eos @x 2>&1 | % { "$_" } | ? { $_ -match '\[moe\] (prefill \d|decode)|rror|panic' } | % { $_ -replace 'per depth.*', '' } | Out-File -Append -Encoding utf8 $Out
    foreach ($kv in $envs) { Remove-Item "env:$(($kv -split '=', 2)[0])" -ErrorAction SilentlyContinue }
}
Remove-Item $lock -ErrorAction SilentlyContinue
