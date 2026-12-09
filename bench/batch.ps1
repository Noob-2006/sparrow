# Round 7: multi-sequence decode at long context (--concurrency) for several configs, full output kept.
# usage: batch.ps1 OUT.txt "cfg flags" ...   (common: 262144 context, prefix fast\bench_p256k, ctx 252000)
param([string]$Out, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cfgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD batch $(Get-Date -Format o)" | Set-Content $lock
foreach ($c in $Cfgs) {
    $all = $c -split ' ' | ? { $_ }
    $envs = @($all | ? { $_ -cmatch '^[A-Z_][A-Z0-9_]*=' }); $x = @($all | ? { $_ -cnotmatch '^[A-Z_][A-Z0-9_]*=' })
    foreach ($kv in $envs) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    "=== run: $c $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
    & .\target\c\release\moe.exe --max-context 262144 --effort off --load-prefix fast\bench_p256k --bench-ctx 252000 @x 2>&1 | % { "$_" } | ? { $_ -match '\[(batch|moe|kv|engine)\]|rror|panic|tok/s' } | Out-File -Append -Encoding utf8 $Out
    foreach ($kv in $envs) { Remove-Item "env:$(($kv -split '=', 2)[0])" -ErrorAction SilentlyContinue }
}
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
