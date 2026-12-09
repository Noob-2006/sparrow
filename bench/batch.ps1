# Round 7/8: multi-sequence decode at long context (--concurrency) for several configs, full output kept.
# usage: batch.ps1 OUT.txt "cfg flags" ...   (common: 262144 context, ctx 252000; env PFX = prefix base
# (default fast\bench_p256k, must match the KV format), EXE = binary; "ENV=val" tokens set env vars per run)
param([string]$Out, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cfgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD batch $(Get-Date -Format o)" | Set-Content $lock
$exe = if ($env:EXE) { $env:EXE } else { '.\target\c\release\moe.exe' }
foreach ($c in $Cfgs) {
    $all = $c -split ' ' | ? { $_ }
    $envs = @($all | ? { $_ -cmatch '^[A-Z_][A-Z0-9_]*=' }); $x = @($all | ? { $_ -cnotmatch '^[A-Z_][A-Z0-9_]*=' })
    foreach ($kv in $envs) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    $pfx = if ($env:PFX) { $env:PFX } else { 'fast\bench_p256k' }
    "=== run: $c (prefix $pfx) $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
    & $exe --max-context 262144 --effort off --load-prefix $pfx --bench-ctx 252000 @x 2>&1 | % { "$_" } | ? { $_ -match '\[(batch|moe|kv|engine)\]|rror|panic|tok/s' } | Out-File -Append -Encoding utf8 $Out
    foreach ($kv in $envs) { Remove-Item "env:$(($kv -split '=', 2)[0])" -ErrorAction SilentlyContinue }
}
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
