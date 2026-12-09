# Phase 0: several CLI decode configs at ~256K from the saved prefix, one after another, under the big lock.
# usage: powershell -File bench\exp256.ps1 OUT.txt "cfg one flags" "cfg two flags" ...
param([string]$Out, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cfgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD exp256 $(Get-Date -Format o)" | Set-Content $lock
$base = 'C:\dev\moe-engine\fast\bench_p256k'
$common = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p256k.txt', '--max-new', '512', '--ignore-eos', '--load-prefix', $base)
foreach ($c in $Cfgs) {
    $all = $c -split ' ' | ? { $_ }
    $envs = @($all | ? { $_ -cmatch '^[A-Z_][A-Z0-9_]*=' })
    $x = @($all | ? { $_ -cnotmatch '^[A-Z_][A-Z0-9_]*=' })
    foreach ($kv in $envs) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    "=== run: $c $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
    & .\target\c\release\moe.exe @common @x 2>&1 | % { "$_" } | ? { $_ -match '\[moe\] (decode|VRAM used|GPU expert cache)|rror|panic|probe' } | Out-File -Append -Encoding utf8 $Out
    foreach ($kv in $envs) { Remove-Item "env:$(($kv -split '=', 2)[0])" -ErrorAction SilentlyContinue }
}
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
