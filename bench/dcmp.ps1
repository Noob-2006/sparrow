# Round 7: compare T=1 logit dumps of two runs of the current binary (args/env per run).
# usage: dcmp.ps1 NAME "ENV=.. --flags A" "ENV=.. --flags B"
param([string]$Name, [string]$A, [string]$B, [string]$Prompt = 'bench\p32k.txt')
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD dcmp $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$exe = '.\target\c\release\moe.exe'
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', $Prompt, '--max-new', '64', '--ignore-eos', '--predictors', 'none', '--mtp', 'off')
$i = 0
foreach ($cfg in @($A, $B)) {
    $all = $cfg -split ' ' | ? { $_ }
    $envs = @($all | ? { $_ -cmatch '^[A-Z_][A-Z0-9_]*=' }); $x = @($all | ? { $_ -cnotmatch '^[A-Z_][A-Z0-9_]*=' })
    foreach ($kv in $envs) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    $f = @(); if ($i -eq 1) { $f = @('--force', "$r\dc_${Name}_0.json") }
    & $exe @c @x @f --dump "$r\dc_${Name}_$i" 2>&1 | % { "$_" } | ? { $_ -match 'pf\]|\[moe\] prefill \d' } | % { $_ -replace '\| cache hit.*prefill MoE', '| MoE' }
    foreach ($kv in $envs) { Remove-Item "env:$(($kv -split '=', 2)[0])" -ErrorAction SilentlyContinue }
    $i++
}
& $exe compare "$r\dc_${Name}_0" "$r\dc_${Name}_1" 2>&1
Remove-Item $lock -ErrorAction SilentlyContinue
