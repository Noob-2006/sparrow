# Round 4: bit-exactness of a kernel change behind an env switch. Same binary, deterministic config (--predictors none).
# usage: bitx.ps1 NAME "ENV=1 ENV2=1" (env vars selecting the OLD path)  -> plain T=1 logits compare + spec (T=2) ids compare
param([string]$Name, [string]$OldEnv)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD bitx $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p4k.txt', '--max-new', '96', '--ignore-eos', '--predictors', 'none')
function Run-Moe([string]$envs, [string[]]$extra) {
    $saved = @{}
    foreach ($kv in ($envs -split ' ' | ? { $_ })) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    $o = & .\target\c\release\moe.exe @c @extra 2>&1 | % { "$_" }
    foreach ($kv in ($envs -split ' ' | ? { $_ })) { $k = ($kv -split '=', 2)[0]; Remove-Item "env:$k" -ErrorAction SilentlyContinue }
    return $o
}
Run-Moe $OldEnv @('--mtp', 'off', '--dump', "$r\bx_${Name}_old") | Out-Null
Run-Moe '' @('--mtp', 'off', '--dump', "$r\bx_${Name}_new") | Out-Null
$cmp = & .\target\c\release\moe.exe compare "$r\bx_${Name}_old" "$r\bx_${Name}_new" 2>&1
$a = Run-Moe $OldEnv @('--spec', '1', '--ids') | ? { $_ -match '\[moe\] (ids|decode)' }
$b = Run-Moe '' @('--spec', '1', '--ids') | ? { $_ -match '\[moe\] (ids|decode)' }
$ia = ($a | ? { $_ -match 'ids' }); $ib = ($b | ? { $_ -match 'ids' })
Remove-Item "$r\bx_${Name}_old.bin", "$r\bx_${Name}_new.bin" -ErrorAction SilentlyContinue
Remove-Item $lock -ErrorAction SilentlyContinue
"$Name T=1: $cmp"
"$Name spec ids identical: $($ia -eq $ib)"
($a | ? { $_ -match 'decode' }) -replace '\| cache.*', ''
($b | ? { $_ -match 'decode' }) -replace '\| cache.*', ''
