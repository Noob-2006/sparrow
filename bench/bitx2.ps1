# Bit-exactness vs a baseline binary (deterministic config, --predictors none): T=1 logit dump compare + spec ids.
# usage: bitx2.ps1 NAME [-OldExe target\c\release\moe_base.exe] [-Prompt bench\p32k.txt] [-NewEnv "K=V ..."]
param([string]$Name, [string]$OldExe = 'target\c\release\moe_base.exe', [string]$Prompt = 'bench\p32k.txt', [string]$NewEnv = '', [int]$MaxNew = 64, [string]$Both = '')
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD bitx2 $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', $Prompt, '--max-new', "$MaxNew", '--ignore-eos', '--predictors', 'none') + @($Both -split ' ' | ? { $_ })
function Run-Moe([string]$exe, [string]$envs, [string[]]$extra) {
    foreach ($kv in ($envs -split ' ' | ? { $_ })) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    $o = & $exe @c @extra 2>&1 | % { "$_" }
    foreach ($kv in ($envs -split ' ' | ? { $_ })) { $k = ($kv -split '=', 2)[0]; Remove-Item "env:$k" -ErrorAction SilentlyContinue }
    return $o
}
$new = '.\target\c\release\moe.exe'
Run-Moe $OldExe '' @('--mtp', 'off', '--dump', "$r\bx_${Name}_old") | Out-Null
Run-Moe $new $NewEnv @('--mtp', 'off', '--dump', "$r\bx_${Name}_new") | Out-Null
$cmp = & $new compare "$r\bx_${Name}_old" "$r\bx_${Name}_new" 2>&1
$a = Run-Moe $OldExe '' @('--spec', '1', '--ids') | ? { $_ -match '\[moe\] (ids|decode)' }
$b = Run-Moe $new $NewEnv @('--spec', '1', '--ids') | ? { $_ -match '\[moe\] (ids|decode)' }
$ia = ($a | ? { $_ -match 'ids' }); $ib = ($b | ? { $_ -match 'ids' })
Remove-Item "$r\bx_${Name}_old.bin", "$r\bx_${Name}_new.bin" -ErrorAction SilentlyContinue
Remove-Item $lock -ErrorAction SilentlyContinue
"$Name T=1: $cmp"
"$Name spec ids identical: $($ia -eq $ib)"
($a | ? { $_ -match 'decode' }) -replace '\| cache.*', ''
($b | ? { $_ -match 'decode' }) -replace '\| cache.*', ''
