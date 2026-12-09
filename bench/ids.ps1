# Round 7: fixed-k spec ids (--spec 1 --fixed-k, --predictors none) of several configs; prints which match the first.
# usage: ids.ps1 "EXE=moe_base.exe ENV=.. --flags" "..."    (EXE= picks target\c\release\<exe>, default moe.exe)
param([Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cfgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD ids $(Get-Date -Format o)" | Set-Content $lock
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p32k.txt', '--max-new', '64', '--ignore-eos', '--predictors', 'none', '--spec', '1', '--fixed-k', '--ids')
$res = @()
foreach ($cfg in $Cfgs) {
    $all = $cfg -split ' ' | ? { $_ }
    $exe = 'moe.exe'
    $envs = @($all | ? { $_ -cmatch '^[A-Z_][A-Z0-9_]*=' }); $x = @($all | ? { $_ -cnotmatch '^[A-Z_][A-Z0-9_]*=' })
    foreach ($kv in $envs) { $k, $v = $kv -split '=', 2; if ($k -eq 'EXE') { $exe = $v } else { Set-Item "env:$k" $v } }
    $ids = & ".\target\c\release\$exe" @c @x 2>&1 | % { "$_" } | ? { $_ -match '\[moe\] ids' }
    foreach ($kv in $envs) { Remove-Item "env:$(($kv -split '=', 2)[0])" -ErrorAction SilentlyContinue }
    $res += , $ids
    $same = ($ids -eq $res[0])
    $d = ''
    if (-not $same) { $p = $res[0] -split ', '; $q = $ids -split ', '; for ($i = 0; $i -lt $p.Count; $i++) { if ($p[$i] -ne $q[$i]) { $d = "first diff at $i"; break } } }
    "[$cfg] same as first: $same $d"
}
Remove-Item $lock -ErrorAction SilentlyContinue
