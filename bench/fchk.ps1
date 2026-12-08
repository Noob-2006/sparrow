# Round 4: teacher-forced multi-row / rollback check at 256K vs a plain greedy baseline dump.
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD fchk $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p256k.txt', '--max-new', '200', '--ignore-eos', '--load-prefix', 'fast\bench_p256k')
$b = "$r\fchk_base"
$out = "$r\fchk.txt"
if (-not (Test-Path "$b.json")) { & .\target\c\release\moe.exe @c --dump $b 2>&1 | Out-Null; Remove-Item "$b.bin" -ErrorAction SilentlyContinue }
"=== $(Get-Date -Format T)" | Out-File -Encoding utf8 $out
foreach ($cfg in @('1,0', '1,0', '4,0', '2,0', '1,3', '1,1', '4,0')) {
    $ch, $jk = $cfg -split ','
    $env:MOE_FORCE_CHUNK = $ch; $env:MOE_FORCE_JUNK = $jk
    $log = "$r\fchk_$ch`_$jk.log"
    if ($ch -eq '1' -and $jk -eq '0') { Remove-Item Env:MOE_FORCE_CHUNK; Remove-Item Env:MOE_FORCE_JUNK }
    & .\target\c\release\moe.exe @c --force "$b.json" --ids 2>&1 | % { "$_" } | Out-File -Encoding utf8 $log
    "chunk $ch junk $jk : $(python -I bench\gate_cmp.py "$b.json" $log)" | Out-File -Append -Encoding utf8 $out
}
Remove-Item Env:MOE_FORCE_CHUNK, Env:MOE_FORCE_JUNK -ErrorAction SilentlyContinue
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done" | Out-File -Append -Encoding utf8 $out
