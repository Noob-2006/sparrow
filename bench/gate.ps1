# Quality gate (round 4): top-1 agreement vs the FP8 baseline (teacher-forced) on a short and a 256K probe.
# usage: powershell -File bench\gate.ps1 NAME [candidate engine flags...]
#   baseline dumps are made once per probe (bench\results\gate_base_*.json); the 256K probe loads PREFIX
#   (env GATE_PREFIX_CAND for a candidate whose KV layout differs, e.g. a tq4 prefix).
param([string]$Name, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cand)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD gate $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$exe = '.\target\c\release\moe.exe'
$out = "$r\gate_$Name.txt"
"=== gate $Name : $($Cand -join ' ') $(Get-Date -Format T)" | Out-File -Encoding utf8 $out
$probes = @(
    @{ n = 'p4k'; a = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p4k.txt', '--max-new', '256', '--ignore-eos') },
    @{ n = 'p256k'; a = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\p256k.txt', '--max-new', '256', '--ignore-eos', '--load-prefix', 'fast\bench_p256k') }
)
foreach ($p in $probes) {
    $b = "$r\gate_base_$($p.n)"
    if (-not (Test-Path "$b.json")) {
        & $exe @($p.a) --dump $b 2>&1 | % { "$_" } | Select-String '\[moe\] decode|rror' | % { "base $($p.n): $($_.Line)" } | Out-File -Append -Encoding utf8 $out
        Remove-Item "$b.bin" -ErrorAction SilentlyContinue
    }
    $a = $p.a
    if ($p.n -eq 'p256k' -and $env:GATE_PREFIX_CAND) { $a = $a[0..($a.Length - 2)] + @($env:GATE_PREFIX_CAND) }
    $log = "$r\gate_$Name.$($p.n).log"
    & $exe @a @Cand --force "$b.json" --ids 2>&1 | % { "$_" } | Out-File -Encoding utf8 $log
    $res = & python -I bench\gate_cmp.py "$b.json" $log
    "$($p.n): $res" | Out-File -Append -Encoding utf8 $out
}
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $out
