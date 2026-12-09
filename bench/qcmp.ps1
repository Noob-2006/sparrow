# Round 8: KV-format quality at ~256K on the multi-needle prompt. Per config: make its native prefix once
# (fast\qn_NAME), free-run answer (needle score), teacher-forced run vs the fp8 reference (KL via moe compare).
# usage: qcmp.ps1 OUT.txt "NAME|flags" ...   (first config must be the reference, e.g. "fp8|")
param([string]$Out, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Cfgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD qcmp $(Get-Date -Format o)" | Set-Content $lock
$r = 'C:\dev\moe-engine\bench\results'
$exe = if ($env:EXE) { $env:EXE } else { '.\target\c\release\moe.exe' }
$c = @('--max-context', '262144', '--effort', 'off', '--prompt-file', 'bench\pneedle.txt', '--predictors', 'none', '--mtp', 'off')
$truth = Get-Content "$r\needles_truth.txt"
$ref = $null
if ($env:QREF) { $ref = $env:QREF }  # reuse an existing qn_ref (later sessions)
foreach ($cfg in $Cfgs) {
    $name, $fl = $cfg -split '\|', 2
    $all = $fl -split ' ' | ? { $_ }
    $envs = @($all | ? { $_ -cmatch '^[A-Z_][A-Z0-9_]*=' }); $x = @($all | ? { $_ -cnotmatch '^[A-Z_][A-Z0-9_]*=' })
    foreach ($kv in $envs) { $k, $v = $kv -split '=', 2; Set-Item "env:$k" $v }
    $pname = ($name -split '@')[0]
    $base = "C:\dev\moe-engine\fast\qn_$pname"
    if (-not (Test-Path "$base.main.kv")) {
        "=== $name save prefix $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
        & $exe @c @x --max-new 1 --save-prefix $base 2>&1 | % { "$_" } | ? { $_ -match 'prefix (prefill|persist)|rror|panic' } | Out-File -Append -Encoding utf8 $Out
    }
    "=== $name free $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
    $txt = & $exe @c @x --load-prefix $base --max-new 200 --dump "$r\qn_${name}_free" 2>&1 | % { "$_" }
    $txt | ? { $_ -match 'rror|panic|\[moe\] (decode|memory|vram)' } | Out-File -Append -Encoding utf8 $Out
    $gen = ($txt | ? { $_ -notmatch '^\[' }) -join "`n"
    $hit = @($truth | ? { $gen -match [regex]::Escape($_) }).Count
    "needles $hit/16 | $($gen -replace '\s+', ' ')" | Out-File -Append -Encoding utf8 $Out
    if ($null -eq $ref) {
        $ref = "$r\qn_${name}_free"
        & $exe @c @x --load-prefix $base --max-new 200 --ignore-eos --dump "$r\qn_ref" 2>&1 | Out-Null
    } else {
        & $exe @c @x --load-prefix $base --max-new 200 --ignore-eos --force "$r\qn_ref.json" --dump "$r\qn_${name}_forced" 2>&1 | Out-Null
        & $exe compare "$r\qn_ref" "$r\qn_${name}_forced" 2>&1 | % { "$_" } | Out-File -Append -Encoding utf8 $Out
    }
    foreach ($kv in $envs) { Remove-Item "env:$(($kv -split '=', 2)[0])" -ErrorAction SilentlyContinue }
}
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
