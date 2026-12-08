# Round 4 acceptance: start `moe serve` (262K context, MTP), run bench_pd at ~256K (3 runs), stop the server.
# usage: powershell -File bench\serve256.ps1 OUT.txt CTXS MAX_NEW [engine flags...]
param([string]$Out, [string]$Ctxs = '250000,250000,250000', [int]$MaxNew = 512, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$EngArgs)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD serve256 $(Get-Date -Format o)" | Set-Content $lock
$e = @($EngArgs | ? { $_ })
$Eng = $e -join ' '
$args1 = @('serve', '--max-context', '262144', '--mtp', 'on') + $e + @('--', '--port', '8000', '--no-vision', '--max-batch', '1', '--k', '3', '--max-tokens', '32768')
$log = "$Out.server.log"
$p = Start-Process -FilePath .\target\c\release\moe.exe -ArgumentList $args1 -RedirectStandardError $log -RedirectStandardOutput "$log.out" -PassThru -WindowStyle Hidden
"=== server pid $($p.Id) flags: $Eng $(Get-Date -Format T)" | Out-File -Encoding utf8 $Out
$ok = $false
for ($i = 0; $i -lt 300; $i++) {
    Start-Sleep -Seconds 2
    try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 http://127.0.0.1:8000/v1/models; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}
    if ($p.HasExited) { break }
}
if ($ok) {
    & python -I bench\bench_pd.py 8000 sparrow $Ctxs $MaxNew 3.2 2>&1 | % { "$_" } | Out-File -Append -Encoding utf8 $Out
} else { "server did not come up" | Out-File -Append -Encoding utf8 $Out }
Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 3
Get-Content $log | Select-String 'VRAM used|released|decode|spec|error|panic' | Select-Object -Last 20 | % { $_.Line } | Out-File -Append -Encoding utf8 $Out
Remove-Item $lock -ErrorAction SilentlyContinue
"=== done $(Get-Date -Format T)" | Out-File -Append -Encoding utf8 $Out
