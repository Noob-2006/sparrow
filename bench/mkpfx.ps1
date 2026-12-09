# Round 8: save the ~250K p256k prefix in a given KV format (for batch.ps1). usage: mkpfx.ps1 BASE [moe flags]
param([string]$Base, [Parameter(ValueFromRemainingArguments = $true)] [string[]]$Extra)
Set-Location C:\dev\moe-engine
. .\env.ps1
$exe = if ($env:EXE) { $env:EXE } else { '.\target\c\release\moe.exe' }
if (Test-Path "$Base.main.kv") { "exists $Base"; exit 0 }
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD mkpfx $(Get-Date -Format o)" | Set-Content $lock
& $exe --max-context 262144 --effort off --prompt-file bench\p256k.txt --max-new 1 --save-prefix $Base @Extra 2>&1 | % { "$_" } | ? { $_ -match 'prefix (prefill|persist)|rror|panic' }
Remove-Item $lock -ErrorAction SilentlyContinue
