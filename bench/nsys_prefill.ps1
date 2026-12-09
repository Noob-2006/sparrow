# Round 7: nsys timeline of a prefill (prompt file, max-new 1) -> kernel summary CSV.
param([string]$Name = 'pf32k', [string]$Prompt = 'bench\p32k.txt', [string]$Flags = '', [int]$Delay = 20, [int]$Duration = 30)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD nsys_prefill $(Get-Date -Format o)" | Set-Content $lock
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe'
$out = "C:\dev\moe-engine\bench\results\$Name"
Remove-Item "$out.sqlite","$out.nsys-rep" -ErrorAction SilentlyContinue
$x = $Flags -split ' ' | ? { $_ }
& $nsys profile --trace=cuda --sample=none --cpuctxsw=none --delay=$Delay --duration=$Duration --output=$out --force-overwrite=true `
    .\target\c\release\moe.exe --max-context 262144 --effort off --prompt-file $Prompt --max-new 1 --ignore-eos @x 2>&1 | % { "$_" } | ? { $_ -match '\[moe\] (prefill|loaded)|rror|nsys' } | Out-File -Encoding utf8 "$out.log"
& $nsys stats --report cuda_gpu_kern_sum --format csv --output $out "$out.nsys-rep" 2>&1 | Out-Null
Remove-Item $lock -ErrorAction SilentlyContinue
"done" | Out-File -Append -Encoding utf8 "$out.log"
