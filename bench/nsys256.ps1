# Phase 0: nsys timeline of 256K decode (after model + prefix load), CUDA graph nodes traced.
param([string]$Name = 'p0_spec3', [string]$Flags = '--spec 3', [int]$Delay = 32, [int]$Duration = 8)
Set-Location C:\dev\moe-engine
. .\env.ps1
$lock = 'C:\dev\moe-engine\.locks\big.lock'
"LEAD nsys256 $(Get-Date -Format o)" | Set-Content $lock
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe'
$base = 'C:\dev\moe-engine\fast\bench_p256k'
$out = "C:\dev\moe-engine\bench\results\$Name"
Remove-Item "$out.sqlite","$out.nsys-rep" -ErrorAction SilentlyContinue
$x = $Flags -split ' ' | ? { $_ }
& $nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --delay=$Delay --duration=$Duration --output=$out --force-overwrite=true `
    .\target\c\release\moe.exe --max-context 262144 --effort off --prompt-file bench\p256k.txt --max-new 1500 --ignore-eos --load-prefix $base @x 2>&1 | % { "$_" } | ? { $_ -match '\[moe\] decode|rror|Generat|nsys' } | Out-File -Encoding utf8 "$out.log"
& $nsys stats --report cuda_gpu_kern_sum --format csv --output $out "$out.nsys-rep" 2>&1 | Out-Null
Remove-Item $lock -ErrorAction SilentlyContinue
"done" | Out-File -Append -Encoding utf8 "$out.log"
