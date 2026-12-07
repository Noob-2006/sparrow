# Dot-source this in PowerShell:  . C:\dev\moe-engine\env.ps1
# Puts Rust, MSVC (x64), CUDA 13.5, CMake/Ninja and the project venv on PATH for this shell.
$vs = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$env:PATH = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer;$env:PATH"
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:CUDA_PATH\bin;$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;C:\dev\moe-engine\.venv\Scripts;$env:PATH"
$env:CARGO_TARGET_DIR = 'C:\dev\moe-engine\target'
$env:MOE_MODEL_DIR = 'D:\models\Qwen4-35B-A3B-FP8'
$env:MOE_FAST_DIR = 'C:\dev\moe-engine\fast'   # NVMe tier (Engram table, KV spill). D: is USB - never use it as a tier.
