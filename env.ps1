# Dot-source this in PowerShell from anywhere:  . <repo>\env.ps1
# Puts Rust, MSVC (x64), CUDA, CMake/Ninja and the repo's .venv on PATH for this shell.
# Machine-specific paths go in env.local.ps1 next to this file (not committed; copy env.local.example.ps1).
$repo = $PSScriptRoot
$local = Join-Path $repo 'env.local.ps1'
if (Test-Path $local) { . $local }

if (-not $env:MOE_VS_DIR) { $env:MOE_VS_DIR = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools' }
if (-not $env:CUDA_PATH)  { $env:CUDA_PATH  = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5' }
$vs = $env:MOE_VS_DIR
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$env:PATH = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer;$env:PATH"
cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
$env:PATH = "$env:USERPROFILE\.cargo\bin;$env:CUDA_PATH\bin;$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;$repo\.venv\Scripts;$env:PATH"
if (-not $env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR = Join-Path $repo 'target' }
# HF checkpoint directory (Qwen4-35B-A3B-FP8). Default: <repo>\models\Qwen4-35B-A3B-FP8.
if (-not $env:MOE_MODEL_DIR) { $env:MOE_MODEL_DIR = Join-Path $repo 'models\Qwen4-35B-A3B-FP8' }
# Fast tier (Engram table, KV spill): must be on local NVMe, never a USB drive. Default: <repo>\fast.
if (-not $env:MOE_FAST_DIR) { $env:MOE_FAST_DIR = Join-Path $repo 'fast' }
