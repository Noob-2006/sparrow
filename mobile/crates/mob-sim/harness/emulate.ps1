# Constrained emulation: run MA's `mob` CPU engine on this PC with a device's RAM budget, flash throttle and
# thread count, then compare its measured hit rate / flash traffic / tok/s with mob-sim on the same trace.
#
#   powershell -ExecutionPolicy Bypass -File crates\mob-sim\harness\emulate.ps1 -Device s26u [-N 256] [-Prompt file] [-Ctx 4096]
#
# Takes the big-resource lock (<repo>\.locks\big.lock) for the whole run and deletes it at the end.
# Device numbers come from DEVICES.md (see data/devices.json); flash bandwidth is the effective large-read
# bandwidth for expert-sized requests (S26U UFS 4.0 ~3.4 GB/s at 0.5-2 MB; MBA M5 512 GB ~6.3 GB/s).
param(
    [ValidateSet("s26u", "s26u16", "mba")] [string]$Device = "s26u",
    [int]$N = 256,
    [int]$Ctx = 4096,
    [string]$Prompt = "",
    [string]$Model = "",
    [string]$Mob = "",
    [switch]$NoBaseline
)
# Continue: under Windows PowerShell 5.1, "Stop" turns native stderr redirected with 2> into a terminating error (lead fix)
$ErrorActionPreference = "Continue"
$root = (Resolve-Path "$PSScriptRoot\..\..\..").Path   # mobile/
if ($Mob -eq "") { $Mob = "$root\target\ma\release\mob.exe" }
$sim = "$root\target\md\release\mob-sim.exe"
$here = "$root\crates\mob-sim"
switch ($Device) {
    "s26u"   { $ram = 6.0;  $bw = 3.4; $lat = 68; $thr = 8;  $layout = "$here\data\layout_UD-IQ3_S.json"; $q = "UD-IQ3_S" }
    "s26u16" { $ram = 11.0; $bw = 3.4; $lat = 68; $thr = 8;  $layout = "$here\data\layout_UD-IQ3_S.json"; $q = "UD-IQ3_S" }
    "mba"    { $ram = 10.7; $bw = 6.3; $lat = 55; $thr = 10; $layout = "$here\data\layout_UD-Q6_K.json";  $q = "UD-Q6_K" }
}
if ($Model -eq "") { $Model = "$root\models\$q\Qwen4-35B-A3B-$q-00001-of-00002.gguf" }
if (-not (Test-Path $Model)) { throw "model not present: $Model (download still running?)" }
if (-not (Test-Path $Mob)) { throw "mob CLI not built: $Mob (MA builds it: cargo build --release -p mob-core)" }
if ($Prompt -eq "") { $Prompt = "$here\data\traces\prompts\p1_essay.txt" }
$text = Get-Content -Raw -Encoding utf8 $Prompt
$out = "$here\harness\results"
New-Item -ItemType Directory -Force $out | Out-Null
$ts = Get-Date -Format "yyyyMMdd-HHmmss"
$tag = "$Device-$ts"

# --- big lock
$lock = Join-Path (Split-Path $root) ".locks\big.lock"
New-Item -ItemType Directory -Force (Split-Path $lock) | Out-Null
while ($true) {
    try {
        $fs = [System.IO.File]::Open($lock, [System.IO.FileMode]::CreateNew)
        $b = [System.Text.Encoding]::UTF8.GetBytes("MD mob-sim constrained emulation $(Get-Date -Format o)")
        $fs.Write($b, 0, $b.Length); $fs.Close(); break
    } catch {
        $age = (Get-Date) - (Get-Item $lock).LastWriteTime
        if ($age.TotalMinutes -gt 90) { Write-Host "stale lock ($([int]$age.TotalMinutes) min): $(Get-Content $lock)"; }
        Write-Host "big lock held: $(Get-Content $lock) - waiting 60 s"; Start-Sleep 60
    }
}
try {
    $common = @("-m", $Model, "-p", $text, "-n", "$N", "--threads", "$thr", "--ctx", "$Ctx")
    if (-not $NoBaseline) {
        Write-Host "[1/3] baseline (no RAM budget, no throttle)"
        & $Mob @common --trace "$out\$tag.base.trace" 2> "$out\$tag.base.log" | Out-File "$out\$tag.base.out"
    }
    Write-Host "[2/3] constrained: RAM $ram GB, flash $bw GB/s + $lat us, $thr threads"
    & $Mob @common --ram-budget $ram --flash-bw $bw --flash-lat $lat --trace "$out\$tag.run.trace" 2> "$out\$tag.run.log" | Out-File "$out\$tag.run.out"
    Write-Host "[3/3] constrained, no prefetch"
    & $Mob @common --ram-budget $ram --flash-bw $bw --flash-lat $lat --no-prefetch --trace "$out\$tag.nopf.trace" 2> "$out\$tag.nopf.log" | Out-File "$out\$tag.nopf.out"
} finally {
    Remove-Item $lock -ErrorAction SilentlyContinue
}
$baseLog = if ($NoBaseline) { (Get-ChildItem "$out\$Device-*.base.log" | Sort-Object LastWriteTime | Select-Object -Last 1).FullName } else { "$out\$tag.base.log" }
$report = "$out\$tag.md"
"# constrained emulation $tag ($Device, $q, RAM $ram GB, flash $bw GB/s + $lat us, $thr threads, $N tokens)`n" | Out-File -Encoding utf8 $report
"## with prefetch`n" | Out-File -Append -Encoding utf8 $report
& $sim emulate --layout $layout --trace "$out\$tag.run.trace" --log "$out\$tag.run.log" --baseline-log $baseLog --flash-bw $bw --flash-lat $lat --ctx $Ctx | Out-File -Append -Encoding utf8 $report
"`n## without prefetch (mob --no-prefetch)`n" | Out-File -Append -Encoding utf8 $report
& $sim emulate --layout $layout --trace "$out\$tag.nopf.trace" --log "$out\$tag.nopf.log" --baseline-log $baseLog --flash-bw $bw --flash-lat $lat --ctx $Ctx | Out-File -Append -Encoding utf8 $report
Get-Content $report
