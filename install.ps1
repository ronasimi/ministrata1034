<#
.SYNOPSIS
    install.ps1 - Set up ministrata-1034 on Windows 10/11 (AMD ROCm / HIP SDK, RX 6400 / RX 6500M / gfx1034).

.EXAMPLE
    .\install.ps1                        # Full install: venv, engine build, auto rocBLAS tuning, Qwen4 model
    .\install.ps1 -Models all            # Download all models from models.manifest.json (~54 GB)
    .\install.ps1 -Models none           # Build + tune only, skip model downloads
    .\install.ps1 -NoBuild               # Skip CMake/HIP engine compilation
    .\install.ps1 -SkipTune              # Skip automatic rocBLAS GEMM tuning
    .\install.ps1 -ForceTune             # Force re-tuning even if a matching table exists
#>
[CmdletBinding()]
param(
    [string]$Models = "qwen4",
    [string]$GpuArch = "gfx1034",
    [string]$RocmPath = "",
    [int]$Jobs = [Math]::Max(1, [int]([Environment]::ProcessorCount / 2)),
    [switch]$NoBuild,
    [switch]$SkipTune,
    [switch]$ForceTune,
    [switch]$WithVision
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$TermDir = Join-Path $Root "terminal"
$ModelsDir = Join-Path $Root "models"
$VenvDir = Join-Path $TermDir ".venv"
$Py = Join-Path $VenvDir "Scripts\python.exe"
$Pip = Join-Path $VenvDir "Scripts\pip.exe"

function Step($msg) { Write-Host "`n== $msg" -ForegroundColor Cyan }
function Warn($msg) { Write-Host "!! $msg" -ForegroundColor Yellow }
function Die($msg)  { Write-Host "xx $msg" -ForegroundColor Red; exit 1 }

# ---------------------------------------------------------------- 1. Checks
Step "checks"
$SysPy = Get-Command python -ErrorAction SilentlyContinue
if (-not $SysPy) { $SysPy = Get-Command py -ErrorAction SilentlyContinue }
if (-not $SysPy) { Die "Python 3.10+ not found on PATH. Install Python and retry." }

if (-not $RocmPath) { $RocmPath = $env:ROCM_PATH }
if (-not $RocmPath) { $RocmPath = $env:HIP_PATH }
if (-not $RocmPath) {
    $candidates = @(
        "C:\rocm",
        "C:\Program Files\AMD\ROCm"
    ) + (Get-ChildItem "C:\Program Files\AMD\ROCm" -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending | ForEach-Object { $_.FullName })
    foreach ($d in $candidates) {
        if ($d -and (Test-Path (Join-Path $d "lib\cmake\hip"))) { $RocmPath = $d; break }
    }
}
if (-not $RocmPath) { Die "ROCm / HIP SDK not found. Set -RocmPath or ROCM_PATH / HIP_PATH." }
$env:ROCM_PATH = $RocmPath
$env:HIP_PATH = $RocmPath
$RocmBin = Join-Path $RocmPath "bin"
$env:PATH = "$RocmBin;$env:PATH"
Write-Host "ROCm: $RocmPath | Arch: $GpuArch | Jobs: $Jobs"

# ---------------------------------------------------------------- 2. Python venv
Step "python venv (terminal\.venv)"
if (-not (Test-Path $Py)) {
    & $SysPy.Source -m venv $VenvDir
}
& $Pip install -q --upgrade pip
& $Pip install -q -r (Join-Path $TermDir "requirements.txt")
Write-Host ("ok: " + (& $Py --version))

# ---------------------------------------------------------------- 3. Build engines
if (-not $NoBuild) {
    Step "build engines (strata.exe + tune_rocblas.exe)"
    $Cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
    $Ninja = (Get-Command ninja -ErrorAction SilentlyContinue).Source
    if (-not $Cmake -or -not $Ninja) {
        & $Pip install -q -r (Join-Path $TermDir "requirements-build.txt")
        if (-not $Cmake) { $Cmake = Join-Path $VenvDir "Scripts\cmake.exe" }
        if (-not $Ninja) { $Ninja = Join-Path $VenvDir "Scripts\ninja.exe" }
    }
    $HipCC = @(
        (Join-Path $RocmPath "llvm\bin\clang++.exe"),
        (Join-Path $RocmPath "lib\llvm\bin\clang++.exe"),
        (Join-Path $RocmPath "bin\clang++.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $HipCC) { Die "HIP clang++ compiler not found under $RocmPath" }

    $BuildQ4 = Join-Path $TermDir "build-q4lite"
    & $Cmake -S (Join-Path $Root "engine") -B $BuildQ4 -G Ninja `
        "-DCMAKE_MAKE_PROGRAM=$Ninja" `
        "-DCMAKE_BUILD_TYPE=Release" `
        "-DCMAKE_HIP_COMPILER=$HipCC" `
        "-DCMAKE_HIP_ARCHITECTURES=$GpuArch" `
        "-DGPU_TARGETS=$GpuArch" `
        "-DCMAKE_PREFIX_PATH=$RocmPath" `
        "-Dhip_DIR=$(Join-Path $RocmPath 'lib\cmake\hip')" `
        "-DSTRATA_ENABLE_HIP=ON" "-DSTRATA_ENABLE_CUDA=OFF" "-DSTRATA_ENABLE_SYCL=OFF" `
        "-DSTRATA_BUILD_SPLIT=OFF" "-DSTRATA_BUILD_TESTS=OFF" "-DSTRATA_BUILD_CONVERSATION_TESTS=OFF" `
        "-DSTRATA_NATIVE_EXPERTS=ON" "-DSTRATA_OWN_CPU_QUANT=ON" "-DSTRATA_AMD_COMMUNITY_TUNING=ON" `
        "-DSTRATA_PORTABLE=OFF" "-DSTRATA_WERROR=OFF" "-DSTRATA_WINDOW_MAX_T=auto" `
        "-DSTRATA_BUILD_POLY=OFF" "-DSTRATA_GEOMETRY=q4_lite"
    & $Cmake --build $BuildQ4 --target strata tune_rocblas -j $Jobs

    if ($WithVision) {
        Step "build strata-vision.exe (CPU on-demand vision encoder)"
        $BuildVis = Join-Path $TermDir "build-vision"
        & $Cmake -S (Join-Path $TermDir "tools\vision") -B $BuildVis -G Ninja `
            "-DCMAKE_MAKE_PROGRAM=$Ninja" "-DCMAKE_BUILD_TYPE=Release"
        & $Cmake --build $BuildVis --target strata-vision -j $Jobs
    }
}

# ---------------------------------------------------------------- 4. Automatic rocBLAS tuning
$TuneBin = Join-Path $TermDir "build-q4lite\tune_rocblas.exe"
if (-not $SkipTune -and (Test-Path $TuneBin)) {
    Step "automatic rocBLAS tuning ($GpuArch + Qwen4 shapes)"
    $tuneArgs = @(
        (Join-Path $TermDir "tools\hip\auto_tune_rocblas.py"),
        "--tune-bin", $TuneBin,
        "--out-dir", (Join-Path $TermDir "tools\hip"),
        "--rocm-lib", $RocmBin
    )
    if ($ForceTune) { $tuneArgs += "--force" }
    & $Py @tuneArgs
    if ($LASTEXITCODE -ne 0) { Warn "rocBLAS auto-tuning failed (continuing with default rocBLAS)" }
}

# ---------------------------------------------------------------- 5. Models
if ($Models -ne "none") {
    Step "models (models.manifest.json)"
    $manifest = Get-Content (Join-Path $Root "models.manifest.json") -Raw | ConvertFrom-Json
    $wanted = $Models.Split(",") | ForEach-Object { $_.Trim() }
    foreach ($prop in $manifest.PSObject.Properties) {
        $key = $prop.Name
        if ($key.StartsWith("_")) { continue }
        $match = ($Models -eq "all") -or ($wanted -contains $key) -or (($wanted -contains "mellum") -and $key.StartsWith("mellum-"))
        if (-not $match) { continue }
        foreach ($f in $prop.Value) {
            $dst = Join-Path $ModelsDir $f.local
            New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
            if (Test-Path $dst) {
                if ($f.size -and (Get-Item $dst).Length -eq [int64]$f.size) {
                    Write-Host "have $($f.local)"
                    continue
                }
            }
            $url = "https://huggingface.co/$($f.repo)/resolve/main/$($f.file)"
            Write-Host "get  $($f.repo)/$($f.file) -> models\$($f.local)"
            $curlArgs = @("-fL", "--retry", "5", "-C", "-", "-o", "$dst.part", $url)
            if ($env:HF_TOKEN) { $curlArgs = @("-H", "Authorization: Bearer $($env:HF_TOKEN)") + $curlArgs }
            & curl.exe @curlArgs
            if ($LASTEXITCODE -ne 0) { Die "Download failed for $($f.local)" }
            Move-Item -Force "$dst.part" $dst
        }
    }
}

# ---------------------------------------------------------------- 6. Qwen4 pack
$Q1 = Join-Path $ModelsDir "qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
$Q2 = Join-Path $ModelsDir "qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf"
$PackDir = Join-Path $ModelsDir "packs\qwen4"
if (Test-Path $Q1) {
    Step "qwen4 pack (dense.bin + MTP drafter)"
    Push-Location $TermDir
    try {
        if (-not (Test-Path (Join-Path $PackDir "dense.bin"))) {
            & $Py tools\iq_pack.py --gguf $Q1 --out $PackDir --compat-bf16
        } else { Write-Host "have dense.bin" }
        if (-not (Test-Path (Join-Path $PackDir "mtp\experts.bin"))) {
            & $Py tools\mtp_rt_gguf.py --gguf $Q1 --out (Join-Path $PackDir "mtp")
        } else { Write-Host "have mtp drafter" }
    } finally { Pop-Location }
}

# ---------------------------------------------------------------- 7. Write Windows WDDM-safe config
Step "write Windows run config (terminal\strata-qwen4-win.json)"
$winCfg = @{
    exe = (Join-Path $TermDir "build-q4lite\strata.exe")
    args = @(
        "--pack", $PackDir,
        "--native", $Q1,
        "--ple-gguf", $Q2,
        "--max-context", "131072",
        "--kv", "q4_0",
        "--spec", "2",
        "--prefill", "512",
        "--kv-resident", "20480",
        "--ple-io", "direct",
        "--expert-profile", (Join-Path $PackDir "expert-profile.bin"),
        "--expert-cache", "auto",
        "--vram-reserve-mib", "256",
        "--mtp", (Join-Path $PackDir "mtp"),
        "--mtp-q4", "proj"
    )
    cwd = $TermDir
    tokenizer = (Join-Path $PackDir "tokenizer")
    model_name = "qwen4"
    arch = "qwen4exp"
    display_name = "Qwen4 35B-A3B GSQ-RCO IQ2_S (Windows WDDM)"
    log = (Join-Path $TermDir "strata-qwen4-win.log")
    lib_dirs = @($RocmBin)
    port = 8080
    gpu = 0
    gpus_asked = $true
    backend = "hip"
    parallel = 1
    env = @{
        STRATA_ROCBLAS_TUNING = (Join-Path $TermDir "tools\hip")
        STRATA_PF_FEWROWS = "1"
        STRATA_MTP_KEEP = "1"
        STRATA_PARTIAL_PIN_GIB = "5.0"
        STRATA_KV_HOST_DMA = "1"
        STRATA_PREFILL_CPU_SHARE = "auto"
        STRATA_EXP_MODE = "8"
        STRATA_TSUM = "1"
        STRATA_MEGAKERNEL = "0"
        STRATA_ADAPT_OVERLAP = "0"
    }
}
$winCfg | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $TermDir "strata-qwen4-win.json") -Encoding UTF8

Step "done"
Write-Host "Launch server:  cd terminal; .\.venv\Scripts\python.exe serve\server.py --engine strata --config strata-qwen4-win.json --port 8080 --host 0.0.0.0"
