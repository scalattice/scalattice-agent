# Build and package scalattice-agent for Windows x86_64 (same output as CI).
#
# Usage (PowerShell):
#   ./scripts/build-release.ps1
#
# CI entry point for Windows releases (called from .github/workflows/release.yml).
# For local Windows builds: Rust stable, VS C++ tools, CUDA 12.6+, Inno Setup 6.
# Then copy dist/ScalatticeAgentSetup-x86_64.exe (+ zip) to your Linux release host.
param(
    [string]$Target = "x86_64-pc-windows-msvc",
    [string]$Features = "win-gpu",
    [string]$PackageVersion = ""
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
. (Join-Path $PSScriptRoot "windows-build-common.ps1")

$syncVersion = $PackageVersion
if (-not $syncVersion -and $env:SCALATTICE_VERSION) {
    $syncVersion = $env:SCALATTICE_VERSION.TrimStart('v')
}
if ($syncVersion) {
    & (Join-Path $PSScriptRoot "sync-cargo-version.ps1") -Version $syncVersion
}

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    Write-Error "cargo not found - install Rust stable from https://rustup.rs"
}

Prioritize-SystemRustOnPath | Out-Null
Import-VsDevEnvironment
Prioritize-SystemRustOnPath | Out-Null
$env:TrackFileAccess = "false"

if (-not (Test-Path "Cargo.lock")) {
    Write-Host "==> Generating Cargo.lock"
    cargo generate-lockfile
}

Ensure-RustTarget -Target $Target

$env:CARGO_INCREMENTAL = "0"
if (-not $env:CUDA_PATH) {
    $defaultCuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
    if (Test-Path $defaultCuda) {
        $env:CUDA_PATH = $defaultCuda
    }
}
if ($env:CUDA_PATH) {
    $env:PATH = "$($env:CUDA_PATH)\bin;$env:PATH"
}

# win-gpu includes Vulkan; llama.cpp needs glslc from the LunarG SDK on this machine only.
Import-VulkanSdkEnv

$clang = Find-LibClangDir
if (-not $clang) {
    Write-Error "libclang.dll not found - run scripts\setup-windows-build.cmd"
}
$env:LIBCLANG_PATH = $clang

Set-CmakeNinjaMsvcEnv
Set-ShortCargoTargetDir
Set-WindowsBuildParallelism -Jobs 4
Clear-LlamaCmakeCache

# Cross-machine shard fabric needs ggml-rpc (CMake default is OFF).
$env:GGML_RPC = if ($env:GGML_RPC) { $env:GGML_RPC } else { 'ON' }
$targetRoot = Get-CargoTargetRoot
Get-ChildItem -Path $targetRoot -Recurse -Filter 'CMakeCache.txt' -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -match 'llama-cpp-sys-2.*[\\/]out[\\/]build[\\/]CMakeCache\.txt$' } |
    ForEach-Object {
        $text = Get-Content -LiteralPath $_.FullName -Raw -ErrorAction SilentlyContinue
        if ($text -match 'GGML_RPC:BOOL=OFF') {
            Write-Host "==> cleared llama.cpp cache with GGML_RPC=OFF ($($_.DirectoryName))"
            Remove-Item -LiteralPath $_.DirectoryName -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
$ensureRpc = Join-Path $PSScriptRoot 'ensure-rpc-hash-threshold.sh'
if (Test-Path -LiteralPath $ensureRpc) {
    $bash = Get-Command bash.exe -ErrorAction SilentlyContinue
    if ($bash) {
        & $bash.Source $ensureRpc
        if ($LASTEXITCODE -ne 0) {
            Write-Error "ensure-rpc-hash-threshold.sh failed with exit code $LASTEXITCODE"
        }
    } else {
        Write-Host '==> bash not on PATH; skipping HASH_THRESHOLD patch (GGML_RPC still ON)'
    }
}

# win-gpu = CUDA + Vulkan (replaces default Linux `gpu` feature set on Windows CI)
# Delay-load NVIDIA/Vulkan so the agent can start on CPU-only PCs / GitHub-hosted VMs.
# build.rs also sets these when the matching Cargo features are on.
$delayLoads = @(
    "/DELAYLOAD:nvcuda.dll",
    "/DELAYLOAD:cudart64_12.dll",
    "/DELAYLOAD:cublas64_12.dll",
    "/DELAYLOAD:cublasLt64_12.dll",
    "/DELAYLOAD:vulkan-1.dll"
)
$rustflags = [string]$env:RUSTFLAGS
foreach ($dll in $delayLoads) {
    if ($rustflags -notmatch [regex]::Escape($dll)) {
        $rustflags = ("{0} -C link-arg={1}" -f $rustflags.Trim(), $dll).Trim()
    }
}
if ($rustflags -notmatch 'delayimp') {
    $rustflags = ("{0} -C link-arg=delayimp.lib" -f $rustflags.Trim()).Trim()
}
$env:RUSTFLAGS = $rustflags
# llama-cpp-sys-2 hard_links ggml/llama DLLs into the profile dir and panics on
# AlreadyExists when rust-cache leaves stubs (utilityai/llama-cpp-rs#896).
# Cargo ≥1.100: OUT_DIR is build/<crate>/<hash>/out, so nth(3) is profile/build and
# hard_link needs profile/build/deps (not only profile/deps).
$profileDir = Join-Path (Get-CargoTargetRoot) (Join-Path $Target "release")
$buildDir = Join-Path $profileDir "build"
New-Item -ItemType Directory -Force -Path (Join-Path $profileDir "deps") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $buildDir "deps") | Out-Null
foreach ($dir in @(
    $profileDir,
    (Join-Path $profileDir "deps"),
    $buildDir,
    (Join-Path $buildDir "deps")
)) {
    if (-not (Test-Path $dir)) { continue }
    Get-ChildItem -Path $dir -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match '^(lib)?(ggml|llama|mtmd)' -and $_.Extension -match '\.(dll|lib)$' } |
        Remove-Item -Force -ErrorAction SilentlyContinue
}

Write-Host "==> cargo build --locked --release --target $Target --no-default-features --features $Features"
Write-Host "    RUSTFLAGS=$($env:RUSTFLAGS)"
cargo build --locked --release --target $Target --no-default-features --features $Features
if ($LASTEXITCODE -ne 0) {
    Write-Error "cargo build failed with exit code $LASTEXITCODE"
}

$releaseDir = Join-Path (Get-CargoTargetRoot) (Join-Path $Target "release")
$bin = Join-Path $releaseDir "scalattice-agent.exe"
if (-not (Test-Path $bin)) {
    Write-Error "Missing binary: $bin"
}

New-Item -ItemType Directory -Force -Path "dist" | Out-Null
Copy-Item -LiteralPath $bin -Destination "dist\scalattice-agent.exe" -Force

$targetRoot = Get-CargoTargetRoot
$pruned = Get-ChildItem -Path $targetRoot -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.DirectoryName -match '[\\/]deps$' -and $_.Name -like 'scalattice_agent-*' }
if ($pruned) {
    $bytes = ($pruned | Measure-Object -Property Length -Sum).Sum
    $pruned | Remove-Item -Force
    $gib = [math]::Round($bytes / 1GB, 1)
    Write-Host "==> pruned $($pruned.Count) leftover agent hash(es) from $targetRoot/**/deps (${gib} GB)"
}

# windows_subsystem=windows: --version often prints nothing (no console). Confirm the
# synced Cargo version is embedded in the PE instead of trusting empty stdout.
function Test-ExeContainsAscii([string]$ExePath, [string]$Needle) {
    if (-not $Needle) { return $false }
    $bytes = [System.IO.File]::ReadAllBytes($ExePath)
    $ascii = [System.Text.Encoding]::ASCII.GetString($bytes)
    return $ascii.IndexOf($Needle, [StringComparison]::Ordinal) -ge 0
}

$builtVersion = ""
try {
    $builtVersion = (& "dist\scalattice-agent.exe" --version 2>&1 | Out-String).Trim()
} catch {
    $builtVersion = ""
}
Write-Host "==> Built binary reports: $builtVersion"
if ($syncVersion) {
    $versionOk = $false
    if ($builtVersion -and ($builtVersion -match [regex]::Escape($syncVersion))) {
        $versionOk = $true
    } elseif (Test-ExeContainsAscii "dist\scalattice-agent.exe" $syncVersion) {
        Write-Host "==> --version empty (GUI subsystem); PE contains $syncVersion - OK"
        $versionOk = $true
    }
    if (-not $versionOk) {
        Write-Error "Version mismatch: binary is '$builtVersion' but release tag is $syncVersion. Clear rust-cache and rebuild."
    }
}

Copy-Item -LiteralPath (Join-Path $PSScriptRoot "..\installer\windows\scalattice-run.cmd") -Destination "dist\scalattice-run.cmd" -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "..\installer\windows\launch-tray.vbs") -Destination "dist\launch-tray.vbs" -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "..\installer\windows\launch-tray-interactive.vbs") -Destination "dist\launch-tray-interactive.vbs" -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "..\installer\windows\launch-background.vbs") -Destination "dist\launch-background.vbs" -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "..\installer\windows\launch-background-delayed.vbs") -Destination "dist\launch-background-delayed.vbs" -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "..\installer\windows\open-tray-debug.cmd") -Destination "dist\open-tray-debug.cmd" -Force
& (Join-Path $PSScriptRoot "bundle-release-windows.ps1") -Binary "dist\scalattice-agent.exe" -OutDir "dist" -BuildRoot $releaseDir

. (Join-Path $PSScriptRoot "sign-artifact-windows.ps1")
Invoke-ScalatticeArtifactSigning -Paths @(
    (Join-Path (Get-Location) "dist\scalattice-agent.exe")
)

Write-Host ""
Write-Host "==> Bundled runtime libraries"
Get-ChildItem dist\lib -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    lib\$($_.Name)" }
Get-ChildItem dist\*.dll -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "    $($_.Name)" }

if (-not $PackageVersion -and $env:SCALATTICE_VERSION) {
    $PackageVersion = $env:SCALATTICE_VERSION.TrimStart('v')
}

$archive = "dist\scalattice-agent-$Target.zip"
if (Test-Path $archive) { Remove-Item $archive -Force }

$zipItems = @(
    "dist\scalattice-agent.exe",
    "dist\scalattice-run.cmd",
    "dist\launch-tray.vbs",
    "dist\launch-background.vbs"
)
if (Test-Path "dist\lib") { $zipItems += "dist\lib" }
Get-ChildItem -Path "dist" -Filter "*.dll" -File -ErrorAction SilentlyContinue |
    ForEach-Object { $zipItems += $_.FullName }
Compress-Archive -Path $zipItems -DestinationPath $archive -Force

Write-Host ""
Write-Host "==> Built $archive"
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::OpenRead((Resolve-Path $archive)).Entries | ForEach-Object { Write-Host "    $($_.FullName)" }

if (Get-Command choco -ErrorAction SilentlyContinue) {
    if (-not (Test-Path "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") -and
        -not (Test-Path "${env:ProgramFiles}\Inno Setup 6\ISCC.exe")) {
        Write-Host "==> Installing Inno Setup (needed for ScalatticeAgentSetup-x86_64.exe)"
        choco install innosetup -y --no-progress | Out-Null
    }
}

if ((Test-Path "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe") -or (Test-Path "${env:ProgramFiles}\Inno Setup 6\ISCC.exe")) {
    $installerVersion = $PackageVersion
    if (-not $installerVersion -and $env:SCALATTICE_VERSION) {
        $installerVersion = $env:SCALATTICE_VERSION.TrimStart('v')
    }
    & (Join-Path $PSScriptRoot "build-windows-installer.ps1") -AppVersion $installerVersion
    Invoke-ScalatticeArtifactSigning -Paths @(
        (Join-Path (Get-Location) "dist\ScalatticeAgentSetup-x86_64.exe")
    )
} else {
    Write-Warning "Inno Setup not found - zip built but GUI installer skipped (install Inno Setup 6 and re-run)"
}
