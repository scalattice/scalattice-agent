# Shared helpers for Windows setup scripts (dot-sourced).

function Ensure-PowerShellExecutionPolicy {
    if (-not (Test-Admin)) { return }

    try {
        $machinePolicy = Get-ExecutionPolicy -Scope LocalMachine
        if ($machinePolicy -eq 'Restricted' -or $machinePolicy -eq 'Undefined') {
            Write-Host "==> Setting PowerShell execution policy to RemoteSigned (LocalMachine)"
            Set-ExecutionPolicy RemoteSigned -Scope LocalMachine -Force -ErrorAction Stop
            Write-Host "==> LocalMachine execution policy set to RemoteSigned"
        } else {
            Write-Host "==> LocalMachine execution policy already: $machinePolicy"
        }
    } catch {
        Write-Warning @"
Could not change LocalMachine execution policy: $_

This is usually fine. Self-hosted CI already runs scripts with -ExecutionPolicy Bypass.
If a future GHA step fails with 'running scripts is disabled', set policy in an
elevated PowerShell (not cmd):

  powershell -Command "Set-ExecutionPolicy RemoteSigned -Scope LocalMachine -Force"

Or check overrides with:

  powershell -Command "Get-ExecutionPolicy -List"
"@
    }
}

function Test-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Ensure-Chocolatey {
    if (Get-Command choco -ErrorAction SilentlyContinue) {
        return
    }

    $chocoRoot = "${env:ProgramData}\chocolatey"
    $chocoBin = Join-Path $chocoRoot "bin"
    $chocoExe = Join-Path $chocoBin "choco.exe"

    if (Test-Path $chocoExe) {
        Write-Host "==> Chocolatey found at $chocoBin (adding to PATH for this session)"
        $env:PATH = "$chocoBin;$env:PATH"
        if (Get-Command choco -ErrorAction SilentlyContinue) {
            return
        }
    }

    Write-Host "==> Installing Chocolatey"
    Set-ExecutionPolicy Bypass -Scope Process -Force
    Invoke-Expression ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))

    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:PATH = "$machinePath;$userPath"
    if ((Test-Path $chocoExe) -and -not (Get-Command choco -ErrorAction SilentlyContinue)) {
        $env:PATH = "$chocoBin;$env:PATH"
    }

    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) {
        Write-Error "Chocolatey is not available. Open a new Administrator terminal or reinstall from https://chocolatey.org/install"
    }
}

function Invoke-Choco {
    param([Parameter(Mandatory = $true)][string[]]$InstallArgs)
    Ensure-Chocolatey
    & choco @InstallArgs
    if ($LASTEXITCODE -ne 0) {
        throw "choco failed (exit $LASTEXITCODE): choco $($InstallArgs -join ' ')"
    }
}

function Add-MachinePathEntry {
    param([string]$Dir)

    if (-not $Dir -or -not (Test-Path $Dir)) { return }
    $machinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $parts = @($machinePath -split ';' | Where-Object { $_ })
    if ($parts -contains $Dir) { return }
    [Environment]::SetEnvironmentVariable("Path", "$Dir;$machinePath", "Machine")
    Write-Host "==> Added to Machine PATH: $Dir"
}

function Get-PrimaryRustCargoBin {
    return "C:\Rust\cargo\bin"
}

function Get-RunnerRustRoot {
    return "C:\ar\rust"
}

function Get-RunnerRustCargoBin {
    return Join-Path (Get-RunnerRustRoot) "cargo\bin"
}

function Get-RustHomesForCargoBin {
    param([Parameter(Mandatory)][string]$CargoBin)

    $cargoHome = Split-Path $CargoBin -Parent
    $root = Split-Path $cargoHome -Parent
    return @{
        CargoHome  = $cargoHome
        RustupHome = Join-Path $root "rustup"
    }
}

function Set-RustHomesForCargoBin {
    param([Parameter(Mandatory)][string]$CargoBin)

    $homes = Get-RustHomesForCargoBin $CargoBin
    $env:CARGO_HOME = $homes.CargoHome
    $env:RUSTUP_HOME = $homes.RustupHome
}

function Test-RustToolRunnable {
    param(
        [Parameter(Mandatory)][string]$Exe
    )

    if (-not (Test-Path -LiteralPath $Exe)) {
        return $false
    }
    return ((Invoke-NativeTool $Exe --version) -eq 0)
}

function Test-SystemRustRunnable {
    param([Parameter(Mandatory)][string]$CargoBin)

    if (-not (Test-Path -LiteralPath (Join-Path $CargoBin "cargo.exe"))) {
        return $false
    }

    Set-RustHomesForCargoBin $CargoBin
    if (-not (Test-RustToolRunnable (Join-Path $CargoBin "cargo.exe"))) {
        return $false
    }

    $rustc = Join-Path $CargoBin "rustc.exe"
    if (Test-Path -LiteralPath $rustc) {
        return (Test-RustToolRunnable $rustc)
    }

    $rustup = Join-Path $CargoBin "rustup.exe"
    if (-not (Test-Path -LiteralPath $rustup)) {
        return $false
    }

    $resolved = (& $rustup which rustc 2>$null).Trim()
    return ($LASTEXITCODE -eq 0) -and $resolved -and (Test-RustToolRunnable $resolved)
}

function Get-SystemRustCargoBin {
    $primary = Get-PrimaryRustCargoBin
    if (Test-SystemRustRunnable $primary) {
        return $primary
    }

    $runner = Get-RunnerRustCargoBin
    if (Test-SystemRustRunnable $runner) {
        return $runner
    }

    if (Test-Path -LiteralPath (Join-Path $primary "cargo.exe")) {
        return $primary
    }
    return $runner
}

function Get-SystemRustupHome {
    return Join-Path (Split-Path (Get-SystemCargoHome) -Parent) "rustup"
}

function Get-SystemCargoHome {
    return Split-Path (Get-SystemRustCargoBin) -Parent
}

function Invoke-IcaclsGrant {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Grant
    )

    if (-not (Test-Path -LiteralPath $Path)) { return }

    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & icacls $Path /grant $Grant /C /Q 1>$null 2>$null
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Invoke-NativeTool {
    param(
        [Parameter(Mandatory)][string]$Exe,
        [Parameter(ValueFromRemainingArguments = $true)][string[]]$ToolArgs
    )

    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @ToolArgs *>&1 | ForEach-Object { Write-Host $_ }
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Ensure-RunnerRustToolchain {
    param([switch]$ExportForCi)

    $primaryBin = Get-PrimaryRustCargoBin
    if (Test-SystemRustRunnable $primaryBin) {
        Write-Host "==> Using system Rust at $primaryBin"
        return
    }

    if (Test-Path -LiteralPath (Join-Path $primaryBin "cargo.exe")) {
        Write-Host "==> C:\Rust exists but is not runnable under the runner account; using C:\ar\rust"
    }

    $runnerRoot = Get-RunnerRustRoot
    $cargoHome = Join-Path $runnerRoot "cargo"
    $rustupHome = Join-Path $runnerRoot "rustup"
    $cargoExe = Join-Path $cargoHome "bin\cargo.exe"
    $rustupExe = Join-Path $cargoHome "bin\rustup.exe"

    New-Item -ItemType Directory -Force -Path (Join-Path $cargoHome "bin"), $rustupHome | Out-Null
    $env:RUSTUP_HOME = $rustupHome
    $env:CARGO_HOME = $cargoHome
    $env:RUSTUP_INIT_SKIP_PATH_CHECK = "yes"

    if (-not (Test-Path -LiteralPath $cargoExe)) {
        Write-Host "==> Installing runner-local Rust at $runnerRoot (C:\Rust unavailable)"
        $rustupInit = Join-Path $env:TEMP "rustup-init-runner.exe"
        Invoke-WebRequest -Uri "https://win.rustup.rs/x86_64" -OutFile $rustupInit
        Invoke-NativeTool $rustupInit -y --default-toolchain stable --no-modify-path | Out-Null
        if (-not (Test-Path -LiteralPath $cargoExe)) {
            throw "rustup-init failed to install cargo at $cargoExe"
        }
    }

    if (Test-Path -LiteralPath $rustupExe) {
        $code = Invoke-NativeTool $rustupExe target add x86_64-pc-windows-msvc
        if ($code -ne 0) {
            throw "rustup target add x86_64-pc-windows-msvc failed (exit $code)"
        }
    }

    Invoke-IcaclsGrant $runnerRoot "NT AUTHORITY\NETWORK SERVICE:(OI)(CI)M"
    Invoke-IcaclsGrant $runnerRoot "BUILTIN\Administrators:(OI)(CI)F"

    if ($ExportForCi -and $env:GITHUB_ENV) {
        "CARGO_HOME=$cargoHome" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
        "RUSTUP_HOME=$rustupHome" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
    }
}

function Show-SystemRustDiagnostics {
    Write-Host "==> Rust diagnostics:"
    Write-Host "    primary cargo: $(Test-Path (Join-Path (Get-PrimaryRustCargoBin) 'cargo.exe'))"
    Write-Host "    runner cargo:  $(Test-Path (Join-Path (Get-RunnerRustCargoBin) 'cargo.exe'))"
    Write-Host "    active bin:    $(Get-SystemRustCargoBin)"
    Write-Host "    CARGO_HOME:    $($env:CARGO_HOME)"
    Write-Host "    RUSTUP_HOME:   $($env:RUSTUP_HOME)"
}

function Set-SystemRustEnv {
    param([switch]$ExportForCi)

    $cargoHome = Get-SystemCargoHome
    $rustupHome = Get-SystemRustupHome
    $cargoExe = Join-Path $cargoHome "bin\cargo.exe"

    if (Test-Path $cargoExe) {
        $env:CARGO_HOME = $cargoHome
        $env:RUSTUP_HOME = $rustupHome
    } elseif ($env:CARGO_HOME) {
        if (-not $env:RUSTUP_HOME) {
            $env:RUSTUP_HOME = Join-Path (Split-Path $env:CARGO_HOME -Parent) "rustup"
        }
    } else {
        return $false
    }

    if ($ExportForCi -and $env:GITHUB_ENV) {
        "CARGO_HOME=$($env:CARGO_HOME)" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
        "RUSTUP_HOME=$($env:RUSTUP_HOME)" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
    }

    return $true
}

function Repair-SystemRustProxies {
    $rustBin = Get-SystemRustCargoBin
    $rustc = Join-Path $rustBin "rustc.exe"
    if (Test-Path -LiteralPath $rustc) {
        return $true
    }

    $rustup = Join-Path $rustBin "rustup.exe"
    if (-not (Test-Path -LiteralPath $rustup)) {
        return $false
    }

    Write-Host "==> Recreating missing rustup proxies in $rustBin"
    $rustupInit = Join-Path $env:TEMP "rustup-init-repair.exe"
    Invoke-WebRequest -Uri "https://win.rustup.rs/x86_64" -OutFile $rustupInit
    Invoke-NativeTool $rustupInit -y --default-toolchain stable --no-modify-path | Out-Null
    return (Test-Path -LiteralPath $rustc)
}

function Get-SystemRustTool {
    param(
        [Parameter(Mandatory)]
        [ValidateSet('rustc', 'cargo', 'rustup')]
        [string]$Name
    )

    Set-SystemRustEnv | Out-Null

    $rustBin = Get-SystemRustCargoBin
    Set-RustHomesForCargoBin $rustBin

    $exe = Join-Path $rustBin "$Name.exe"
    if ((Test-Path -LiteralPath $exe) -and (Test-RustToolRunnable $exe)) {
        return $exe
    }

    if ($Name -eq 'rustup') {
        if (Test-Path -LiteralPath $exe) { return $exe }
        throw "rustup.exe missing at $exe"
    }

    if (Repair-SystemRustProxies) {
        Set-RustHomesForCargoBin $rustBin
        $exe = Join-Path $rustBin "$Name.exe"
        if ((Test-Path -LiteralPath $exe) -and (Test-RustToolRunnable $exe)) {
            return $exe
        }
    }

    $rustup = Join-Path $rustBin "rustup.exe"
    if (-not (Test-Path -LiteralPath $rustup)) {
        throw "$Name.exe missing and rustup.exe not found at $rustup"
    }

    $resolved = (& $rustup which $Name).Trim()
    if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $resolved) -and (Test-RustToolRunnable $resolved)) {
        return $resolved
    }

    throw "$Name.exe is not runnable under $(Get-SystemRustCargoBin)"
}

function Prioritize-SystemRustOnPath {
    param([switch]$ExportForCi)

    if (-not (Set-SystemRustEnv)) {
        return $false
    }

    $rustBin = Get-SystemRustCargoBin
    if (-not (Test-Path $rustBin)) {
        return $false
    }

    $block = @(
        (Join-Path ${env:ProgramData} "chocolatey\lib\rust\tools"),
        (Join-Path ${env:ProgramData} "chocolatey\lib\rust\tools\bin")
    )
    $parts = @($env:PATH -split ';' | Where-Object {
            $_ -and ($_ -ne $rustBin) -and ($block -notcontains $_)
        })
    $env:PATH = ($rustBin + ';' + ($parts -join ';'))

    try {
        $rustc = Get-SystemRustTool rustc
        $cargo = Get-SystemRustTool cargo
    } catch {
        return $false
    }
    $env:RUSTC = $rustc
    $env:CARGO = $cargo

    if ($ExportForCi -and $env:GITHUB_ENV) {
        "PATH=$($env:PATH)" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
        "RUSTC=$rustc" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
        "CARGO=$cargo" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
        "CARGO_HOME=$($env:CARGO_HOME)" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
        "RUSTUP_HOME=$($env:RUSTUP_HOME)" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
    }

    return $true
}

function Ensure-RustTarget {
    param([string]$Target)

    # GitHub-hosted runners have rustup under the user profile, not C:\Rust.
    # Bootstrap C:\ar\rust when the system install is missing (same path the
    # old sync-cargo-version.ps1 side effect used to cover).
    Ensure-RunnerRustToolchain | Out-Null

    if (-not (Prioritize-SystemRustOnPath)) {
        Write-Error "Rust toolchain not found at C:\Rust - run scripts\setup-windows-build.cmd"
    }

    $rustBin = Get-SystemRustCargoBin
    $rustup = Get-SystemRustTool rustup
    $rustc = Get-SystemRustTool rustc
    $env:RUSTC = $rustc

    Write-Host "==> RUSTUP_HOME=$($env:RUSTUP_HOME)"
    Write-Host "==> CARGO_HOME=$($env:CARGO_HOME)"
    Write-Host "==> rustc: $rustc"
    Write-Host "==> rustup target add $Target"
    $code = Invoke-NativeTool $rustup target add $Target
    if ($code -ne 0) {
        throw "rustup target add $Target failed (exit $code)"
    }

    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $installed = @(& $rustup target list --installed)
    } finally {
        $ErrorActionPreference = $prev
    }
    if ($installed -notcontains $Target) {
        & $rustup show
        throw "Rust target not installed: $Target"
    }

    $sysroot = (& $rustc --target $Target --print sysroot).Trim()
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($sysroot)) {
        & $rustup show
        throw "rustc sysroot missing for target $Target"
    }
    if ($sysroot -notlike "$($env:RUSTUP_HOME)*") {
        throw @"
Wrong rustc sysroot: $sysroot
Expected under RUSTUP_HOME=$($env:RUSTUP_HOME)
Chocolatey rust is shadowing C:\Rust - check PATH order.
"@
    }
    Write-Host "==> Rust sysroot ($Target): $sysroot"
}

function Install-SystemWideRust {
    $rustRoot = "C:\Rust"
    $cargoHome = Join-Path $rustRoot "cargo"
    $rustupHome = Join-Path $rustRoot "rustup"
    $cargoExe = Join-Path $cargoHome "bin\cargo.exe"
    $rustupExe = Join-Path $cargoHome "bin\rustup.exe"
    $rustcExe = Join-Path $cargoHome "bin\rustc.exe"

    if ((Test-Path $cargoExe) -and (Test-Path $rustupExe) -and (Test-Path $rustcExe)) {
        Write-Host "==> System-wide Rust: $cargoExe"
        return
    }

    if (Test-Path $cargoExe) {
        Write-Host "==> Repairing incomplete C:\Rust installation"
    }

    Write-Host "==> Installing system-wide Rust at $rustRoot (for GHA runner service account)"
    New-Item -ItemType Directory -Force -Path (Join-Path $cargoHome "bin"), $rustupHome | Out-Null

    $env:RUSTUP_HOME = $rustupHome
    $env:CARGO_HOME = $cargoHome
    $env:RUSTUP_INIT_SKIP_PATH_CHECK = "yes"
    [Environment]::SetEnvironmentVariable("RUSTUP_HOME", $rustupHome, "Machine")
    [Environment]::SetEnvironmentVariable("CARGO_HOME", $cargoHome, "Machine")

    $rustupInit = Join-Path $env:TEMP "rustup-init.exe"
    Invoke-WebRequest -Uri "https://win.rustup.rs/x86_64" -OutFile $rustupInit
    $code = Invoke-NativeTool $rustupInit -y --default-toolchain stable --no-modify-path
    if ($code -ne 0) {
        throw "rustup-init failed (exit $code)"
    }
    if (-not (Test-Path $cargoExe)) {
        throw "rustup-init completed but cargo.exe missing at $cargoExe"
    }

    Invoke-IcaclsGrant $rustRoot "NT AUTHORITY\NETWORK SERVICE:(OI)(CI)M"
    Invoke-IcaclsGrant $rustRoot "BUILTIN\Administrators:(OI)(CI)F"
    Write-Host "==> System-wide Rust installed: $cargoExe"
}

function Test-LibClangCandidate {
    param([string]$Dir)

    if ([string]::IsNullOrWhiteSpace($Dir)) { return $false }
    if ($Dir -notmatch '^[a-zA-Z]:\\') { return $false }
    return Test-Path -LiteralPath (Join-Path $Dir "libclang.dll")
}

function Repair-LibClangMachineEnv {
    $stored = [Environment]::GetEnvironmentVariable("LIBCLANG_PATH", "Machine")
    if ($stored -and -not (Test-LibClangCandidate $stored)) {
        Write-Warning "Removing invalid machine LIBCLANG_PATH"
        [Environment]::SetEnvironmentVariable("LIBCLANG_PATH", $null, "Machine")
    }
    if ($env:LIBCLANG_PATH -and -not (Test-LibClangCandidate $env:LIBCLANG_PATH)) {
        Remove-Item Env:\LIBCLANG_PATH -ErrorAction SilentlyContinue
    }
}

function Find-LibClangDir {
    Repair-LibClangMachineEnv

    $candidates = @(
        $env:LIBCLANG_PATH,
        "${env:ProgramFiles}\LLVM\bin"
    )

    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsRoot = & $vswhere -latest -products * -property installationPath 2>$null
        if ($vsRoot) {
            $candidates += @(
                (Join-Path $vsRoot "VC\Tools\Llvm\bin"),
                (Join-Path $vsRoot "VC\Tools\Llvm\x64\bin")
            )
        }
    }

    foreach ($dir in $candidates) {
        if (Test-LibClangCandidate $dir) {
            return $dir
        }
    }
    return $null
}

function Install-LibClang {
    $existing = Find-LibClangDir
    if ($existing) {
        Write-Host "==> libclang: $existing"
        return $existing
    }

    Write-Host "==> Installing LLVM (libclang.dll for bindgen)"
    Ensure-Chocolatey
    & choco install -y --no-progress llvm *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "choco install llvm failed (exit $LASTEXITCODE)"
    }

    $dir = Find-LibClangDir
    if (-not $dir) {
        Write-Error "llvm package installed but libclang.dll not found"
    }
    Write-Host "==> libclang installed: $dir"
    return $dir
}

function Set-LibClangEnv {
    param([string]$Dir)

    if (-not (Test-LibClangCandidate $Dir)) {
        Write-Warning "Skipping invalid LIBCLANG_PATH: $Dir"
        return
    }
    $env:LIBCLANG_PATH = $Dir
    [Environment]::SetEnvironmentVariable("LIBCLANG_PATH", $Dir, "Machine")
    Add-MachinePathEntry $Dir
}

function Get-WindowsBuildPathEntries {
    $paths = @()

    foreach ($dir in @(
            (Get-SystemRustCargoBin),
            "${env:ProgramData}\chocolatey\bin",
            "${env:ProgramFiles}\Git\bin",
            "$env:USERPROFILE\.cargo\bin"
        )) {
        if ((Test-Path $dir) -and ($paths -notcontains $dir)) {
            $paths += $dir
        }
    }

    $cuda = $env:CUDA_PATH
    if (-not $cuda) {
        $cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
    }
    if ($cuda -and (Test-Path "$cuda\bin")) {
        $paths += "$cuda\bin"
    }

    $clang = Find-LibClangDir
    if ($clang -and ($paths -notcontains $clang)) {
        $paths += $clang
    }

    return $paths
}

function Ensure-BuildMachinePath {
    Add-MachinePathEntry "${env:ProgramData}\chocolatey\bin"
    Add-MachinePathEntry "${env:ProgramFiles}\Git\bin"

    Install-SystemWideRust
    Add-MachinePathEntry (Get-PrimaryRustCargoBin)

    $cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
    if (Test-Path "$cuda\bin") {
        Add-MachinePathEntry "$cuda\bin"
        if (-not $env:CUDA_PATH) {
            [Environment]::SetEnvironmentVariable("CUDA_PATH", $cuda, "Machine")
        }
    }

    Set-LibClangEnv -Dir (Install-LibClang)
}

function Remove-GitUsrBinFromPath {
    $block = @(
        (Join-Path ${env:ProgramFiles} "Git\usr\bin"),
        (Join-Path ${env:ProgramFiles(x86)} "Git\usr\bin")
    )
    $parts = @($env:PATH -split ';' | Where-Object { $_ -and ($block -notcontains $_) })
    $env:PATH = ($parts -join ';')
}

function Test-MsvcLinkerOnPath {
    $link = Get-Command link.exe -ErrorAction SilentlyContinue
    if (-not $link) { return $false }
    return $link.Source -notmatch '\\Git\\usr\\bin\\'
}

function Get-VsInstallPath {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return $null }
    return & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
}

function Ensure-VsCmakeOnPath {
    $installPath = Get-VsInstallPath
    if (-not $installPath) { return }

    foreach ($sub in @(
            "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin",
            "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
        )) {
        $dir = Join-Path $installPath $sub
        if (Test-Path $dir) {
            $env:PATH = "$dir;$env:PATH"
        }
    }

    $cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($cmake) {
        Write-Host "==> cmake: $($cmake.Source)"
    } else {
        Write-Warning "cmake.exe not found - install VS C++ CMake components"
    }
}

function Test-MsvcDevEnvironmentActive {
    return [bool]$env:INCLUDE -and [bool]$env:LIB -and
        (Get-Command cl.exe -ErrorAction SilentlyContinue) -and
        (Test-MsvcLinkerOnPath)
}

function Find-MsvcClExe {
    $installPath = Get-VsInstallPath
    if (-not $installPath) { return $null }
    $tools = Join-Path $installPath 'VC\Tools\MSVC'
    if (-not (Test-Path $tools)) { return $null }
    $dirs = @(Get-ChildItem -LiteralPath $tools -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending)
    foreach ($dir in $dirs) {
        $cl = Join-Path $dir.FullName 'bin\Hostx64\x64\cl.exe'
        if (Test-Path -LiteralPath $cl) { return $cl }
    }
    return $null
}

function Ensure-MsvcClOnPath {
    $existing = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($existing) { return $existing.Source }

    $cl = Find-MsvcClExe
    if (-not $cl) { return $null }
    $bin = Split-Path -Parent $cl
    $env:Path = "$bin;$env:Path"
    Write-Host "==> Prepended MSVC bin (cl missing after VsDevCmd): $bin"
    return $cl
}

function Import-VsDevEnvironment {
    Remove-GitUsrBinFromPath

    if (Test-MsvcDevEnvironmentActive) {
        Write-Host "==> MSVC environment active"
        Write-Host "    cl:   $((Get-Command cl.exe).Source)"
        Write-Host "    link: $((Get-Command link.exe).Source)"
        Ensure-VsCmakeOnPath
        return
    }

    $installPath = Get-VsInstallPath
    if (-not $installPath) {
        throw "Visual Studio C++ tools not found - run scripts\setup-windows-build.cmd"
    }

    $devCmd = Join-Path $installPath "Common7\Tools\VsDevCmd.bat"
    if (-not (Test-Path $devCmd)) {
        throw "VsDevCmd.bat not found under $installPath"
    }

    Write-Host "==> Loading MSVC environment from VsDevCmd.bat"
    # cmd may emit UTF-16-ish noise; normalize to lines and apply every VAR=value.
    $envDump = & cmd.exe /c "`"$devCmd`" -no_logo -arch=amd64 -host_arch=amd64 && set" 2>&1 |
        ForEach-Object { "$_" }
    foreach ($line in $envDump) {
        $text = [string]$line
        $eq = $text.IndexOf('=')
        if ($eq -lt 1) { continue }
        $name = $text.Substring(0, $eq)
        # Skip cmd junk / VS banners mistaken for env vars.
        if ($name -match '[\s<>]') { continue }
        $value = $text.Substring($eq + 1)
        Set-Item -Path "Env:$name" -Value $value
    }

    [void](Ensure-MsvcClOnPath)

    if (-not (Test-MsvcDevEnvironmentActive)) {
        $clHint = Find-MsvcClExe
        throw @"
MSVC environment incomplete after VsDevCmd.bat (INCLUDE/LIB or cl.exe missing).
  VS install: $installPath
  cl candidate: $(if ($clHint) { $clHint } else { '(none - install VS Build Tools workload Desktop development with C++)' })
Open 'x64 Native Tools Command Prompt for VS' and confirm cl.exe works, then re-run.
"@
    }
    Write-Host "==> MSVC cl:   $((Get-Command cl.exe).Source)"
    Write-Host "==> MSVC link: $((Get-Command link.exe).Source)"
    Ensure-VsCmakeOnPath
}

function Compress-BuildPathForCuda {
    # nvcc re-runs vcvars64.bat; if PATH is already long, that bat fails with
    # "The input line is too long" and CUDA compiler id dies. Keep only build tools.
    $keep = New-Object System.Collections.Generic.List[string]
    $add = {
        param([string]$Dir)
        if (-not $Dir) { return }
        $Dir = $Dir.Trim().TrimEnd('\')
        if (-not $Dir -or -not (Test-Path -LiteralPath $Dir)) { return }
        foreach ($existing in $keep) {
            if ([string]::Equals($existing, $Dir, [StringComparison]::OrdinalIgnoreCase)) { return }
        }
        [void]$keep.Add($Dir)
    }

    foreach ($name in @(
            'cl', 'link', 'lib', 'rc', 'mt', 'cmake', 'ninja', 'nvcc',
            'cargo', 'rustc', 'rustup', 'git', 'glslc'
        )) {
        $cmd = Get-Command "$name.exe" -ErrorAction SilentlyContinue
        if ($cmd) { & $add (Split-Path -Parent $cmd.Source) }
    }

    $roots = @(
        (Get-VsInstallPath),
        (Join-Path ${env:ProgramFiles(x86)} 'Windows Kits'),
        (Join-Path $env:ProgramFiles 'CMake'),
        (Join-Path ${env:ProgramFiles(x86)} 'CMake'),
        $env:CUDA_PATH,
        'C:\VulkanSDK',
        'C:\Rust',
        'C:\ar\rust',
        (Join-Path $env:USERPROFILE '.cargo\bin'),
        (Join-Path $env:SystemRoot 'System32'),
        $env:SystemRoot,
        (Join-Path $env:SystemRoot 'System32\Wbem'),
        (Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0')
    ) | Where-Object { $_ }

    foreach ($part in @($env:Path -split ';' | Where-Object { $_ })) {
        $full = $part.Trim().TrimEnd('\')
        if (-not $full) { continue }
        foreach ($root in $roots) {
            $rootTrim = ([string]$root).TrimEnd('\')
            if ($full.StartsWith($rootTrim, [StringComparison]::OrdinalIgnoreCase)) {
                & $add $full
                break
            }
        }
    }

    # Prefer MSVC HostX64 ahead of everything else.
    $cl = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($cl) {
        $msvcBin = (Split-Path -Parent $cl.Source).TrimEnd('\')
        $ordered = New-Object System.Collections.Generic.List[string]
        [void]$ordered.Add($msvcBin)
        foreach ($entry in $keep) {
            if (-not [string]::Equals($entry, $msvcBin, [StringComparison]::OrdinalIgnoreCase)) {
                [void]$ordered.Add($entry)
            }
        }
        $keep = $ordered
    }

    $before = $env:Path.Length
    $env:Path = ($keep -join ';')
    Write-Host "==> Compressed PATH for CUDA/nvcc: $before -> $($env:Path.Length) chars ($($keep.Count) entries)"
    if ($env:Path.Length -gt 6000) {
        Write-Warning "PATH still long ($($env:Path.Length)); nvcc/vcvars may fail with 'input line is too long'"
    }
}

function Set-CmakeNinjaMsvcEnv {
    Import-VsDevEnvironment

    $cl = (Get-Command cl.exe -ErrorAction SilentlyContinue).Source
    if (-not $cl) {
        $cl = Ensure-MsvcClOnPath
    }
    if (-not $cl) {
        throw "cl.exe not found for CMake/CUDA - install VS Build Tools C++ workload"
    }

    $env:CC = $cl
    $env:CXX = $cl
    # nvcc invokes the host compiler by name; pin full path so CUDA enable_language
    # does not fail with "'cl.exe' is not recognized" in a stripped PATH.
    $env:CUDAHOSTCXX = $cl
    $env:CMAKE_CUDA_HOST_COMPILER = $cl
    $env:CMAKE_GENERATOR = "Ninja"
    $env:CMAKE_OBJECT_PATH_MAX = "512"

    $ninja = Get-Command ninja.exe -ErrorAction SilentlyContinue
    if ($ninja) {
        $env:CMAKE_MAKE_PROGRAM = $ninja.Source
    } else {
        Write-Warning "ninja.exe not found on PATH"
    }

    # Do NOT set CMAKE_ARGS: llama-cpp-sys/cmake-rs forwards CMAKE_* env vars as
    # -D CMAKE_ARGS=... which pollutes configure and is unused by the project.
    Remove-Item Env:CMAKE_ARGS -ErrorAction SilentlyContinue

    Compress-BuildPathForCuda

    # Re-resolve after PATH compression.
    $cl = (Get-Command cl.exe -ErrorAction SilentlyContinue).Source
    if (-not $cl) {
        throw "cl.exe lost after PATH compression"
    }
    $env:CC = $cl
    $env:CXX = $cl
    $env:CUDAHOSTCXX = $cl
    $env:CMAKE_CUDA_HOST_COMPILER = $cl

    Write-Host "==> CMAKE_GENERATOR=Ninja"
    Write-Host "==> CC/CXX=$cl"
    Write-Host "==> CUDAHOSTCXX=$cl"
    if ($ninja) {
        Write-Host "==> CMAKE_MAKE_PROGRAM=$($ninja.Source)"
    }
}

function Get-ShortCargoTargetRoot {
  return "C:\ar\t"
}

function Get-CargoTargetRoot {
  if ($env:CARGO_TARGET_DIR) {
    return $env:CARGO_TARGET_DIR
  }
  return "target"
}

function Ensure-ShortBuildDirs {
  $root = "C:\ar"
  $target = Get-ShortCargoTargetRoot
  $runnerRust = Get-RunnerRustRoot
  New-Item -ItemType Directory -Force -Path $root, $target, $runnerRust | Out-Null

  if (Test-Admin) {
    Invoke-IcaclsGrant $root "NT AUTHORITY\NETWORK SERVICE:(OI)(CI)M"
    Invoke-IcaclsGrant $root "BUILTIN\Administrators:(OI)(CI)F"
    Write-Host "==> Short build dir ready: $target (runner Rust: $runnerRust)"
  } else {
    Write-Host "==> Short build dir ready: $target"
  }
}

function Ensure-ShortBuildDirsForCi {
  New-Item -ItemType Directory -Force -Path "C:\ar", (Get-ShortCargoTargetRoot), (Get-RunnerRustRoot) -ErrorAction SilentlyContinue | Out-Null
}

function Set-ShortCargoTargetDir {
  param([switch]$ExportForCi)

  $targetDir = Get-ShortCargoTargetRoot
  New-Item -ItemType Directory -Force -Path $targetDir -ErrorAction SilentlyContinue | Out-Null
  $env:CARGO_TARGET_DIR = $targetDir

  if ($ExportForCi -and $env:GITHUB_ENV) {
    "CARGO_TARGET_DIR=$targetDir" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
  }

  Write-Host "==> CARGO_TARGET_DIR=$targetDir"
}

function Set-WindowsBuildParallelism {
  param(
    [int]$Jobs = 4
  )

  $env:CARGO_BUILD_JOBS = "$Jobs"
  $env:CMAKE_BUILD_PARALLEL_LEVEL = "$Jobs"

  if ($env:GITHUB_ENV) {
    "CARGO_BUILD_JOBS=$Jobs" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
    "CMAKE_BUILD_PARALLEL_LEVEL=$Jobs" | Out-File -FilePath $env:GITHUB_ENV -Append -Encoding utf8
  }

  Write-Host "==> Parallel build jobs: $Jobs"
}

function Clear-LlamaCmakeCache {
    # Persistent C:\ar\t on the self-hosted runner can leave llama.cpp CMake trees where
    # cmake-rs skips configure ("already configured") but build.ninja is gone after a
    # cancelled/failed job. Always wipe those out\build dirs before cargo build.
    # Cargo ≤1.99: build/llama-cpp-sys-2-<hash>/out/build
    # Cargo ≥1.100: build/llama-cpp-sys-2/<hash>/out/build
    $targetRoot = Get-CargoTargetRoot
    $cleared = 0
    foreach ($profile in @("release\build", "debug\build", "x86_64-pc-windows-msvc\release\build", "x86_64-pc-windows-msvc\debug\build")) {
        $root = Join-Path $targetRoot $profile
        if (-not (Test-Path $root)) { continue }
        $unitDirs = @()
        Get-ChildItem $root -Directory -Filter "llama-cpp-sys-*" -ErrorAction SilentlyContinue |
            ForEach-Object {
                # Old layout: crate-hash directory contains out/ directly.
                if (Test-Path (Join-Path $_.FullName "out")) {
                    $unitDirs += $_
                } else {
                    # New layout: crate/hash/out
                    Get-ChildItem $_.FullName -Directory -ErrorAction SilentlyContinue |
                        ForEach-Object { $unitDirs += $_ }
                }
            }
        foreach ($unit in $unitDirs) {
            $outDir = Join-Path $unit.FullName "out"
            # Wipe all of out/ (not only out/build). A half-finished cmake
            # --target install leaves install manifests/prefix paths that make
            # the next build.rs unwrap NotFound (Win32 3) even after configure.
            if (Test-Path $outDir) {
                Write-Host "==> Clearing llama-cpp out tree: $outDir"
                Remove-Item $outDir -Recurse -Force -ErrorAction SilentlyContinue
                $cleared++
            }
        }
    }
    if ($cleared -eq 0) {
        Write-Host "==> No stale llama-cpp CMake cache under $targetRoot"
    }
}

function Find-Nvcc {
    $candidates = @(
        $env:CUDA_PATH,
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
        "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6.3"
    ) | Where-Object { $_ -and (Test-Path $_) }

    foreach ($root in $candidates) {
        $nvcc = Join-Path $root "bin\nvcc.exe"
        if (Test-Path $nvcc) { return $nvcc }
    }

    $toolkitRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $toolkitRoot) {
        $nvcc = Get-ChildItem -Path $toolkitRoot -Recurse -Filter nvcc.exe -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($nvcc) { return $nvcc.FullName }
    }
    return $null
}

# LunarG Vulkan SDK root (contains Bin\glslc.exe). Used only on the build host.
function Find-VulkanSdkRoot {
    if ($env:VULKAN_SDK -and (Test-Path (Join-Path $env:VULKAN_SDK "Bin\glslc.exe"))) {
        return $env:VULKAN_SDK
    }
    $root = "C:\VulkanSDK"
    if (-not (Test-Path $root)) { return $null }
    $latest = Get-ChildItem -Path $root -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        Where-Object { Test-Path (Join-Path $_.FullName "Bin\glslc.exe") } |
        Select-Object -First 1
    if ($latest) { return $latest.FullName }
    return $null
}

function Ensure-VulkanSdk {
    $sdk = Find-VulkanSdkRoot
    if ($sdk) {
        Write-Host "==> Vulkan SDK already installed: $sdk"
        return $sdk
    }
    Write-Host "==> Installing LunarG Vulkan SDK via Chocolatey"
    Ensure-Chocolatey
    Invoke-Choco @("install", "-y", "--no-progress", "vulkan-sdk")
    $sdk = Find-VulkanSdkRoot
    if (-not $sdk) {
        Write-Error @"
Vulkan SDK not found after install (need Bin\glslc.exe).
Install from https://vulkan.lunarg.com/ (core components), then re-run.
Default folder: C:\VulkanSDK\<version>
"@
    }
    return $sdk
}

function Import-VulkanSdkEnv {
    $sdk = Find-VulkanSdkRoot
    if (-not $sdk) {
        $sdk = Ensure-VulkanSdk
    }
    if (-not $sdk) {
        Write-Error @"
Vulkan SDK not found (need Bin\glslc.exe for win-gpu Vulkan builds).

Install from https://vulkan.lunarg.com/. Core components only is enough.
Default folder: C:\VulkanSDK\<version>
Then open a new PowerShell and re-run the build.
"@
    }
    $env:VULKAN_SDK = $sdk
    $bin = Join-Path $sdk "Bin"
    $env:PATH = "$bin;$env:PATH"
    $glslc = Join-Path $bin "glslc.exe"
    $env:Vulkan_GLSLC_EXECUTABLE = $glslc

    # Older llama.cpp/ggml Vulkan CMake does find_package(SPIRV-Headers) without
    # appending VULKAN_SDK; CMAKE_PREFIX_PATH (env) is required on Windows CI.
    $prefixes = @()
    if ($env:CMAKE_PREFIX_PATH) {
        $prefixes += @($env:CMAKE_PREFIX_PATH -split ';' | Where-Object { $_ -and $_.Trim() })
    }
    if ($prefixes -notcontains $sdk) {
        $prefixes = @($sdk) + $prefixes
    }
    $env:CMAKE_PREFIX_PATH = ($prefixes -join ';')

    $spirvDir = $null
    foreach ($candidate in @(
            (Join-Path $sdk "share\cmake\SPIRV-Headers"),
            (Join-Path $sdk "Share\cmake\SPIRV-Headers"),
            (Join-Path $sdk "cmake\SPIRV-Headers")
        )) {
        if (Test-Path (Join-Path $candidate "SPIRV-HeadersConfig.cmake")) {
            $spirvDir = $candidate
            break
        }
    }
    if (-not $spirvDir) {
        $found = Get-ChildItem -Path $sdk -Recurse -Filter "SPIRV-HeadersConfig.cmake" -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($found) {
            $spirvDir = $found.Directory.FullName
        }
    }
    if ($spirvDir) {
        [Environment]::SetEnvironmentVariable("SPIRV-Headers_DIR", $spirvDir, "Process")
        Write-Host "==> Vulkan SDK: $sdk"
        Write-Host "    glslc: $glslc"
        Write-Host "    CMAKE_PREFIX_PATH: $($env:CMAKE_PREFIX_PATH)"
        Write-Host "    SPIRV-Headers_DIR: $spirvDir"
    } else {
        Write-Host "==> Vulkan SDK: $sdk"
        Write-Host "    glslc: $glslc"
        Write-Host "    CMAKE_PREFIX_PATH: $($env:CMAKE_PREFIX_PATH)"
        Write-Warning "SPIRV-HeadersConfig.cmake not found under Vulkan SDK; ensuring a local install"
        Ensure-SpirvHeadersForCmake
    }
}

# Install Khronos SPIRV-Headers so find_package(SPIRV-Headers CONFIG) works when the
# LunarG SDK layout (or a stripped CI SDK) omits the CMake package config.
function Ensure-SpirvHeadersForCmake {
    $prefix = Join-Path ([IO.Path]::GetTempPath()) "scalattice-spirv-headers"
    $cfg = Join-Path $prefix "share\cmake\SPIRV-Headers\SPIRV-HeadersConfig.cmake"
    if (-not (Test-Path $cfg)) {
        $src = Join-Path ([IO.Path]::GetTempPath()) "SPIRV-Headers-src"
        if (Test-Path $src) { Remove-Item -Recurse -Force $src }
        if (Test-Path $prefix) { Remove-Item -Recurse -Force $prefix }
        Write-Host "==> Cloning KhronosGroup/SPIRV-Headers (cmake package for ggml-vulkan)"
        git clone --depth 1 https://github.com/KhronosGroup/SPIRV-Headers.git $src
        if ($LASTEXITCODE -ne 0) {
            Write-Error "git clone SPIRV-Headers failed with exit code $LASTEXITCODE"
        }
        $build = Join-Path $src "build"
        New-Item -ItemType Directory -Force -Path $build | Out-Null
        cmake -S $src -B $build -DCMAKE_INSTALL_PREFIX="$prefix" -DSPIRV_HEADERS_ENABLE_TESTS=OFF
        if ($LASTEXITCODE -ne 0) {
            Write-Error "cmake configure SPIRV-Headers failed with exit code $LASTEXITCODE"
        }
        cmake --build $build --target install --config Release
        if ($LASTEXITCODE -ne 0) {
            Write-Error "cmake install SPIRV-Headers failed with exit code $LASTEXITCODE"
        }
    }
    if (-not (Test-Path $cfg)) {
        Write-Error "SPIRV-HeadersConfig.cmake missing after install: $cfg"
    }
    $prefixes = @()
    if ($env:CMAKE_PREFIX_PATH) {
        $prefixes += @($env:CMAKE_PREFIX_PATH -split ';' | Where-Object { $_ -and $_.Trim() })
    }
    if ($prefixes -notcontains $prefix) {
        $prefixes = @($prefix) + $prefixes
    }
    $env:CMAKE_PREFIX_PATH = ($prefixes -join ';')
    $spirvDir = Join-Path $prefix "share\cmake\SPIRV-Headers"
    [Environment]::SetEnvironmentVariable("SPIRV-Headers_DIR", $spirvDir, "Process")
    Write-Host "    SPIRV-Headers_DIR: $spirvDir"
    Write-Host "    CMAKE_PREFIX_PATH: $($env:CMAKE_PREFIX_PATH)"
}

function Install-CudaToolkit {
    $existing = Find-Nvcc
    if ($existing) {
        Write-Host "==> CUDA already installed: $existing"
        return
    }

    Write-Host "==> Installing NVIDIA CUDA Toolkit 12.6.3 (large download, 10-20 min)"
    $cudaVersion = "12.6.3.561"
    try {
        Invoke-Choco @("install", "-y", "--no-progress", "cuda", "--version=$cudaVersion")
    } catch {
        Write-Warning "Chocolatey cuda $cudaVersion failed: $_"
        Write-Host "==> Trying latest cuda package from Chocolatey..."
        Invoke-Choco @("install", "-y", "--no-progress", "cuda")
    }

    $nvcc = Find-Nvcc
    if (-not $nvcc) {
        Write-Error @"
CUDA toolkit not found after install.

Try manually:
  choco install -y cuda --version=12.6.3.561

Or download:
  https://developer.nvidia.com/cuda-12-6-3-download-archive
"@
    }
    Write-Host "==> CUDA OK: $nvcc"
}
