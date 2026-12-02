# Sign one file for Inno Setup's SignTool hook ($f).
# Called during ISCC compile so Setup.exe, temporary self-copies, and unins???.exe
# all get Azure Artifact Signing — post-signing only the outer Setup is not enough.
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Path
)

$ErrorActionPreference = 'Stop'
$Path = $Path.Trim().Trim('"')
if (-not (Test-Path -LiteralPath $Path)) {
    Write-Error "Inno SignTool target missing: $Path"
}

. (Join-Path $PSScriptRoot 'sign-artifact-windows.ps1')
Invoke-ScalatticeArtifactSigning -Paths @($Path) -Required
