# Copy packaged sources into a Windows project, backing up changed files first.
# This script never starts robot or network programs and does not delete files.
[CmdletBinding()]
param([string]$ProjectRoot = 'C:\BR1')
$ErrorActionPreference = 'Stop'
$Source = [IO.Path]::GetFullPath($PSScriptRoot).TrimEnd('\')
$Target = [IO.Path]::GetFullPath($ProjectRoot).TrimEnd('\')
if ($Source -ieq $Target -or $Target.StartsWith($Source + '\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Run this script from the separately extracted update archive.'
}
if ($Target -eq [IO.Path]::GetPathRoot($Target).TrimEnd('\')) {
    throw 'Choose a project folder, not the root of a drive.'
}
if ($Source.StartsWith($Target + '\',[StringComparison]::OrdinalIgnoreCase)) {
    throw 'Extract this update outside the target project.'
}
$parent = Split-Path -Parent $Target
$leaf = Split-Path -Leaf $Target
$stamp = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + ([Guid]::NewGuid().ToString('N').Substring(0,8))
$backup = Join-Path $parent ($leaf + '_source_backup_' + $stamp)
$excluded = @('.git','.venv','runs','__pycache__')
$changes = @()
foreach ($file in Get-ChildItem -LiteralPath $Source -File -Recurse -Force) {
    $rel = $file.FullName.Substring($Source.Length + 1)
    if (@($rel.Split('\') | Where-Object { $_ -in $excluded }).Count -gt 0) { continue }
    if ($file.Extension -eq '.pyc') { continue }
    $dst = Join-Path $Target $rel
    if (Test-Path -LiteralPath $dst -PathType Container) { throw "Expected file but found directory: $dst" }
    $exists = Test-Path -LiteralPath $dst -PathType Leaf
    if ($exists -and ((Get-FileHash -LiteralPath $file.FullName).Hash -eq (Get-FileHash -LiteralPath $dst).Hash)) { continue }
    $changes += [pscustomobject]@{Source=$file.FullName; Destination=$dst; Relative=$rel; Existing=$exists}
}
# Back up ALL changed destination files before modifying any of them.
foreach ($item in $changes) {
    if ($item.Existing) {
        $dst = Join-Path $backup $item.Relative
        New-Item -ItemType Directory -Path (Split-Path -Parent $dst) -Force | Out-Null
        Copy-Item -LiteralPath $item.Destination -Destination $dst -Force
    }
}
foreach ($item in $changes) {
    New-Item -ItemType Directory -Path (Split-Path -Parent $item.Destination) -Force | Out-Null
    Copy-Item -LiteralPath $item.Source -Destination $item.Destination -Force
    if ((Get-FileHash -LiteralPath $item.Source).Hash -ne (Get-FileHash -LiteralPath $item.Destination).Hash) {
        throw "File verification failed: $($item.Destination)"
    }
    Write-Host "Updated: $($item.Relative)"
}
Write-Host "Project: $Target"
Write-Host "Verified files updated: $($changes.Count)"
if (Test-Path -LiteralPath $backup) { Write-Host "Previous files backup: $backup" }
Write-Host 'Existing .git, .venv, runs and other unlisted files were not deleted.'
