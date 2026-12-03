# Build the SubGen Windows executable (onedir layout) with PyInstaller.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python was not found on PATH."
}

python -m PyInstaller --version 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing PyInstaller..."
    python -m pip install pyinstaller
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install PyInstaller."
    }
}

Write-Host "Building SubGen.exe (this can take several minutes)..."
python -m PyInstaller --noconfirm --clean SubGen.spec
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed."
}

$exe = Join-Path $PSScriptRoot "dist\SubGen\SubGen.exe"
if (-not (Test-Path -LiteralPath $exe)) {
    throw "Build finished but $exe was not created."
}

$size = [math]::Round((Get-Item -LiteralPath $exe).Length / 1MB, 1)
$folder = Split-Path -LiteralPath $exe
$folderSize = [math]::Round(((Get-ChildItem -LiteralPath $folder -Recurse -File | Measure-Object Length -Sum).Sum / 1GB), 2)

Write-Host ""
Write-Host "Build complete:"
Write-Host "  Executable: $exe ($size MB)"
Write-Host "  Folder size: $folderSize GB"
Write-Host ""
Write-Host "Note: ffmpeg/ffprobe and Ollama are still installed separately."
