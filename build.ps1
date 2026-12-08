# Builds the Windows release into dist\Alkkagi and zips it as dist\Alkkagi-windows.zip.
# Run from the project folder: conda run --name ht_312 powershell -File build.ps1
# Success is judged by exit codes: PyInstaller logs to stderr, which "Stop" would treat as a failure.
Set-Location $PSScriptRoot

python -m pip install --quiet "pyinstaller>=6"
if ($LASTEXITCODE -ne 0) { throw "pip install pyinstaller failed" }
python -m PyInstaller --noconfirm --clean alkkagi.spec 2>&1 | ForEach-Object { "$_" }
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

$zip = "dist\Alkkagi-windows.zip"
if (Test-Path $zip) { Remove-Item $zip }
Compress-Archive -Path "dist\Alkkagi" -DestinationPath $zip -ErrorAction Stop
Write-Host "Built $zip"
