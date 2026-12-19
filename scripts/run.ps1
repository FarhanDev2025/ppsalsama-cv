param([string]$Python = "py")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.11–3.13 diperlukan; gunakan -Python dengan path python.exe." }
}
& ".\.venv\Scripts\python.exe" -m pip install -e ".[test]"
if ($LASTEXITCODE -ne 0) { throw "Instalasi dependency gagal" }
& ".\.venv\Scripts\python.exe" -m uvicorn cv_lab.api:app --host 127.0.0.1 --port 8765

