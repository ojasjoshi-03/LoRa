$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not (Test-Path -LiteralPath 'dist/index.html')) {
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Dashboard build failed.' }
    }
    $python = if (Test-Path -LiteralPath '.venv/Scripts/python.exe') { '.venv/Scripts/python.exe' } else { 'python' }
    & $python -B -m uvicorn api.main:app --host 127.0.0.1 --port 8765
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
