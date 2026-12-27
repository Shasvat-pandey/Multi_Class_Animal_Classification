# One-click launcher for the Multi-Class Animal Classification web app (Windows PowerShell)
# Usage: .\start.ps1

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

$Uvicorn = Join-Path $Root ".venv\Scripts\uvicorn.exe"
$FrontendDir = Join-Path $Root "frontend"

if (-not (Test-Path $Uvicorn)) {
    Write-Host "ERROR: Virtual environment not found at .venv\" -ForegroundColor Red
    Write-Host "Run: python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
    Write-Host "Installing frontend dependencies (npm install)..." -ForegroundColor Cyan
    Push-Location $FrontendDir
    npm install
    Pop-Location
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$Backend = Start-Process -FilePath $Uvicorn `
    -ArgumentList "backend.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory $Root `
    -PassThru

Write-Host "Starting React + Vite frontend on http://127.0.0.1:5173 ..." -ForegroundColor Green
$Frontend = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173" `
    -WorkingDirectory $FrontendDir `
    -PassThru

Start-Sleep -Seconds 3
Start-Process "http://127.0.0.1:5173"

Write-Host ""
Write-Host "Both servers are running!" -ForegroundColor Cyan
Write-Host "  Frontend: http://127.0.0.1:5173"
Write-Host "  Backend:  http://127.0.0.1:8000/docs"
Write-Host "Press Ctrl+C (or Enter) to stop both servers..." -ForegroundColor Yellow

try {
    Read-Host | Out-Null
} finally {
    Write-Host "Stopping servers..." -ForegroundColor Cyan
    if ($Backend -and -not $Backend.HasExited) { Stop-Process -Id $Backend.Id -Force -ErrorAction SilentlyContinue }
    if ($Frontend -and -not $Frontend.HasExited) { Stop-Process -Id $Frontend.Id -Force -ErrorAction SilentlyContinue }
    Write-Host "Stopped." -ForegroundColor Green
}
