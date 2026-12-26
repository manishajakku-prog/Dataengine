# Demo backup launcher for FSD Data Engine (Windows PowerShell)
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
$BackendDir = Join-Path $RootDir "backend"
$FrontendDir = Join-Path $RootDir "frontend"

Write-Host "Starting FSD Data Engine Backend..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$BackendDir'; py -m uvicorn app.main:app --reload --port 8000"

Write-Host "Starting FSD Data Engine Frontend..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$FrontendDir'; npm run dev"

Write-Host ""
Write-Host "FSD Data Engine URLs:" -ForegroundColor Green
Write-Host "  Frontend UI : http://localhost:5173"
Write-Host "  Backend API : http://127.0.0.1:8000"
Write-Host "  Swagger Docs: http://127.0.0.1:8000/docs"
Write-Host ""
Write-Host "If the live Gemini API hits quota limits, inspect saved artifacts:" -ForegroundColor Yellow
Write-Host "  - data/demo_agent_trace.json"
Write-Host "  - data/demo_autolabel_result.json"
Write-Host "  - backend/eval/results.md"
Write-Host "  - backend/eval/fog_check.png"
Write-Host "  - backend/eval/qa_pr_curve.png"
