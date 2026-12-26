# =====================================================================
# GeoVision AI — One-Click Windows Setup Script
# Usage: Right-click -> Run with PowerShell  OR  .\setup_env.ps1
# =====================================================================
Write-Host "=== Setting up GeoVision AI (Project 1) ===" -ForegroundColor Cyan

# Detect Python executable
$pyCmd = if (Get-Command python -ErrorAction SilentlyContinue) { "python" }
         elseif (Get-Command py -ErrorAction SilentlyContinue) { "py" }
         else { Write-Error "Python not found. Install Python 3.9+ first."; exit 1 }

# 1. Create virtual environment
if (-not (Test-Path ".venv")) {
    Write-Host "[1/5] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    & $pyCmd -m venv .venv
} else {
    Write-Host "[1/5] Virtual environment (.venv) already exists." -ForegroundColor Green
}

# 2. Activate and upgrade pip
Write-Host "[2/5] Activating environment and upgrading pip..." -ForegroundColor Yellow
& ".\.venv\Scripts\python.exe" -m pip install --upgrade pip

# 3. Install dependencies
Write-Host "[3/5] Installing packages from requirements.txt..." -ForegroundColor Yellow
& ".\.venv\Scripts\pip.exe" install -r requirements.txt

# 4. Register Jupyter kernel
Write-Host "[4/5] Registering Jupyter kernel 'GeoVision AI (.venv)'..." -ForegroundColor Yellow
& ".\.venv\Scripts\python.exe" -m ipykernel install --user --name=geovision-env --display-name="GeoVision AI (.venv)"

# 5. Copy .env file
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[5/5] Created .env from .env.example." -ForegroundColor Green
} else {
    Write-Host "[5/5] .env already exists." -ForegroundColor Green
}

Write-Host "`nSetup complete!" -ForegroundColor Green
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Activate:  .\.venv\Scripts\Activate.ps1"
Write-Host "  2. Notebook:  jupyter notebook notebooks/01_geovision_end_to_end.ipynb"
Write-Host "  3. API Server: uvicorn app.main:app --reload --port 8000"
Write-Host "  4. Open UI:   http://localhost:8000"
