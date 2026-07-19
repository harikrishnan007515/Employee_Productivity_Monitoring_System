#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Employee Monitoring System Runner Script
.DESCRIPTION
    Simple runner for the Employee Productivity Monitoring System
.PARAMETER Video
    Path to input video file
.PARAMETER Device
    Device to use (cuda or cpu)
.PARAMETER Headless
    Run without UI window
#>

param(
    [string]$Video = "assets/your_video.mp4",
    [string]$Device = "cuda",
    [switch]$Headless = $false
)

# Check if running from correct directory
if (-not (Test-Path "src/test_runner.py")) {
    Write-Host "❌ Error: Run this script from project root directory" -ForegroundColor Red
    Write-Host "   Current location: $(Get-Location)" -ForegroundColor Yellow
    exit 1
}

# Check if virtual environment exists
if (-not (Test-Path "venv/Scripts/Activate.ps1")) {
    Write-Host "⚠️  Virtual environment not found. Creating..." -ForegroundColor Yellow
    python -m venv venv
}

# Activate virtual environment
Write-Host "📦 Activating virtual environment..." -ForegroundColor Blue
& "venv/Scripts/Activate.ps1"

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Failed to activate virtual environment" -ForegroundColor Red
    exit 1
}

Write-Host "✅ Virtual environment activated" -ForegroundColor Green

# Check if dependencies are installed
Write-Host "🔍 Checking dependencies..." -ForegroundColor Blue
python -c "import torch, cv2, transformers, ultralytics" 2>$null

if ($LASTEXITCODE -ne 0) {
    Write-Host "📥 Installing dependencies..." -ForegroundColor Yellow
    pip install -r requirements.txt --quiet
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host "❌ Failed to install dependencies" -ForegroundColor Red
        exit 1
    }
    Write-Host "✅ Dependencies installed" -ForegroundColor Green
} else {
    Write-Host "✅ All dependencies found" -ForegroundColor Green
}

# Build command
$cmd = "python src/test_runner.py --video '$Video' --device '$Device'"

if ($Headless) {
    $cmd += " --headless"
}

Write-Host ""
Write-Host "🚀 Starting monitoring..."  -ForegroundColor Cyan
Write-Host "   Video: $Video" -ForegroundColor Gray
Write-Host "   Device: $Device" -ForegroundColor Gray
Write-Host ""

# Run the monitoring
Invoke-Expression $cmd

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "✅ Monitoring complete!" -ForegroundColor Green
    Write-Host "📁 Check outputs/ folder for results" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "⚠️  Monitoring ended with code: $LASTEXITCODE" -ForegroundColor Yellow
}
