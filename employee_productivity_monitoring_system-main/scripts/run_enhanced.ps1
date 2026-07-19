#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Enhanced Employee Monitoring System Runner with Logging
.DESCRIPTION
    Advanced runner with detailed logging, error handling, and performance metrics
.PARAMETER Video
    Path to input video file (default: assets/your_video.mp4)
.PARAMETER Device
    Device to use: cuda or cpu (default: cuda)
.PARAMETER Output
    Output directory for results (default: outputs/)
.PARAMETER Headless
    Run without UI window
.PARAMETER LogFile
    Log file path (default: logs/run.log)
.EXAMPLE
    .\run_enhanced.ps1 -Video assets/test.mp4 -Device cuda
    .\run_enhanced.ps1 -Headless -LogFile mylogs/session.log
#>

param(
    [string]$Video = "assets/your_video.mp4",
    [string]$Device = "cuda",
    [string]$Output = "outputs/",
    [string]$LogFile = "logs/run.log",
    [switch]$Headless = $false,
    [switch]$Verbose = $false
)

# Configuration
$SCRIPT_VERSION = "1.0.0"
$SCRIPT_NAME = "Employee Monitoring System Runner"
$PROJECT_ROOT = Get-Location

# Create logs directory if not exists
$LogDir = Split-Path -Parent $LogFile
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force >$null
}

# Initialize log file with timestamp
$Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Add-Content -Path $LogFile -Value "[$Timestamp] === $SCRIPT_NAME v$SCRIPT_VERSION ===" -ErrorAction SilentlyContinue

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    
    $Timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    $LogMessage = "[$Timestamp] [$Level] $Message"
    
    # Write to console
    switch ($Level) {
        "ERROR"   { Write-Host $Message -ForegroundColor Red }
        "WARN"    { Write-Host $Message -ForegroundColor Yellow }
        "SUCCESS" { Write-Host $Message -ForegroundColor Green }
        "DEBUG"   { if ($Verbose) { Write-Host $Message -ForegroundColor Gray } }
        default   { Write-Host $Message }
    }
    
    # Always write to log file
    Add-Content -Path $LogFile -Value $LogMessage -ErrorAction SilentlyContinue
}

function Measure-Time {
    param([scriptblock]$ScriptBlock, [string]$Description)
    
    Write-Log "Starting: $Description" "INFO"
    $StartTime = Get-Date
    
    & $ScriptBlock
    $Result = $LASTEXITCODE
    
    $Duration = (Get-Date) - $StartTime
    
    if ($Result -eq 0) {
        Write-Log "✅ Completed: $Description in $($Duration.TotalSeconds)s" "SUCCESS"
    } else {
        Write-Log "❌ Failed: $Description (exit code: $Result)" "ERROR"
    }
    
    return $Result
}

# ============================================================================
# STARTUP CHECKS
# ============================================================================

Write-Log "Starting monitoring session..." "INFO"
Write-Log "Project root: $PROJECT_ROOT" "DEBUG"

# Check project structure
if (-not (Test-Path "src/test_runner.py")) {
    Write-Log "❌ Project files not found. Run from project root directory." "ERROR"
    exit 1
}

Write-Log "✅ Project structure verified" "SUCCESS"

# Check virtual environment
if (-not (Test-Path "venv/Scripts/Activate.ps1")) {
    Write-Log "Creating virtual environment..." "WARN"
    Measure-Time {
        python -m venv venv 2>&1 | Tee-Object -FilePath $LogFile -Append
    } "Virtual environment creation"
}

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

Write-Log "Activating virtual environment..." "INFO"

try {
    & "venv/Scripts/Activate.ps1"
    Write-Log "✅ Virtual environment activated" "SUCCESS"
} catch {
    Write-Log "❌ Failed to activate venv: $_" "ERROR"
    exit 1
}

# ============================================================================
# DEPENDENCY CHECK & INSTALLATION
# ============================================================================

Write-Log "Checking Python dependencies..." "INFO"

$DepsCheck = python -c "import torch, cv2, transformers, ultralytics; print('OK')" 2>$null

if ($DepsCheck -ne "OK") {
    Write-Log "Installing missing dependencies..." "WARN"
    
    Measure-Time {
        pip install -r requirements.txt 2>&1 | Tee-Object -FilePath $LogFile -Append
    } "Dependency installation"
    
    if ($LASTEXITCODE -ne 0) {
        Write-Log "❌ Dependency installation failed" "ERROR"
        exit 1
    }
} else {
    Write-Log "✅ All dependencies available" "SUCCESS"
}

# ============================================================================
# SYSTEM DIAGNOSTICS
# ============================================================================

Write-Log "Gathering system information..." "INFO"

$SystemInfo = python -c @"
import sys
import torch
print(f'Python: {sys.version.split()[0]}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"None\"}')
"@

Write-Log $SystemInfo "DEBUG"

# ============================================================================
# INPUT VALIDATION
# ============================================================================

Write-Log "Validating input parameters..." "INFO"

# Check video file
if (-not (Test-Path $Video)) {
    Write-Log "❌ Video file not found: $Video" "ERROR"
    Write-Log "   Checked location: $(Convert-Path -Path $Video -ErrorAction SilentlyContinue)" "ERROR"
    exit 1
}

Write-Log "✅ Video file found: $Video" "SUCCESS"

# Validate device
if ($Device -notin @("cuda", "cpu")) {
    Write-Log "⚠️  Invalid device: $Device. Using 'cuda'" "WARN"
    $Device = "cuda"
}

# Create output directory
if (-not (Test-Path $Output)) {
    Write-Log "Creating output directory: $Output" "INFO"
    New-Item -ItemType Directory -Path $Output -Force >$null
}

Write-Log "✅ Output directory ready: $Output" "SUCCESS"

# ============================================================================
# RUN MONITORING
# ============================================================================

Write-Log "========================================" "INFO"
Write-Log "Configuration:" "INFO"
Write-Log "  Video: $Video" "INFO"
Write-Log "  Device: $Device" "INFO"
Write-Log "  Output: $Output" "INFO"
Write-Log "  Headless: $Headless" "INFO"
Write-Log "========================================" "INFO"

# Build command
$Cmd = "python src/test_runner.py --video '$Video' --device $Device --output $Output"
if ($Headless) { $Cmd += " --headless" }

Write-Log "Executing: $Cmd" "DEBUG"

$StartMonitoring = Get-Date
$MonitorResult = Measure-Time {
    Invoke-Expression $Cmd 2>&1 | Tee-Object -FilePath $LogFile -Append
} "Video processing"

$MonitoringDuration = (Get-Date) - $StartMonitoring

# ============================================================================
# RESULTS SUMMARY
# ============================================================================

Write-Log "========================================" "INFO"
Write-Log "Session Summary:" "INFO"
Write-Log "========================================" "INFO"

if ($MonitorResult -eq 0) {
    Write-Log "✅ Monitoring completed successfully!" "SUCCESS"
    
    # Check for output files
    Write-Log "Generated files:" "INFO"
    Get-ChildItem -Path $Output -File 2>$null | ForEach-Object {
        $Size = "{0:N2} MB" -f ($_.Length / 1MB)
        Write-Log "  📄 $($_.Name) ($Size)" "INFO"
    }
} else {
    Write-Log "❌ Monitoring failed with exit code: $MonitorResult" "ERROR"
}

Write-Log "Total duration: $([Math]::Round($MonitoringDuration.TotalMinutes, 2)) minutes" "INFO"
Write-Log "Log file: $LogFile" "INFO"
Write-Log "Start time: $(Get-Date -Date $StartMonitoring -Format 'yyyy-MM-dd HH:mm:ss')" "DEBUG"
Write-Log "End time: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" "DEBUG"

Write-Log "========================================" "INFO"

# ============================================================================
# CLEANUP & EXIT
# ============================================================================

Write-Log "Session ended" "INFO"

if ($MonitorResult -eq 0) {
    Write-Log "Press any key to exit..." "SUCCESS"
    $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown") >$null
    exit 0
} else {
    Write-Log "Press any key to exit..." "ERROR"
    $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown") >$null
    exit 1
}
