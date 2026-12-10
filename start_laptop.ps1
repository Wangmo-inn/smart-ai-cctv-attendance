# Smart AI CCTV Attendance System - PowerShell Launcher
Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "          SMART AI CCTV ATTENDANCE MANAGEMENT SYSTEM" -ForegroundColor Yellow
Write-Host "=====================================================================" -ForegroundColor Cyan

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPy = "$scriptDir\..\Attendance-Management-system-using-face-recognition-master\Attendance-Management-system-using-face-recognition-master\.venv\Scripts\python.exe"

$pythonCmd = $null
if (Test-Path $venvPy) {
    $pythonCmd = $venvPy
} elseif (Get-Command "py" -ErrorAction SilentlyContinue) {
    $pythonCmd = "py -3.11"
} elseif (Get-Command "python" -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
} else {
    Write-Host "[ERROR] Python 3 was not detected in PATH or virtual environment." -ForegroundColor Red
    exit 1
}

Write-Host "[*] Selected Python interpreter: $pythonCmd" -ForegroundColor Green
Write-Host "[*] Launching web dashboard at: http://localhost:5000" -ForegroundColor Cyan
Write-Host "[*] Default Admin: admin / admin123" -ForegroundColor Yellow

# Launch browser in background after 2 seconds
Start-Job -ScriptBlock { Start-Sleep -Seconds 2; Start-Process "http://localhost:5000" } | Out-Null

# Start server
Set-Location "$scriptDir\app"
if ($pythonCmd -eq "py -3.11") {
    py -3.11 server.py
} else {
    & $pythonCmd server.py
}
