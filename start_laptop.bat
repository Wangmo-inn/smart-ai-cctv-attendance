
@echo off
title Smart AI CCTV Attendance System - Laptop Launcher
color 0A

:: Always use the folder where this BAT file is located
cd /d "%~dp0"

echo =====================================================================
echo          SMART AI CCTV ATTENDANCE MANAGEMENT SYSTEM
echo =====================================================================
echo.

echo [*] Checking Python runtime...

set "PYTHON_EXE="

:: 1. Check existing Attendance project virtual environment
if exist "%~dp0..\Attendance-Management-system-using-face-recognition-master\Attendance-Management-system-using-face-recognition-master\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0..\Attendance-Management-system-using-face-recognition-master\Attendance-Management-system-using-face-recognition-master\.venv\Scripts\python.exe"
    goto FOUND_PYTHON
)

:: 2. Check Python 3.11 launcher
py -3.11 --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set "PYTHON_EXE=py -3.11"
    goto FOUND_PYTHON
)

:: 3. Check default system Python
python --version >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set "PYTHON_EXE=python"
    goto FOUND_PYTHON
)

echo [ERROR] Python 3 was not detected.
echo Please install Python 3.11.
pause
exit /b 1

:FOUND_PYTHON

echo [*] Python interpreter:
echo %PYTHON_EXE%
echo.

:: Move to application directory
cd /d "%~dp0app"

if not exist "server.py" (
    echo [ERROR] app\server.py not found!
    pause
    exit /b 1
)

echo [*] Checking required Python libraries...

%PYTHON_EXE% -m pip install flask werkzeug openpyxl pandas

if errorlevel 1 (
    echo [ERROR] Dependency installation failed.
    pause
    exit /b 1
)

echo.
echo =====================================================================
echo  [SUCCESS] STARTING SMART ATTENDANCE SERVER
echo  [URL] http://localhost:5000
echo =====================================================================
echo.

:: Open browser after 2 seconds
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://localhost:5000"

:: Start Flask server
%PYTHON_EXE% server.py

echo.
echo [SERVER STOPPED OR ERROR OCCURRED]
pause
