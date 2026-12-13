@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Running install.bat first...
    call "%~dp0install.bat"
    if errorlevel 1 exit /b %errorlevel%
)

echo Starting Latency Lab on http://localhost:8080 ...
".venv\Scripts\python.exe" main.py
if errorlevel 1 (
    echo.
    echo Latency Lab exited with error code %ERRORLEVEL%.
    pause
)
