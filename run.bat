@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found. Running install.bat first...
    call "%~dp0install.bat"
    if errorlevel 1 exit /b %errorlevel%
)

set "USE_CONSOLE=0"
set "PASS_ARGS="

:parse_args
if "%~1"=="" goto done_args
if /i "%~1"=="--console" (
    set "USE_CONSOLE=1"
    shift
    goto parse_args
)
if /i "%~1"=="--help" set "USE_CONSOLE=1"
if /i "%~1"=="-h" set "USE_CONSOLE=1"
set "PASS_ARGS=%PASS_ARGS% %1"
shift
goto parse_args

:done_args
if not exist ".venv\Scripts\pythonw.exe" set "USE_CONSOLE=1"

if "%USE_CONSOLE%"=="1" goto run_console

start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py"%PASS_ARGS%
exit /b 0

:run_console
echo Starting Back Porch (console mode)...
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py"%PASS_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo Back Porch exited with error code %EXIT_CODE%.
    pause
)
exit /b %EXIT_CODE%
