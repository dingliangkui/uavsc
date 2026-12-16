@echo off
chcp 65001 >nul
title pass_measure - self check
cd /d "%~dp0"

set PY=python
%PY% --version >nul 2>&1
if errorlevel 1 (
    set PY=py -3
    %PY% --version >nul 2>&1
)
%PY% --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.9+ and tick "Add Python to PATH".
    echo         https://www.python.org/downloads/
    pause
    exit /b 1
)

echo Running self check. No device needed.
echo.
%PY% pass_measure.py selftest
echo.
echo If every line above says [OK], the tool is fine.
echo Next: open README.md section 2 (no beam ID / no event log).
pause
