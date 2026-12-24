@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
python -B -X utf8 chart_check.py
set result=%errorlevel%
echo.
pause
exit /b %result%
