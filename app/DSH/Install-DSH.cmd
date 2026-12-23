@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
python -B -X utf8 dsh\setup_dsh.py %*
set "NS_EXIT=%errorlevel%"
if not defined NOTESCOPE_TEST pause
exit /b %NS_EXIT%
