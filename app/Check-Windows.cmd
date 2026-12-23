@echo off
setlocal
chcp 65001 >nul
python -B -X utf8 "%~dp0quickcheck.py" %*
set "NS_EXIT=%errorlevel%"
if not defined NOTESCOPE_TEST pause
exit /b %NS_EXIT%
