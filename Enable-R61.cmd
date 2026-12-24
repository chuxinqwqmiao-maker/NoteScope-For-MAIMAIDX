@echo off
setlocal
chcp 65001 >nul
python -I -B -X utf8 "%~dp0manage_models.py" enable-r61
set "RESULT=%errorlevel%"
if not defined NOTESCOPE_TEST pause
exit /b %RESULT%
