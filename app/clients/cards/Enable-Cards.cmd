@echo off
setlocal
chcp 65001 >nul
python -B -X utf8 "%~dp0enable_cards.py" --enable --prompt-deps
set "result=%ERRORLEVEL%"
if not defined NOTESCOPE_TEST pause
exit /b %result%
