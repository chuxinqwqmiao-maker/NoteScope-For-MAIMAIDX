@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
python -B -I -X utf8 "%~dp0check.py"
set "result=%errorlevel%"
popd
pause
exit /b %result%
