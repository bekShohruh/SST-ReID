@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" aggregate_cuhk.py || goto :bad
pause
exit /b 0
:bad
pause
exit /b 1
