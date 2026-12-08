@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" osnet_profile.py || goto :bad
pause
exit /b 0
:bad
echo PROFILING FAILED.
pause
exit /b 1
