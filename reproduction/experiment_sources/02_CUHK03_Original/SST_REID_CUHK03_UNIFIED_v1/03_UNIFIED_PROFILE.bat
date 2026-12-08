@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" unified_profile.py --warmup 100 --iterations 300 --trials 5 || goto :bad
echo UNIFIED PROFILE COMPLETE.
pause
exit /b 0
:bad
echo PROFILE FAILED. OSNet downloads/cache or thop may need attention.
pause
exit /b 1
