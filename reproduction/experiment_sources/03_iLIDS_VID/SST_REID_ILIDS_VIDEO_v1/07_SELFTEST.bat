@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" selftest.py || goto :bad
 echo SELFTEST PASSED
pause
exit /b 0
:bad
 echo SELFTEST FAILED
pause
exit /b 1
