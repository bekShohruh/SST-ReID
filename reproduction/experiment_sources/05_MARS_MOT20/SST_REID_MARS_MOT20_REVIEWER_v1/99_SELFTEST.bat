@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" selftest.py
if errorlevel 1 goto err
echo.
echo SELFTEST PASSED.
pause
exit /b 0
:err
echo SELFTEST FAILED.
pause
exit /b 1
