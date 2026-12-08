@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto :err
"%PYTHON_EXE%" "%~dp0profile_market_models.py"
if errorlevel 1 goto :err
echo PROFILE COMPLETE
pause
exit /b 0
:err
echo PROFILE FAILED.
pause
exit /b 1
