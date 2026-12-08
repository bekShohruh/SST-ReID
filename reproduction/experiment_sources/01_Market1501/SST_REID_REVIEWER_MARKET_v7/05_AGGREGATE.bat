@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto :err
"%PYTHON_EXE%" "%~dp0aggregate_market_results.py"
if errorlevel 1 goto :err
exit /b 0
:err
exit /b 1
