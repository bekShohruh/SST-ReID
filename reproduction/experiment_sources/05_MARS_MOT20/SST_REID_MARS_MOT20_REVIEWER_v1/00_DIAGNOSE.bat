@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" diagnose_paths.py
if errorlevel 1 goto err
echo.
echo DIAGNOSTICS COMPLETED. Audit scripts are independent.
pause
exit /b 0
:err
echo DIAGNOSTICS FAILED.
pause
exit /b 1
