@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" mot20_transfer.py --smoke --models sst_full --batch-size 4
if errorlevel 1 goto err
echo.
echo SMOKE FINISHED. This did NOT generate paper metrics.
pause
exit /b 0
:err
echo SMOKE FAILED. Check manifest audit and checkpoint audit first.
pause
exit /b 1
