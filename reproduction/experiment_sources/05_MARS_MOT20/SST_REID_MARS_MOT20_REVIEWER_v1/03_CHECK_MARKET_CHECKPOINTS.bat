@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" mot20_transfer.py --check-only
if errorlevel 1 goto err
echo.
echo ALL MARKET CHECKPOINTS VERIFIED.
pause
exit /b 0
:err
echo CHECKPOINT AUDIT FAILED. Check MARKET_RESULTS_ROOT and original files.
pause
exit /b 1
