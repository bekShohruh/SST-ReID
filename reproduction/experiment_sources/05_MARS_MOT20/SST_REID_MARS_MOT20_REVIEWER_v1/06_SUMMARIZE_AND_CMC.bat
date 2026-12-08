@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" aggregate_transfer.py
if errorlevel 1 goto err
echo.
echo AGGREGATE READY: reviewer_outputs\mot20\mot20_aggregate.csv
pause
exit /b 0
:err
echo AGGREGATION FAILED. Requires all 3 seeds per selected model.
pause
exit /b 1
