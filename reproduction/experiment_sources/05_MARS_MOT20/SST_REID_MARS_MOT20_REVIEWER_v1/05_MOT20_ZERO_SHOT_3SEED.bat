@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" mot20_transfer.py --models sst_full no_transformer eff_avg --batch-size 32
if errorlevel 1 goto err
echo.
echo ALL ZERO-SHOT EVALUATIONS COMPLETED.
pause
exit /b 0
:err
echo ZERO-SHOT EVALUATION FAILED. Check results, original manifests and checkpoints.
pause
exit /b 1
