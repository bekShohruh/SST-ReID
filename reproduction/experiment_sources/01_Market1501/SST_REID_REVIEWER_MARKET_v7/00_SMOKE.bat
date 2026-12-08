@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto :err

echo.
echo [1/4] Checking imports and CUDA...
"%PYTHON_EXE%" -c "import sys, torch, torchvision, PIL, numpy; print('Python:',sys.executable); print('Torch:',torch.__version__); print('Torchvision:',torchvision.__version__); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if errorlevel 1 goto :err

echo.
echo [2/4] Testing AMP-safe triplet loss in FP32 and FP16...
"%PYTHON_EXE%" "%~dp0test_amp_triplet.py"
if errorlevel 1 goto :err

echo [3/4] SST-ReID smoke test...
"%PYTHON_EXE%" "%~dp0market_reviewer_train.py" --model sst_full --seed 2026 --smoke --workers 0
if errorlevel 1 goto :err

echo.
echo [4/4] EfficientNet-B0 + GeM smoke test...
"%PYTHON_EXE%" "%~dp0market_reviewer_train.py" --model eff_gem --seed 2026 --smoke --workers 0
if errorlevel 1 goto :err

echo.
echo ============================================================
echo SMOKE TESTS PASSED
 echo ============================================================
pause
exit /b 0

:err
echo.
echo ============================================================
echo SMOKE TEST FAILED - see the error message above this line.
echo ============================================================
pause
exit /b 1
