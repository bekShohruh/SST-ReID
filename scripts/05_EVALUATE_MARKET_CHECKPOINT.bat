@echo off
setlocal
cd /d "%~dp0.."
call "%~dp0_env.bat" || exit /b 1
if not defined MARKET1501_ROOT (echo ERROR: set MARKET1501_ROOT & exit /b 2)
if "%~1"=="" (echo Usage: 05_EVALUATE_MARKET_CHECKPOINT.bat CHECKPOINT_PATH MODEL_NAME & exit /b 2)
if "%~2"=="" (echo MODEL_NAME is sst_full, no_transformer, eff_avg, eff_gem & exit /b 2)
"%REID_PYTHON%" scripts\evaluate_market_checkpoint.py --dataset "%MARKET1501_ROOT%" --checkpoint "%~1" --model "%~2" --out "local_results\market_evaluation_%~2.json"
exit /b %errorlevel%
