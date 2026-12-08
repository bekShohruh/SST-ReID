@echo off
setlocal
cd /d "%~dp0.."
call "%~dp0_env.bat" || exit /b 1
if not defined MARKET1501_ROOT (echo ERROR: set MARKET1501_ROOT in scripts\local_config.bat & exit /b 2)
"%REID_PYTHON%" models\market_reviewer_train.py --model sst_full --seed 2026 --data-root "%MARKET1501_ROOT%" --smoke --workers 2 --out-root local_results\market_smoke
exit /b %errorlevel%
