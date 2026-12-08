@echo off
setlocal
cd /d "%~dp0.."
call "%~dp0_env.bat" || exit /b 1
if not defined MARKET1501_ROOT (echo ERROR: set MARKET1501_ROOT & exit /b 2)
for %%M in (eff_avg eff_gem sst_full no_transformer) do (
 for %%S in (2026 4203 8841) do (
  "%REID_PYTHON%" models\market_reviewer_train.py --model %%M --seed %%S --data-root "%MARKET1501_ROOT%" --epochs 120 --out-root local_results\market1501
  if errorlevel 1 exit /b 1
 )
)
