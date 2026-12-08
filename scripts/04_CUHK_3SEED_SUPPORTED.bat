@echo off
setlocal
cd /d "%~dp0.."
call "%~dp0_env.bat" || exit /b 1
if not defined CUHK03_ROOT (echo ERROR: set CUHK03_ROOT & exit /b 2)
for %%M in (eff_avg eff_gem sst_full no_transformer) do (
 for %%S in (2026 4203 8841) do (
  "%REID_PYTHON%" models\cuhk_train.py --model %%M --variant detected --seed %%S --data-root "%CUHK03_ROOT%" --epochs 120 --out-root local_results\cuhk03_np
  if errorlevel 1 exit /b 1
 )
)
