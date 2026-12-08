@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

for %%S in (0 1 2 3 4 5 6 7 8 9) do (
 for %%P in (fixed random) do (
  echo ===== iLIDS %%P four-frame split %%S seed2026 =====
  "%PYTHON_EXE%" -u ilids_fourframe_train.py run --train-policy %%P_four --model sst_full --seed 2026 --split %%S --batch-size 8 --instances 2 --workers 2 --random-repeats 0 --data-root "%ILIDS_ROOT%" --out-root remaining_results\ilids_fourframe\%%P
  if errorlevel 1 (echo RUN FAILED OR INTERRUPTED; rerun to resume. & pause & exit /b 1)
 )
)
call "%~dp009_AGGREGATE_FOURFRAME.bat"

