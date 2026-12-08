@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
REM Adds 2 more seeds for every model and official split: 60 additional independent runs.
for %%M in (sst_full no_transformer eff_gem) do (
  for /L %%I in (0,1,9) do (
    for %%S in (4203 8841) do (
      echo ===========================================================
      echo MODEL=%%M SPLIT=%%I SEED=%%S
      echo ===========================================================
      "%PYTHON_EXE%" ilids_experiment.py run --model %%M --split %%I --seed %%S --out-root ilids_results || goto :bad
    )
  )
)
"%PYTHON_EXE%" ilids_experiment.py aggregate --out-root ilids_results || goto :bad
echo ALL I-LIDS EXPERIMENTS COMPLETED. Upload requested CSV files.
pause
exit /b 0
:bad
 echo ERROR / INTERRUPTION. RERUN THIS BAT: completed runs SKIP and interrupted runs RESUME.
pause
exit /b 1
