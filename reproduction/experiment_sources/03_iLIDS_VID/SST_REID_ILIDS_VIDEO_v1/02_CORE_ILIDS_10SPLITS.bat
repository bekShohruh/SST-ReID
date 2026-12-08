@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
REM 3 models x 10 official splits x 1 seed = 30 independent runs.
REM Each run evaluates four-frame FIXED and RANDOM sampling from the SAME final checkpoint.
for %%M in (sst_full no_transformer eff_gem) do (
  for /L %%I in (0,1,9) do (
    echo =============================================================
    echo MODEL=%%M SPLIT=%%I SEED=2026
    echo =============================================================
    "%PYTHON_EXE%" ilids_experiment.py run --model %%M --split %%I --seed 2026 --out-root ilids_results || goto :bad
  )
)
"%PYTHON_EXE%" ilids_experiment.py aggregate --out-root ilids_results || goto :bad
echo CORE FINISHED. Next run 03_EXPAND_ILIDS_3SEEDS.bat for three-seed statistics.
pause
exit /b 0
:bad
 echo ERROR / INTERRUPTION. RERUN THIS BAT: completed experiments will SKIP and interrupted runs RESUME.
pause
exit /b 1
