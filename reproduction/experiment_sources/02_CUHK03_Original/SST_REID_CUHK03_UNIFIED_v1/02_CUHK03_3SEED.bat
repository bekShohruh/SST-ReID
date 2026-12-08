@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
for %%M in (sst_full no_transformer eff_avg) do (
  for %%S in (2026 4203 8841) do (
    echo ===============================================================
    echo CUHK03-NP DETECTED model=%%M seed=%%S
    echo ===============================================================
    "%PYTHON_EXE%" cuhk_train.py --model %%M --variant detected --seed %%S --checkpoint-every 1 --workers 2 || goto :bad
  )
)
"%PYTHON_EXE%" aggregate_cuhk.py || goto :bad
echo ALL CUHK03 RUNS FINISHED.
pause
exit /b 0
:bad
echo ERROR: Run BAT again after correcting the issue. Completed runs skip; unfinished runs resume.
pause
exit /b 1
