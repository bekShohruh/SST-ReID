@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" prepare_models.py --data-root "%CUHK03_ROOT%" --prepare-osnet || goto :bad
for %%M in (eff_gem osnet_x0_25 osnet_x0_5 mobilenet_v2 shufflenet_v2_x1_0) do (
  for %%S in (2026 4203 8841) do (
    echo =============================================================
    echo CUHK03-NP model %%M seed %%S - 120 EPOCHS
    echo =============================================================
    "%PYTHON_EXE%" cuhk_train.py --model %%M --variant detected --seed %%S --out-root cuhk_extension_results --epochs 120 --checkpoint-every 1 --workers 2 --eval-batch 64 --data-root "%CUHK03_ROOT%" || goto :bad
  )
)
"%PYTHON_EXE%" build_paper_tables.py --require-all || goto :bad
echo.
echo ALL 15 CUHK03 TRAINING RUNS COMPLETE AND PAPER TABLES GENERATED.
explorer "%CD%\FINAL_TABLES"
pause
exit /b 0
:bad
echo.
echo STOPPED; rerun 05_RUN_ALL_15_EXPERIMENTS.bat after resolving the issue.
echo COMPLETED RUNS ARE SKIPPED; INCOMPLETE ONES RESUME AT LAST SAVED EPOCH.
pause
exit /b 1
