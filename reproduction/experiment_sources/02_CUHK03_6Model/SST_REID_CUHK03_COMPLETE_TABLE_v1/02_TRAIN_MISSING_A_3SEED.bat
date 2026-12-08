@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" prepare_models.py --data-root "%CUHK03_ROOT%" || goto :bad
for %%M in (eff_gem osnet_x0_25 osnet_x0_5) do (
  for %%S in (2026 4203 8841) do (
    echo =============================================================
    echo NEW CUHK03-NP model %%M seed %%S - 120 EPOCHS
    echo =============================================================
    "%PYTHON_EXE%" cuhk_train.py --model %%M --variant detected --seed %%S --out-root cuhk_extension_results --epochs 120 --checkpoint-every 1 --workers 2 --eval-batch 64 --data-root "%CUHK03_ROOT%" || goto :bad
  )
)
"%PYTHON_EXE%" build_paper_tables.py || goto :bad
echo.
echo ALL 9 MAIN-TABLE CUHK EXPERIMENTS COMPLETED.
pause
exit /b 0
:bad
echo.
echo RUN FAILED or INTERRUPTED. Rerun this BAT to resume from saved epochs.
pause
exit /b 1
