@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
for %%M in (eff_gem osnet_x0_25 osnet_x0_5 mobilenet_v2 shufflenet_v2_x1_0) do (
  echo =============================================================
  echo SMOKE ONLY - CUHK03 model %%M
  echo =============================================================
  "%PYTHON_EXE%" cuhk_train.py --model %%M --variant detected --seed 2026 --smoke --smoke-batches 2 --data-root "%CUHK03_ROOT%" --workers 2 --eval-batch 64 || goto :bad
)
echo.
echo ALL 5 SMOKE TESTS PASSED. No paper metrics were produced.
pause
exit /b 0
:bad
echo.
echo SMOKE FAILED. Do not launch full training yet.
pause
exit /b 1
