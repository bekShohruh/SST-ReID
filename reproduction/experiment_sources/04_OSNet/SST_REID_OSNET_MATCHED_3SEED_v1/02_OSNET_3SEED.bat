@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
for %%M in (osnet_x0_25 osnet_x0_5) do (
 for %%S in (2026 4203 8841) do (
  echo ===== FULL 120-EPOCH OSNET %%M SEED %%S =====
  "%PYTHON_EXE%" market_reviewer_train.py --model %%M --seed %%S --out-root osnet_results --checkpoint-every 1 || goto :bad
 )
)
echo ALL SIX RUNS COMPLETE.
"%PYTHON_EXE%" osnet_aggregate.py || goto :bad
pause
exit /b 0
:bad
echo FAILED OR INTERRUPTED. Re-run this BAT to resume from the last completed epoch.
pause
exit /b 1
