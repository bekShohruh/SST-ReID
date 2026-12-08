@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
for %%M in (osnet_x0_25 osnet_x0_5) do (
 echo ===== SMOKE %%M =====
 "%PYTHON_EXE%" market_reviewer_train.py --model %%M --seed 2026 --smoke --workers 0 --batch-size 16 --instances 4 || goto :bad
)
echo SMOKE PASS. This did not produce paper metrics.
pause
exit /b 0
:bad
echo SMOKE FAILED. Do not launch full training before fixing.
pause
exit /b 1
