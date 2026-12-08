@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

for %%S in (2026 4203 8841) do (
 echo ===== matched_attnpool / %%S =====
 "%PYTHON_EXE%" -u market_reviewer_train.py --model matched_attnpool --seed %%S --data-root "%MARKET1501_ROOT%" --out-root remaining_results\matched_market\runs --workers 2
 if errorlevel 1 (echo TRAIN FAILED OR INTERRUPTED. Rerun to resume. & pause & exit /b 1)
)
pause

