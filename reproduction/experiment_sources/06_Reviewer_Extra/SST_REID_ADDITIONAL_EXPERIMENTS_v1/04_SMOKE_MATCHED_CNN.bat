@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

"%PYTHON_EXE%" -u market_reviewer_train.py --model matched_cnn --seed 2026 --data-root "%MARKET1501_ROOT%" --smoke --workers 0 || (echo SMOKE FAILED & pause & exit /b 1)
pause

