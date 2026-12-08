@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

"%PYTHON_EXE%" -u market_perturbation.py --data-root "%MARKET1501_ROOT%" --market-results "%MARKET_RESULTS%" --seeds 2026 4203 8841 || (echo FAILED & pause & exit /b 1)
pause

