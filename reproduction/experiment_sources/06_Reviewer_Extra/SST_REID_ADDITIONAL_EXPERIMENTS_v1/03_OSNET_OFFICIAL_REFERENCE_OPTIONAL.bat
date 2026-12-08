@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

"%PYTHON_EXE%" -u osnet_official_reference_eval.py --data-root "%MARKET1501_ROOT%" --checkpoint-dir "%OSNET_REFERENCE_CHECKPOINTS%" || (echo OFFICIAL REFERENCE NOT RUN & pause & exit /b 1)
pause

