@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

"%PYTHON_EXE%" -u ilids_fourframe_train.py aggregate --out-root remaining_results\ilids_fourframe\fixed
"%PYTHON_EXE%" -u ilids_fourframe_train.py aggregate --out-root remaining_results\ilids_fourframe\random
"%PYTHON_EXE%" -u fourframe_compare.py --root remaining_results\ilids_fourframe || (echo AGGREGATE FAILED & pause & exit /b 1)
pause

