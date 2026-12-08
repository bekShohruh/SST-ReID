@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" cuhk_train.py --model sst_full --variant detected --seed 2026 --smoke --workers 2 || goto :bad
"%PYTHON_EXE%" cuhk_train.py --model no_transformer --variant detected --seed 2026 --smoke --workers 2 || goto :bad
"%PYTHON_EXE%" cuhk_train.py --model eff_avg --variant detected --seed 2026 --smoke --workers 2 || goto :bad
echo SMOKE COMPLETE.
pause
exit /b 0
:bad
echo SMOKE FAILED.
pause
exit /b 1
