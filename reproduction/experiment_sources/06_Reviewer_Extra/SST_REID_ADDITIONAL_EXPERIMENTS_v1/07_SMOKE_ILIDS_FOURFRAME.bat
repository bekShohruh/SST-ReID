@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

"%PYTHON_EXE%" -u ilids_fourframe_train.py run --train-policy fixed_four --model sst_full --seed 2026 --split 0 --smoke --batch-size 8 --instances 2 --workers 0 --data-root "%ILIDS_ROOT%" --out-root remaining_results\ilids_fourframe\smoke || (pause & exit /b 1)
"%PYTHON_EXE%" -u ilids_fourframe_train.py run --train-policy random_four --model sst_full --seed 2026 --split 0 --smoke --batch-size 8 --instances 2 --workers 0 --data-root "%ILIDS_ROOT%" --out-root remaining_results\ilids_fourframe\smoke || (pause & exit /b 1)
pause

