@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
echo One-epoch smoke ONLY. No official test results saved.
"%PYTHON_EXE%" ilids_experiment.py run --model sst_full --split 0 --seed 2026 --epochs 1 --smoke --out-root ilids_results --workers 2 || goto :bad
echo SMOKE PASSED. Next run 02_CORE_ILIDS_10SPLITS.bat
pause
exit /b 0
:bad
 echo SMOKE FAILED. Send the full console log.
pause
exit /b 1
