@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
echo Checking all TEN official iLIDS-VID splits. No model training.
"%PYTHON_EXE%" ilids_experiment.py check --out-root ilids_results || goto :bad
 echo CHECK PASSED. Next run 01_SMOKE_ILIDS.bat
pause
exit /b 0
:bad
 echo CHECK FAILED. Run 06_LOCATE_ILIDS.bat and inspect ilids_diagnostic.txt.
pause
exit /b 1
