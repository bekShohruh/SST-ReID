@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
REM Recomputes FIXED/RANDOM four-frame evaluation from a completed checkpoint.
REM Does not rerun training. Edit model/split/seed here if needed.
"%PYTHON_EXE%" ilids_experiment.py run --model sst_full --split 0 --seed 2026 --re-evaluate --out-root ilids_results || goto :bad
"%PYTHON_EXE%" ilids_experiment.py aggregate --out-root ilids_results
pause
exit /b 0
:bad
 echo Evaluation failed; verify saved checkpoint exists.
pause
exit /b 1
