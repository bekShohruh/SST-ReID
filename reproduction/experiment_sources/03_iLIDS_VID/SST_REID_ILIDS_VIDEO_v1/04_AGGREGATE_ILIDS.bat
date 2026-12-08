@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" ilids_experiment.py aggregate --out-root ilids_results || goto :bad
"%PYTHON_EXE%" plot_ilids.py || echo Optional figure plotting failed; CSV tables are available.
echo Results written into ilids_results.
pause
exit /b 0
:bad
 echo AGGREGATION ERROR.
pause
exit /b 1
