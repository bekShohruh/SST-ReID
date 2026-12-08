@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto :err
for %%M in (no_transformer no_semantic no_pe) do (
  echo.
  echo ============================================================
  echo ABLATION MODEL=%%M SEED=2026
  echo ============================================================
  "%PYTHON_EXE%" "%~dp0market_reviewer_train.py" --model %%M --seed 2026
  if errorlevel 1 goto :err
)
call "%~dp005_AGGREGATE.bat"
exit /b %errorlevel%
:err
echo ABLATION RUN FAILED.
pause
exit /b 1
