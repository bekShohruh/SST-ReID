@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto :err
for %%M in (grid_4x2 grid_8x2) do (
  echo.
  echo ============================================================
  echo GRID MODEL=%%M SEED=2026
  echo ============================================================
  "%PYTHON_EXE%" "%~dp0market_reviewer_train.py" --model %%M --seed 2026
  if errorlevel 1 goto :err
)
call "%~dp005_AGGREGATE.bat"
exit /b %errorlevel%
:err
echo GRID RUN FAILED.
pause
exit /b 1
