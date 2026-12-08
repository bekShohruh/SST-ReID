@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto :err

for %%M in (sst_full eff_avg eff_gem) do (
  for %%S in (8841 4203 2026) do (
    echo.
    echo ============================================================
    echo RUNNING MODEL=%%M SEED=%%S
    echo ============================================================
    "%PYTHON_EXE%" "%~dp0market_reviewer_train.py" --model %%M --seed %%S
    if errorlevel 1 goto :err
  )
)
call "%~dp005_AGGREGATE.bat"
exit /b %errorlevel%

:err
echo.
echo MAIN 3-SEED RUN FAILED.
echo Check the last Python error above.
pause
exit /b 1
