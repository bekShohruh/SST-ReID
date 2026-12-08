@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" prepare_models.py --data-root "%CUHK03_ROOT%" --prepare-osnet || goto :bad
echo.
echo PREFLIGHT PASS. Now run 01_SMOKE_ALL_NEW.bat
pause
exit /b 0
:bad
echo.
echo PREFLIGHT FAILED. Check split, pretrained OSNet source and ImageNet weights.
pause
exit /b 1
