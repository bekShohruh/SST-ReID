@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" diagnose_cuhk.py || goto :bad
"%PYTHON_EXE%" check_cuhk.py --data-root "%CUHK03_ROOT%" --variant detected || goto :bad
echo CUHK03-NP DATASET VERIFIED. NEXT: 01_SMOKE_CUHK03.bat
pause
exit /b 0
:bad
echo CHECK FAILED. Read diagnostic output above or cuhk_diagnostic.txt.
pause
exit /b 1
