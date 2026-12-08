@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
"%PYTHON_EXE%" -u finalize_results.py --input-root inputs --out-root final_outputs
if errorlevel 1 (echo FAILED. See traceback. & pause & exit /b 1)
echo Final journal tables, figures, and consolidated evidence: %~dp0final_outputs
pause
