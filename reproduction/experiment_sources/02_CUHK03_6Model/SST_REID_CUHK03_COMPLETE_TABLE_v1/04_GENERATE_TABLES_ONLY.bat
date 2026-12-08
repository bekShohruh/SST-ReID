@echo off
setlocal
cd /d "%~dp0"
call "_python_env.bat" || goto :bad
"%PYTHON_EXE%" build_paper_tables.py || goto :bad
echo.
echo RESULTS TABLES GENERATED in FINAL_TABLES\
explorer "%CD%\FINAL_TABLES"
pause
exit /b 0
:bad
echo FAILED TO GENERATE TABLES.
pause
exit /b 1
