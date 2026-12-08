@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto fail
"%PYTHON_EXE%" "%~dp0mot20_find_original.py"
if errorlevel 1 goto fail
echo.
echo ORIGINAL FILE SEARCH COMPLETE.
echo Report: reviewer_outputs\mot20\mot20_manifest_location_report.txt
echo If zero pairs, please upload the report. Never recreate the old split from guesses.
pause
exit /b 0
:fail
echo FILE SEARCH FAILED. Please share the console output.
pause
exit /b 1
