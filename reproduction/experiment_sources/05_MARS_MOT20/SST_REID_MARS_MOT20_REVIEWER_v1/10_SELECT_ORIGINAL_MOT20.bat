@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto fail
"%PYTHON_EXE%" "%~dp0mot20_find_original.py" --select
if errorlevel 1 goto fail
echo.
echo Run 02_MOT20_MANIFEST_AUDIT.bat and check errors before inference.
pause
exit /b 0
:fail
echo No original manifest selected, or selection failed.
pause
exit /b 1
