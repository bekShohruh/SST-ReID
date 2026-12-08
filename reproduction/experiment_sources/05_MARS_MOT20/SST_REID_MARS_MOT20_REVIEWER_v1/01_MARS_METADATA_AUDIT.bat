@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" mars_audit.py
if errorlevel 1 goto err
echo.
echo MARS AUDIT COMPLETED. See reviewer_outputs\mars\
pause
exit /b 0
:err
echo MARS AUDIT FAILED. Check MARS_ROOT and required metadata.
pause
exit /b 1
