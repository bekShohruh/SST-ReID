@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto fail
"%PYTHON_EXE%" "11_CONFIGURE_VERIFIED_MOT20.py"
if errorlevel 1 goto fail
echo.
echo Original manifest configuration verified. Running complete MOT20 protocol audit...
call "%~dp002_MOT20_MANIFEST_AUDIT.bat"
if errorlevel 1 goto fail
echo.
echo Inspect reviewer_outputs\mot20\mot20_manifest_audit.json
pause
exit /b 0
:fail
echo.
echo STOP. Inspect the error. Do not run zero-shot evaluations until protocol audit passes.
pause
exit /b 1
