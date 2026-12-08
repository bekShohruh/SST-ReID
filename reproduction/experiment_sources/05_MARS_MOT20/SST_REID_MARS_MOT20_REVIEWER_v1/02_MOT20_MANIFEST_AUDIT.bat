@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" mot20_manifest.py
if errorlevel 1 goto err
echo.
echo MOT20 MANIFEST AUDIT COMPLETED. See reviewer_outputs\mot20\
pause
exit /b 0
:err
echo MOT20 MANIFEST AUDIT FAILED. See README: original query/gallery manifests required.
pause
exit /b 1
