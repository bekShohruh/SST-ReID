@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat"
if errorlevel 1 goto err
"%PYTHON_EXE%" mars_find.py
if errorlevel 1 goto notfound
echo MARS metadata directory located. Now run 01_MARS_METADATA_AUDIT.bat
pause
exit /b 0
:notfound
echo.
echo MARS dataset not ready. See reviewer_outputs\mars\mars_location_diagnostic.txt
pause
exit /b 2
:err
pause
exit /b 1
