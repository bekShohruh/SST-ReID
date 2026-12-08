@echo off
setlocal
cd /d "%~dp0"
if not defined REID_PYTHON if exist "%~dp0..\reid_env\.venv\Scripts\python.exe" set "REID_PYTHON=%~dp0..\reid_env\.venv\Scripts\python.exe"
call "%~dp0scripts\00_PREFLIGHT.bat"
if errorlevel 1 (echo PRE-FLIGHT FAILED & pause & exit /b 1)
echo Python, model shapes, retrieval metrics, and source syntax: PASS
pause
