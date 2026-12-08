@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" scripts\check_public_release.py
if errorlevel 1 (echo PUBLICATION HOLD - fix all issues & pause & exit /b 1)
echo Scan passed. Coauthor rights and license still need separate authorization.
pause
