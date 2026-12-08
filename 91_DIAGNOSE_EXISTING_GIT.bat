@echo off
setlocal
cd /d "%~dp0"
echo SST-ReID read-only Git history and remote inspection.
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" scripts\github_safe_publish.py --inspect
pause
