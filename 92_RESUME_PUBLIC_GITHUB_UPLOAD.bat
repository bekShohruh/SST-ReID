@echo off
setlocal
cd /d "%~dp0"
echo SST-ReID supervised GitHub publication. Only proceeds with no previous commits or remotes.
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" scripts\github_safe_publish.py --publish
pause
