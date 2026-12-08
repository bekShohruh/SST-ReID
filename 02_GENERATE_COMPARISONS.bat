@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" -m sstreid_research compare --output "docs\figures"
if errorlevel 1 (echo FAILED. Run 01_INSTALL_AND_DEMO.bat first. & pause & exit /b 1)
echo Charts and CSV tables are in docs\figures\
pause
