@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=py -3.11"
where py >nul 2>nul || set "PYTHON=python"
if not exist ".venv\Scripts\python.exe" (
   %PYTHON% -m venv ".venv" || (echo Failed to create Python venv & pause & exit /b 1)
)
".venv\Scripts\python.exe" -m pip install -e ".[plots]" || (echo INSTALL FAILED & pause & exit /b 1)
".venv\Scripts\python.exe" -m sstreid_research model-info || (pause & exit /b 1)
".venv\Scripts\python.exe" -m sstreid_research metrics-demo || (pause & exit /b 1)
".venv\Scripts\python.exe" -m sstreid_research compare --output "docs\figures" || (pause & exit /b 1)
echo.
echo Success. Open docs\figures\COMPARISON_REPORT.md or PNG charts.
pause
