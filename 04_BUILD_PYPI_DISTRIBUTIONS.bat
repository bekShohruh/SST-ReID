@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" -m pip install build twine || (pause & exit /b 1)
"%PY%" -m build || (pause & exit /b 1)
"%PY%" -m twine check dist\* || (pause & exit /b 1)
echo Distribution built and metadata checked. NOT uploaded to PyPI.
pause
