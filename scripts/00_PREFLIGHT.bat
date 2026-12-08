@echo off
setlocal
cd /d "%~dp0.."
call "%~dp0_env.bat" || exit /b 1
"%REID_PYTHON%" tests\smoke_public_release.py
if errorlevel 1 exit /b 1
if not defined MARKET1501_ROOT (echo INFO: Market-1501 path not configured) else (if not exist "%MARKET1501_ROOT%\query" echo WARNING: invalid Market-1501 path)
if not defined CUHK03_ROOT (echo INFO: CUHK03 path not configured) else (if not exist "%CUHK03_ROOT%\splits_new_detected.json" echo INFO: CUHK03 split may be nested)
exit /b 0
