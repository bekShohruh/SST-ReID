@echo off
setlocal
cd /d "%~dp0.."
call "%~dp0_env.bat" || exit /b 1
if not defined CUHK03_ROOT (echo ERROR: set CUHK03_ROOT & exit /b 2)
"%REID_PYTHON%" models\cuhk_train.py --model sst_full --variant detected --seed 2026 --data-root "%CUHK03_ROOT%" --smoke --workers 2 --smoke-batches 2
exit /b %errorlevel%
