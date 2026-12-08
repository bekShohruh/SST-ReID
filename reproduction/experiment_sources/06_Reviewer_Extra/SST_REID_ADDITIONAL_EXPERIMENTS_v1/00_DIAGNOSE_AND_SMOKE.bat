@echo off
setlocal
cd /d "%~dp0"
call "%~dp0_python_env.bat" || (pause & exit /b 1)
call "%~dp0CONFIG_LOCAL.bat"

"%PYTHON_EXE%" -u test_environment.py || (echo DIAGNOSE FAILED & pause & exit /b 1)
echo ENVIRONMENT OK.
pause

