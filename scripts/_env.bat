@echo off
if exist "%~dp0local_config.bat" call "%~dp0local_config.bat"
if not defined REID_PYTHON set "REID_PYTHON=python"
"%REID_PYTHON%" --version
if errorlevel 1 (echo ERROR: configure scripts\local_config.bat & exit /b 1)
exit /b 0
