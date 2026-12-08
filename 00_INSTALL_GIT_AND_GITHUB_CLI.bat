@echo off
setlocal
cd /d "%~dp0"
echo ==========================================================
echo  SST-ReID : Install Git and GitHub CLI on Windows
 echo  This script ONLY installs development tools.
echo  It does NOT create, commit, upload, or publish a repo.
echo ==========================================================
echo.
where winget >nul 2>nul
if errorlevel 1 (
  echo ERROR: Windows Package Manager winget was not found.
  echo Install Git from: https://git-scm.com/downloads/win
  echo Install GitHub CLI from: https://cli.github.com/
  echo Then open a NEW Command Prompt and run 00_CHECK_GIT_SETUP.bat
  pause
  exit /b 1
)
echo [1/2] Installing Git for Windows, if necessary...
winget install --id Git.Git --exact --source winget --accept-source-agreements --accept-package-agreements
if errorlevel 1 (
  echo.
  echo WARNING: Git installation returned an error.
  echo It may be installed already. Check its status after opening a new terminal.
)
echo.
echo [2/2] Installing GitHub CLI, if necessary...
winget install --id GitHub.cli --exact --source winget --accept-source-agreements --accept-package-agreements
if errorlevel 1 (
  echo.
  echo WARNING: GitHub CLI installation returned an error.
  echo It may be installed already. Check its status after opening a new terminal.
)
echo.
echo ==========================================================
echo  NEXT STEP: CLOSE THIS WINDOW and open a NEW terminal.
echo  Then run: 00_CHECK_GIT_SETUP.bat
 echo  If both tools work, sign in by running: gh auth login
 echo  Do NOT run the publish script until rights review is complete.
echo ==========================================================
pause
endlocal
