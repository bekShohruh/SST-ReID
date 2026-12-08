@echo off
setlocal
cd /d "%~dp0"
echo ==========================================================
echo  SST-ReID : Check Git, GitHub CLI, and Git identity
 echo  Read-only: this script NEVER uploads or publishes files.
echo ==========================================================
echo.
where git >nul 2>nul
if errorlevel 1 (
  echo [FAIL] git not on PATH. Close this terminal and open a NEW one.
  echo        Official installer: https://git-scm.com/downloads/win
) else (
  echo [OK] Git found
  git --version
)
echo.
where gh >nul 2>nul
if errorlevel 1 (
  echo [FAIL] GitHub CLI not on PATH. Open a NEW terminal after installing.
  echo        Official installer: https://cli.github.com/
) else (
  echo [OK] GitHub CLI found
  gh --version
  echo.
  echo Checking GitHub login status:
  gh auth status
  if errorlevel 1 echo [ACTION] Run: gh auth login
)
echo.
echo Checking Git commit author identity:
for /f "delims=" %%A in ('git config --global user.name 2^>nul') do set "GIT_AUTHOR_NAME_TEST=%%A"
for /f "delims=" %%A in ('git config --global user.email 2^>nul') do set "GIT_AUTHOR_EMAIL_TEST=%%A"
if not defined GIT_AUTHOR_NAME_TEST echo [ACTION] Configure: git config --global user.name "Your public author name"
if not defined GIT_AUTHOR_EMAIL_TEST echo [ACTION] Configure: git config --global user.email "Your GitHub verified email or no-reply address"
if defined GIT_AUTHOR_NAME_TEST echo [OK] Author name configured
if defined GIT_AUTHOR_EMAIL_TEST echo [OK] Author email configured
 echo.
echo [INFO] Source safety scans do not establish ownership or licensing rights.
echo [INFO] Obtain relevant coauthor and third-party permissions before publishing.
pause
endlocal
