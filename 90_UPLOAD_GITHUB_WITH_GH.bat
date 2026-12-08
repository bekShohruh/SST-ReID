@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
echo THIS WILL CREATE A PUBLIC GITHUB REPOSITORY after your confirmation.
echo Verify coauthor ownership, licenses, third-party sources, and sensitive content FIRST.
if not exist "NOTICE.md" (echo NOTICE missing & pause & exit /b 1)
if not exist "LICENSE" (echo HOLD: LICENSE file is required before public upload. & pause & exit /b 1)
if exist "scripts\local_config.bat" (echo HOLD: remove scripts\local_config.bat from this release folder before publication. & pause & exit /b 1)
where git >nul 2>nul || (echo Git is not installed. Install Git for Windows. & pause & exit /b 1)
where gh >nul 2>nul || (echo GitHub CLI not found. Install from https://cli.github.com/ & pause & exit /b 1)
gh auth status || (echo Run: gh auth login & pause & exit /b 1)
if exist .git\ (echo HOLD: Git repository already initialized; use git status/push manually to avoid overwriting remotes. & pause & exit /b 1)
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
"%PY%" scripts\check_public_release.py || (echo PUBLIC SCAN FAILED & pause & exit /b 1)
echo.
echo IMPORTANT: CLI repo name will be SST-ReID and visibility PUBLIC.
set /p OK="Type PUBLISH to approve GitHub publication: "
if /I not "!OK!"=="PUBLISH" (echo Cancelled. & exit /b 0)
git init -b main || (pause & exit /b 1)
git add -A || (pause & exit /b 1)
git status --short
set /p LAST="Type CONFIRM to commit and publish these files: "
if /I not "!LAST!"=="CONFIRM" (echo Cancelled. & exit /b 0)
git commit -m "Initial public SST-ReID research release" || (pause & exit /b 1)
gh repo create SST-ReID --public --source . --remote origin --push || (echo GitHub upload failed; inspect 'gh auth status' and 'git remote -v'. & pause & exit /b 1)
gh repo view --web
pause
