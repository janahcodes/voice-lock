@echo off
rem Start the Voice Lock app on Windows.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto start
echo The app is not set up yet. Run setup.bat first.
pause
exit /b 1

:start
".venv\Scripts\python.exe" run.py
pause
