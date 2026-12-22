@echo off
rem One-time setup for Windows. Double-click this file, or run it in a terminal.
cd /d "%~dp0"
set "PY311=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if exist "%PY311%" goto use_py311
where py >nul 2>nul
if %errorlevel%==0 goto use_launcher
goto use_path

:use_py311
"%PY311%" scripts\bootstrap.py %*
goto done

:use_launcher
py -3 scripts\bootstrap.py %*
goto done

:use_path
python scripts\bootstrap.py %*

:done
echo.
pause
