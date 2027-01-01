@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
set PY=python
where py >nul 2>nul
if not errorlevel 1 set PY=py -3
%PY% --version >nul 2>nul
if errorlevel 1 goto nopython
if exist .venv\Scripts\python.exe goto packages
echo Preparing the app. This happens only once.
%PY% -m venv .venv
if errorlevel 1 goto failed
:packages
if exist .venv\ready goto keys
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo ok>.venv\ready
:keys
if "%~1"=="--demo" goto go
if exist .env goto go
copy .env.example .env >nul
echo Paste your keys in Notepad, save, and close it to continue.
start /wait notepad .env
:go
.venv\Scripts\python.exe app.py %*
pause
exit /b
:nopython
echo Python is not installed.
echo Get it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
pause
exit /b 1
:failed
echo Setup failed. Check your internet connection and run this file again.
pause
exit /b 1
