@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "VENV=%LOCALAPPDATA%\OuladWeek6\venv"
set "PY=python"
python -c "import sys; assert sys.version_info[:2] in [(3,12),(3,13)]" >nul 2>nul
if errorlevel 1 (
  set "PY=py -3.13"
  py -3.13 -V >nul 2>nul
  if errorlevel 1 set "PY=py -3.12"
)
%PY% -c "import sys; assert sys.version_info[:2] in [(3,12),(3,13)]" >nul 2>nul
if errorlevel 1 (
  echo Please install Python 3.12 or 3.13 first.
  pause
  exit /b 1
)
%PY% -c "from importlib.metadata import version; assert all(version(a)==b for a,b in (x.strip().split('==') for x in open('requirements.txt') if x.strip()))" >nul 2>nul
if not errorlevel 1 goto run
if exist "%VENV%\Scripts\python.exe" goto usevenv
if not exist "%VENV%\Scripts\python.exe" (
  %PY% -m venv "%VENV%"
  if errorlevel 1 goto failed
)
:usevenv
set PY="%VENV%\Scripts\python.exe"
%PY% -c "from importlib.metadata import version; assert all(version(a)==b for a,b in (x.strip().split('==') for x in open('requirements.txt') if x.strip()))" >nul 2>nul
if not errorlevel 1 goto run
%PY% -m pip install -r requirements.txt
if errorlevel 1 goto failed
:run
if /I "%~1"=="--check" goto check
echo Opening http://127.0.0.1:8501 - keep this window open.
%PY% -m streamlit run app.py --server.address=127.0.0.1 --server.headless=false --browser.serverAddress=127.0.0.1
if errorlevel 1 goto failed
exit /b 0
:check
%PY% test_project.py
exit /b %errorlevel%
:failed
echo Please check the message above and see README.md
pause
exit /b 1
