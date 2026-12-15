@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=%STREETMIND_PYTHON%"
if not defined PYTHON_EXE if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "C:\Users\mnour\anaconda3\python.exe" set "PYTHON_EXE=C:\Users\mnour\anaconda3\python.exe"
if not defined PYTHON_EXE set "PYTHON_EXE=python"

if "%STREETMIND_HOST%"=="" set "STREETMIND_HOST=127.0.0.1"
if "%STREETMIND_PORT%"=="" set "STREETMIND_PORT=8000"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

echo Using Python: %PYTHON_EXE%
echo Starting StreetMind backend on http://%STREETMIND_HOST%:%STREETMIND_PORT%
"%PYTHON_EXE%" -m uvicorn backend.main:app --host "%STREETMIND_HOST%" --port "%STREETMIND_PORT%" --reload --reload-dir backend
endlocal
