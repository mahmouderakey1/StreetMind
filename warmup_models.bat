@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=%STREETMIND_PYTHON%"
if not defined PYTHON_EXE if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "C:\Users\mnour\anaconda3\python.exe" set "PYTHON_EXE=C:\Users\mnour\anaconda3\python.exe"
if not defined PYTHON_EXE set "PYTHON_EXE=python"

echo Using Python: %PYTHON_EXE%
"%PYTHON_EXE%" warmup_models.py %*
endlocal
