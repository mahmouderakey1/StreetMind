@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=%STREETMIND_PYTHON%"
if not defined PYTHON_EXE if exist ".venv\Scripts\python.exe" set "PYTHON_EXE=.venv\Scripts\python.exe"
if not defined PYTHON_EXE if exist "C:\Users\mnour\anaconda3\python.exe" set "PYTHON_EXE=C:\Users\mnour\anaconda3\python.exe"
if not defined PYTHON_EXE set "PYTHON_EXE=python"

echo Using Python: %PYTHON_EXE%
echo Starting StreetMind frontend on http://127.0.0.1:8501
echo Backend URL is read from .env (STREETMIND_API_URL), default http://127.0.0.1:8000
"%PYTHON_EXE%" -m streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
endlocal
