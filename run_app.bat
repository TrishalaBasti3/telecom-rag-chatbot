@echo off
REM Launch the NovaCell Telecom Care Assistant (Streamlit) with the exact
REM Python interpreter that has the project's packages installed.
REM Double-click this file, or run it from a terminal.

set "PY=C:\Users\TRISHA\AppData\Local\Python\pythoncore-3.14-64\python.exe"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

cd /d "%~dp0"
"%PY%" -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
