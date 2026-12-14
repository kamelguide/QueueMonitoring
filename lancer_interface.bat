@echo off
REM Lance l interface de surveillance des files (Streamlit) dans le navigateur.
cd /d "%~dp0"
.venv\Scripts\streamlit run app\streamlit_app.py --browser.gatherUsageStats false
