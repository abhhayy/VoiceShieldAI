@echo off
REM SVARA launcher – starts backend and frontend

set PROJECT_ROOT=C:\VoiceShieldAI
set VENV_PYTHON=%PROJECT_ROOT%\venv\Scripts\python.exe

REM -------------------------------------------------
REM Stop any existing SVARA servers on ports 8000 and 5500
REM -------------------------------------------------
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000"') do (
    taskkill /F /PID %%a >nul 2>&1
)
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5500"') do (
    taskkill /F /PID %%a >nul 2>&1
)

REM -------------------------------------------------
REM Start backend
REM -------------------------------------------------
start "SVARA Backend" cmd /c "%PROJECT_ROOT%\venv\Scripts\python.exe" "%PROJECT_ROOT%\backend\main.py"

REM give backend a moment to start
timeout /t 8 >nul

REM -------------------------------------------------
REM Start frontend static server
REM -------------------------------------------------
start "SVARA Frontend" cmd /c "cd /d %PROJECT_ROOT%\frontend && %VENV_PYTHON% -m http.server 5500"

REM give frontend a moment
timeout /t 3 >nul

REM open browser
start "" "http://localhost:5500"

echo SVARA started. Backend on http://localhost:8000  Frontend on http://localhost:5500
pause