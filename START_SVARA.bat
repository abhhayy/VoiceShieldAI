@echo off
title SVARA Launcher

set "PROJECT_ROOT=C:\VoiceShieldAI"
set "VENV_PYTHON=%PROJECT_ROOT%\venv\Scripts\python.exe"

echo.
echo ========================================
echo             SVARA LAUNCHER
echo ========================================
echo.

REM Stop existing SVARA servers
echo [1/4] Stopping old servers...

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":5500" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
)

REM Check Python
echo [2/4] Checking Python...

if not exist "%VENV_PYTHON%" (
    echo ERROR: Virtual environment not found.
    echo Expected:
    echo %VENV_PYTHON%
    pause
    exit /b 1
)

REM Start backend
echo [3/4] Starting SVARA backend...
start "SVARA Backend" cmd /k "cd /d %PROJECT_ROOT%\backend && %VENV_PYTHON% main.py"

REM Give backend time to load the AI models
echo Waiting for backend to initialize...
timeout /t 15 /nobreak >nul

REM Start frontend
echo [4/4] Starting SVARA frontend...
start "SVARA Frontend" cmd /k "cd /d %PROJECT_ROOT%\frontend && %VENV_PYTHON% -m http.server 5500"

timeout /t 3 /nobreak >nul

REM Open website
echo.
echo Opening SVARA...
start "" "http://localhost:5500"

echo.
echo ========================================
echo             SVARA STARTED
echo ========================================
echo Backend:  http://localhost:8000
echo Frontend: http://localhost:5500
echo ========================================
echo.
pause