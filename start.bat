@echo off
rem Starts the fraud API (port 8000) and the frontend, each in its own window.
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Python environment not found. Create .venv and run: pip install -r requirements.txt
  pause
  exit /b 1
)
if not exist "models\best_model.joblib" (
  echo models\best_model.joblib not found. Build it first with: .venv\Scripts\python -m src.train
  pause
  exit /b 1
)
set missing=
if not exist "models\model_c_v2.joblib" set missing=1
if not exist "data\account_history.db" set missing=1
if defined missing echo Note: the "no balances" score is not set up. See "No-balance model" in README.md.
where npm >nul 2>nul
if errorlevel 1 (
  echo Node.js is not installed or not on PATH.
  pause
  exit /b 1
)
if not exist "frontend\node_modules" (
  echo Installing frontend packages...
  pushd frontend
  call npm install
  popd
)
netstat -ano | findstr /r /c:":8000 .*LISTENING" >nul
if not errorlevel 1 (
  echo Port 8000 is already in use. Close the other API window, then run this again.
  pause
  exit /b 1
)

start "Fraud API" cmd /k .venv\Scripts\python.exe -m uvicorn api.main:app --port 8000

echo Waiting for the API to load the model...
set tries=0
:wait
curl.exe -s -f -o nul http://127.0.0.1:8000/health
if not errorlevel 1 goto ready
set /a tries+=1
if %tries% geq 60 goto slow
ping -n 2 127.0.0.1 >nul
goto wait
:slow
echo The API has not answered yet. Check the "Fraud API" window. Starting the frontend anyway.
:ready
rem Vite refuses a second dev server for the same project, so reuse one that is already running.
curl.exe -s -m 5 http://localhost:5173 | findstr /c:"<title>Fraud Desk</title>" >nul
if not errorlevel 1 (
  echo The frontend is already running at http://localhost:5173
  if not "%BROWSER%"=="none" start "" http://localhost:5173
) else (
  start "Fraud Desk" /d "%~dp0frontend" cmd /k npm run dev -- --open
)
endlocal
