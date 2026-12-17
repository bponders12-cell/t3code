@echo off
setlocal
echo Starting T3 Code on Windows...
if not exist "node_modules" (
  echo Installing dependencies...
  call npm install
  if errorlevel 1 exit /b 1
)
echo Building production bundle...
call npm run build
if errorlevel 1 exit /b 1
set NODE_ENV=production
echo Launching T3 Code at http://localhost:3000
start "" http://localhost:3000
call npm start
