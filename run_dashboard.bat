@echo off
title Construction Safety Monitor
cd /d "%~dp0"

where python >nul 2>nul || (echo [ERROR] Python 3.11 was not found on PATH. & pause & exit /b 1)

REM No NVIDIA driver -> install the CPU build of PyTorch (much smaller download)
set REQ=requirements.txt
where nvidia-smi >nul 2>nul || set REQ=requirements-cpu.txt

python -c "import fastapi, ultralytics, torch, torchvision, cv2, reportlab, truststore, multipart" 2>nul
if errorlevel 1 (
  echo Installing missing Python packages from %REQ% ^(first run only, needs internet^)...
  python -m pip install -r %REQ% || (echo [ERROR] Package install failed. & pause & exit /b 1)
)

if not exist models\ppe_yolo11s.pt if not exist experiments\yolo\ppe_yolo11s\weights\last.pt (
  echo [ERROR] No trained PPE detector found. Run train_all.bat first.
  pause & exit /b 1
)

echo.
echo   Construction Safety Monitor
echo   Dashboard: http://127.0.0.1:8000   (opens automatically)
echo   Close this window or press Ctrl+C to stop.
echo   Tip: set CSM_DEVICE=cpu before running to force CPU inference.
echo.
python -m app.server --open
if errorlevel 1 pause
