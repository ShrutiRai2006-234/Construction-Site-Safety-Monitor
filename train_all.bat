@echo off
REM Reproduce every experiment and model (about 3-4 h on an RTX 3050 4 GB; far longer on CPU only).
REM Steps run one after another so only one job uses the GPU at a time.
REM export_predictions + build_metrics rebuild the dashboard's "Model metrics" data (reports/metrics.json).
REM To rebuild only the metrics: python tools\export_predictions.py ^&^& python tools\build_metrics.py
cd /d "%~dp0"
if not exist experiments\logs mkdir experiments\logs
set STEPS=prepare_construction_ppe export_crops lab_unit1 lab_unit2 lab_unit3 train_yolo train_classifier train_cvae train_segmentation train_lstm train_retinanet evaluate_detectors export_predictions build_metrics
for %%S in (%STEPS%) do (
  echo [%time%] === %%S ===
  python -u tools\%%S.py > experiments\logs\%%S.log 2>&1
  if errorlevel 1 ( echo FAILED: %%S - see experiments\logs\%%S.log & exit /b 1 )
)
python -m pytest -q tests > experiments\logs\tests.log 2>&1
echo All steps finished. Test results: experiments\logs\tests.log
