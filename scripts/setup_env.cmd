@echo off
setlocal

set VENV_DIR=.venv
if not exist %VENV_DIR% (
  python -m venv %VENV_DIR%
)

call %VENV_DIR%\Scripts\activate.bat
python -m pip install -U pip
python -m pip install -r requirements.txt

set PYTHONPATH=src
set TORCHDYNAMO_DISABLE=1

echo.
echo Environment ready.
echo Next steps:
echo   python scripts\smoke.py
echo   python scripts\eval.py --compare --episodes 2000 --regret-samples 500
echo   python scripts\train.py --episodes 50000 --eval-episodes 5000 --plot
endlocal
