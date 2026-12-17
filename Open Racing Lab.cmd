@echo off
setlocal
pushd "%~dp0"
py -3.14 -c "import sys" >nul 2>nul
if errorlevel 1 (
    python main.py lab
) else (
    py -3.14 main.py lab
)
if errorlevel 1 (
    echo.
    echo The lab could not start. See RACING_LAB.md for installation instructions.
    pause
)
popd
