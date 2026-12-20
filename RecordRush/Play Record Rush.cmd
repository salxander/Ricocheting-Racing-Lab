@echo off
setlocal
pushd "%~dp0"
python -c "import pygame,numpy" >nul 2>nul
if errorlevel 1 (
    echo Record Rush needs Python with pygame-ce and numpy.
    echo Run python -m pip install -r requirements.txt in this folder.
    pause
    popd
    exit /b 1
)
python game.py
if errorlevel 1 pause
popd
