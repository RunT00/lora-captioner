@echo off
chcp 65001 >nul
title LoRA Captioner
cd /d "%~dp0"
set "PYTHON_EXE=python"
if exist "%LOCALAPPDATA%\Python\bin\python.exe" (
    set "PYTHON_EXE=%LOCALAPPDATA%\Python\bin\python.exe"
)
"%PYTHON_EXE%" -m lora_captioner serve --open %*
if errorlevel 1 (
    echo.
    echo Failed to start LoRA Captioner. Press any key to exit...
    pause >nul
)
