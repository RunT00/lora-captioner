@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON_EXE=python"
if exist "C:\Users\%USERNAME%\AppData\Local\Python\bin\python.exe" (
    set "PYTHON_EXE=C:\Users\%USERNAME%\AppData\Local\Python\bin\python.exe"
)
"%PYTHON_EXE%" -m lora_captioner serve --open %*
if errorlevel 1 pause
