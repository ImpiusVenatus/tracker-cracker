@echo off
REM Recreate venv with Windows Python to fix "Segmentation fault" / "Numpy built with MINGW-W64".
REM Run this from Command Prompt or by double-clicking. Then: venv\Scripts\activate & pip install -r requirements.txt & python main.py

cd /d "%~dp0"

if exist venv (
    echo Removing old venv - MinGW Python...
    rmdir /s /q venv
)

echo Creating new venv with Windows Python...
py -m venv venv
if errorlevel 1 (
    echo py not found. Use full path to python.exe -m venv venv
    pause
    exit /b 1
)

echo Activating and installing requirements...
call venv\Scripts\activate.bat
pip install -r requirements.txt

echo.
echo Done. Run the app with:  venv\Scripts\activate   then   python main.py
echo Or from Git Bash:       source venv/Scripts/activate   then   python main.py
pause
