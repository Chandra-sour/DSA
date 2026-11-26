@echo off
setlocal

where python >nul 2>nul
if errorlevel 1 (
    echo Python was not found on PATH. Install Python 3.9 or newer from python.org.
    pause
    exit /b 1
)

pushd "%~dp0"

echo Installing or verifying dependencies from requirements.txt...
python -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo Dependency installation failed.
    popd
    pause
    exit /b 1
)

echo.
echo Starting the Streamlit app at http://localhost:8501
echo Press Ctrl+C in this window to stop the server.
python -m streamlit run app.py

popd
pause
