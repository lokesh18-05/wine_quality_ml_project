@echo off
title Wine Quality ML Project
echo ==========================================
echo       WINE QUALITY ML PROJECT
echo ==========================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo Python was not found.
    echo Install Python from https://www.python.org/downloads/
    echo Make sure "Add Python to PATH" is selected.
    pause
    exit /b 1
)

echo Installing required packages...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Package installation failed.
    pause
    exit /b 1
)

if not exist "models\wine_quality_model.joblib" (
    echo.
    echo Training the machine-learning model...
    python train.py
    if errorlevel 1 (
        echo.
        echo Model training failed.
        pause
        exit /b 1
    )
)

echo.
echo Starting the Streamlit application...
python -m streamlit run app.py
pause
