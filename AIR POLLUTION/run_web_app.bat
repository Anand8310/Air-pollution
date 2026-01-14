@echo off
echo Starting Air Quality Prediction Web Application...
echo.

REM Check if Flask is installed
python -c "import flask" 2>NUL
if errorlevel 1 (
    echo Flask is not installed. Installing now...
    pip install Flask
    echo.
)

REM Check if models exist
if not exist "multi_parameter_model.pkl" (
    echo Error: Model files not found!
    echo Please run the training script first to generate the models.
    pause
    exit /b 1
)

echo Models found. Starting web server...
echo.
echo The application will be available at:
echo http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo.

python app.py

pause
