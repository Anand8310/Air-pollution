# Air Quality Prediction System

An interactive web application that predicts air quality conditions for the next 24 hours using machine learning. Now supports custom dataset upload and model training!

## 🆕 New Features

### Dataset Upload & Custom Model Training
- **Upload your own air quality data** - CSV format with columns for PM2.5, PM10, Ozone, NO2, SO2
- **Automatic data validation** - Checks for required columns and data quality
- **Smart preprocessing** - Handles missing values, creates time-based features, and generates lag/rolling statistics
- **Custom model training** - Train a personalized Random Forest model on your data
- **Performance metrics** - View training accuracy and error statistics
- **Model status indicator** - See which model is currently being used in the navigation bar

### Enhanced Prediction System
- **Intelligent model selection** - Uses your custom trained model when available, falls back to demo mode
- **24-hour forecasts** - Predicts all 5 key pollutants simultaneously
- **Weather interpretation** - Translates pollutant levels into weather conditions and visibility
- **Health recommendations** - Provides personalized health advice based on predictions
- **Optimal timing** - Suggests best times for outdoor activities

## Overview

The system analyzes historical air pollution data from various monitoring stations across India to predict:
- **PM2.5 & PM10** (Particulate Matter) - Indicates visibility and hazy conditions
- **Ozone** - Correlates with temperature and sunlight
- **NO2** - Urban activity indicator
- **SO2** - Industrial activity indicator

## Features

1. **Single Parameter Prediction** (`air_quality_prediction.py`)
   - Predicts PM2.5 levels 24 hours ahead
   - Uses Random Forest regression
   - Includes feature engineering with lag features and rolling statistics

2. **Multi-Parameter Prediction** (`multi_parameter_prediction.py`)
   - Simultaneously predicts 5 air quality parameters
   - Provides weather-like interpretation of conditions
   - Uses MultiOutputRegressor with Random Forest

3. **Interactive Interface** (`predict_interface.py`)
   - User-friendly command-line interface
   - Provides health recommendations
   - Suggests best times for outdoor activities

4. **Web Application** (`app.py`)
   - Beautiful, responsive web interface
   - Real-time predictions through browser
   - Interactive forms with preset values
   - REST API for programmatic access

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Extract the dataset:
```bash
# The dataset.zip should be extracted to a 'dataset' folder
```

## Usage

### 1. Train the Models

Run the single parameter model:
```bash
python air_quality_prediction.py
```

Run the multi-parameter model:
```bash
python multi_parameter_prediction.py
```

### 2. Make Predictions

**Option A: Command Line Interface**
```bash
python predict_interface.py
```

**Option B: Web Application**
```bash
# Start the web server
python app.py

# Or use the Windows launcher
run_web_app.bat
```

Then open your browser and go to: http://localhost:5000

## Model Performance

The models achieve the following performance on test data:

### Single Parameter Model (PM2.5):
- Test RMSE: 87.69
- Test R²: 0.327

### Multi-Parameter Model:
- PM2.5: R² = 0.324
- PM10: R² = 0.400
- Ozone: R² = 0.420
- NO2: R² = 0.272
- SO2: R² = 0.176

## How It Works

1. **Data Processing**:
   - Loads hourly air quality measurements
   - Handles missing values using forward/backward fill
   - Creates temporal features (hour, day, month, season)

2. **Feature Engineering**:
   - Lag features (1h, 6h, 12h, 24h, 48h, 7 days)
   - Rolling statistics (mean, std over 6h and 24h windows)
   - Rate of change features
   - Cyclical encoding for time features

3. **Model Training**:
   - Random Forest ensemble method
   - Cross-validation for model selection
   - Feature importance analysis

4. **Prediction & Interpretation**:
   - 24-hour ahead forecasting
   - Weather-like condition interpretation
   - Health recommendations based on predicted AQI

## Weather Interpretation

The system interprets air quality as weather conditions:

- **Clear/Hazy**: Based on PM2.5 levels
  - < 30 µg/m³: Clear skies
  - 30-60 µg/m³: Slightly hazy
  - 60-100 µg/m³: Moderately hazy
  - > 100 µg/m³: Very hazy/foggy

- **Temperature**: Based on Ozone levels
  - > 80 µg/m³: Hot and sunny
  - 50-80 µg/m³: Warm weather
  - 30-50 µg/m³: Mild temperatures
  - < 30 µg/m³: Cool or cloudy

## Dataset Information

The dataset contains:
- 453 monitoring stations across India
- Hourly measurements from 2010-2023
- 10 pollutant parameters
- Station codes indicate state (e.g., DL = Delhi, MH = Maharashtra)

## Future Improvements

1. Incorporate actual meteorological data (temperature, humidity, wind)
2. Use deep learning models (LSTM, GRU) for time series
3. Add real-time data API integration
4. Create web-based dashboard
5. Include satellite imagery for better predictions
6. Add precipitation prediction using pollution washout patterns

## Limitations

- This uses air pollution data as a proxy for weather conditions
- Actual weather prediction requires meteorological parameters
- Model accuracy varies by location and season
- Predictions are based on historical patterns

## Citation

If you use this project, please cite:
```
Air Quality Prediction System
Summer Semester Project
[Your Name]
[Year]
```

## License

This project is for educational purposes.
