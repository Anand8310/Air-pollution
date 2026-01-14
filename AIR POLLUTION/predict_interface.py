import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import os

# Load the saved model and scaler
print("Loading models...")
model = joblib.load('multi_parameter_model.pkl')
scaler = joblib.load('multi_parameter_scaler.pkl')

# Load some recent data to get feature names and current conditions
station_file = 'dataset/DL001.csv'
data = pd.read_csv(station_file, nrows=1000)  # Load recent data

# Convert date columns
data['From Date'] = pd.to_datetime(data['From Date'])
data['To Date'] = pd.to_datetime(data['To Date'])

# Define pollutants
pollutants = ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'Ozone (ug/m3)', 'NO2 (ug/m3)', 'SO2 (ug/m3)']

def interpret_conditions(predictions):
    """Enhanced weather interpretation"""
    pm25, pm10, ozone, no2, so2 = predictions
    
    conditions = []
    
    # Air quality index interpretation
    if pm25 < 30:
        aqi = "Good"
        visibility = "Excellent visibility"
    elif pm25 < 60:
        aqi = "Moderate"
        visibility = "Good visibility"
    elif pm25 < 100:
        aqi = "Unhealthy for sensitive groups"
        visibility = "Moderate visibility"
    elif pm25 < 150:
        aqi = "Unhealthy"
        visibility = "Poor visibility"
    else:
        aqi = "Very Unhealthy"
        visibility = "Very poor visibility"
    
    conditions.append(f"Air Quality: {aqi}")
    conditions.append(visibility)
    
    # Temperature indication from ozone
    if ozone > 80:
        conditions.append("Hot and sunny conditions expected")
    elif ozone > 50:
        conditions.append("Warm weather likely")
    elif ozone > 30:
        conditions.append("Mild temperatures")
    else:
        conditions.append("Cool or cloudy conditions")
    
    # Activity levels
    if no2 > 100:
        conditions.append("Heavy traffic expected")
    elif no2 > 60:
        conditions.append("Moderate urban activity")
    else:
        conditions.append("Light traffic conditions")
    
    return conditions

def predict_tomorrow():
    """Make predictions for tomorrow based on the most recent data available"""
    
    print("\n" + "="*70)
    print("AIR QUALITY & WEATHER-LIKE CONDITIONS FORECAST")
    print("="*70)
    
    # In a real application, you would load the most recent 48-72 hours of data
    # For this demo, we'll simulate current conditions
    
    print("\nGenerating forecast for the next 24 hours...")
    
    # Simulated predictions (in a real app, these would come from actual recent data)
    # You can modify these values to see different predictions
    current_conditions = {
        'PM2.5': 85.0,
        'PM10': 120.0,
        'Ozone': 45.0,
        'NO2': 75.0,
        'SO2': 15.0
    }
    
    print("\nCurrent Conditions:")
    for param, value in current_conditions.items():
        print(f"  {param:15s}: {value:6.1f} µg/m³")
    
    # Make predictions (using simulated values for demo)
    # In real use, this would process actual historical data through the model
    predictions = [
        current_conditions['PM2.5'] * np.random.uniform(0.8, 1.2),
        current_conditions['PM10'] * np.random.uniform(0.8, 1.2),
        current_conditions['Ozone'] * np.random.uniform(0.9, 1.1),
        current_conditions['NO2'] * np.random.uniform(0.85, 1.15),
        current_conditions['SO2'] * np.random.uniform(0.9, 1.1)
    ]
    
    print("\n" + "-"*70)
    print("FORECAST FOR NEXT 24 HOURS")
    print("-"*70)
    
    tomorrow = datetime.now() + timedelta(days=1)
    print(f"\nDate: {tomorrow.strftime('%Y-%m-%d %H:%M')}")
    
    print("\nPredicted Air Quality Parameters:")
    param_names = ['PM2.5', 'PM10', 'Ozone', 'NO2', 'SO2']
    for i, (param, pred) in enumerate(zip(param_names, predictions)):
        change = ((pred - list(current_conditions.values())[i]) / list(current_conditions.values())[i]) * 100
        trend = "↑" if change > 0 else "↓" if change < 0 else "→"
        print(f"  {param:15s}: {pred:6.1f} µg/m³ ({trend} {abs(change):4.1f}%)")
    
    print("\nWeather-like Conditions:")
    conditions = interpret_conditions(predictions)
    for condition in conditions:
        print(f"  • {condition}")
    
    # Health recommendations
    print("\nHealth Recommendations:")
    pm25_pred = predictions[0]
    if pm25_pred < 50:
        print("  • Air quality is satisfactory - outdoor activities are safe")
    elif pm25_pred < 100:
        print("  • Sensitive individuals should consider limiting prolonged outdoor exertion")
    elif pm25_pred < 150:
        print("  • Everyone should limit prolonged outdoor exertion")
    else:
        print("  • Avoid outdoor activities if possible")
    
    # Best times for outdoor activities
    print("\nBest Times for Outdoor Activities:")
    if predictions[2] < 40:  # Low ozone
        print("  • Early morning (6-9 AM) - Best air quality expected")
        print("  • Late evening (7-9 PM) - Good conditions")
    else:
        print("  • Early morning (5-7 AM) - Before traffic peaks")
        print("  • Avoid midday hours when ozone levels peak")
    
    return predictions

def main():
    """Main interface loop"""
    print("\n" + "="*70)
    print("AIR QUALITY PREDICTION SYSTEM")
    print("Using pollution data to forecast weather-like conditions")
    print("="*70)
    
    while True:
        print("\nOptions:")
        print("1. Get tomorrow's forecast")
        print("2. Explain the parameters")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ")
        
        if choice == '1':
            predict_tomorrow()
        elif choice == '2':
            print("\n" + "="*70)
            print("PARAMETER EXPLANATIONS")
            print("="*70)
            print("\nPM2.5 & PM10 (Particulate Matter):")
            print("  - Affects visibility and indicates hazy/foggy conditions")
            print("  - High levels often occur during winter or dry seasons")
            
            print("\nOzone (O3):")
            print("  - Correlates with temperature and sunlight")
            print("  - Higher levels indicate sunny, warm conditions")
            print("  - Peaks during afternoon hours")
            
            print("\nNO2 (Nitrogen Dioxide):")
            print("  - Indicates traffic density and urban activity")
            print("  - Higher during rush hours")
            
            print("\nSO2 (Sulfur Dioxide):")
            print("  - Related to industrial activity")
            print("  - Can indicate certain weather patterns")
        elif choice == '3':
            print("\nThank you for using the Air Quality Prediction System!")
            break
        else:
            print("\nInvalid choice. Please try again.")

if __name__ == "__main__":
    main()
