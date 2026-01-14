import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Load data
station_file = 'dataset/DL001.csv'  # Delhi station
data = pd.read_csv(station_file)

# Convert date columns
data['From Date'] = pd.to_datetime(data['From Date'])
data['To Date'] = pd.to_datetime(data['To Date'])

# Extract temporal features
data['year'] = data['From Date'].dt.year
data['month'] = data['From Date'].dt.month
data['day'] = data['From Date'].dt.day
data['hour'] = data['From Date'].dt.hour
data['dayofweek'] = data['From Date'].dt.dayofweek
data['is_weekend'] = (data['dayofweek'] >= 5).astype(int)
data['season'] = pd.cut(data['month'], bins=[0, 3, 6, 9, 12], labels=['Winter', 'Spring', 'Summer', 'Fall'])
data = pd.get_dummies(data, columns=['season'], prefix='season')

# Define pollutants to predict (these affect weather conditions)
pollutants = ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'Ozone (ug/m3)', 'NO2 (ug/m3)', 'SO2 (ug/m3)']

# Convert to numeric
for col in pollutants:
    data[col] = pd.to_numeric(data[col], errors='coerce')

# Fill missing values
data[pollutants] = data[pollutants].fillna(method='ffill').fillna(method='bfill')

# Create advanced features
for col in pollutants:
    # Lag features
    data[f'{col}_lag_1h'] = data[col].shift(1)
    data[f'{col}_lag_6h'] = data[col].shift(6)
    data[f'{col}_lag_12h'] = data[col].shift(12)
    data[f'{col}_lag_24h'] = data[col].shift(24)
    data[f'{col}_lag_48h'] = data[col].shift(48)
    
    # Rolling statistics
    data[f'{col}_rolling_mean_6h'] = data[col].rolling(window=6, min_periods=1).mean()
    data[f'{col}_rolling_mean_24h'] = data[col].rolling(window=24, min_periods=1).mean()
    data[f'{col}_rolling_std_24h'] = data[col].rolling(window=24, min_periods=1).std()
    
    # Rate of change
    data[f'{col}_change_1h'] = data[col].diff()
    data[f'{col}_change_24h'] = data[col].diff(24)

# Add cyclical encoding for hour
data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24)

# Add cyclical encoding for day of year
data['day_of_year'] = data['From Date'].dt.dayofyear
data['day_sin'] = np.sin(2 * np.pi * data['day_of_year'] / 365)
data['day_cos'] = np.cos(2 * np.pi * data['day_of_year'] / 365)

# Drop rows with NaN
data = data.dropna()

# Create targets (24 hours ahead for all pollutants)
targets = {}
for col in pollutants:
    targets[f'{col}_target'] = data[col].shift(-24)

target_df = pd.DataFrame(targets)
data = pd.concat([data, target_df], axis=1)
data = data.dropna()

# Prepare features
feature_cols = [col for col in data.columns if not any(x in col for x in ['Date', 'target']) and col not in pollutants]
X = data[feature_cols]
y = data[[f'{col}_target' for col in pollutants]]

print(f"Features shape: {X.shape}")
print(f"Targets shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train multi-output model
print("\nTraining multi-output Random Forest model...")
model = MultiOutputRegressor(RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Evaluate each target
print("\nModel Performance (24-hour ahead predictions):")
print("-" * 60)
for i, col in enumerate(pollutants):
    rmse = np.sqrt(mean_squared_error(y_test.iloc[:, i], y_pred[:, i]))
    r2 = r2_score(y_test.iloc[:, i], y_pred[:, i])
    print(f"{col:20s} | RMSE: {rmse:8.2f} | R²: {r2:6.3f}")

# Create comprehensive visualization
fig, axes = plt.subplots(3, 2, figsize=(15, 15))
axes = axes.ravel()

for i, col in enumerate(pollutants):
    ax = axes[i]
    
    # Plot last 7 days of test data
    test_dates = data.loc[X_test.index, 'From Date']
    last_week = slice(-168, None)  # Last 168 hours (7 days)
    
    ax.plot(test_dates.iloc[last_week], y_test.iloc[last_week, i].values, 
            label='Actual', alpha=0.8, linewidth=2)
    ax.plot(test_dates.iloc[last_week], y_pred[last_week, i], 
            label='Predicted (24h ahead)', alpha=0.8, linewidth=2, linestyle='--')
    
    ax.set_xlabel('Date')
    ax.set_ylabel(col)
    ax.set_title(f'{col} - Last 7 Days Predictions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)

# Remove empty subplot
axes[-1].set_visible(False)

plt.suptitle('Multi-Parameter Air Quality Predictions (24 hours ahead)', fontsize=16)
plt.tight_layout()
plt.savefig('multi_parameter_predictions.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as 'multi_parameter_predictions.png'")

# Create a weather interpretation function
def interpret_air_quality_as_weather(predictions):
    """
    Interpret air quality predictions as weather conditions
    """
    pm25, pm10, ozone, no2, so2 = predictions
    
    conditions = []
    
    # PM levels indicate visibility and air clarity
    if pm25 < 30:
        conditions.append("Clear skies")
    elif pm25 < 60:
        conditions.append("Slightly hazy")
    elif pm25 < 100:
        conditions.append("Moderately hazy")
    else:
        conditions.append("Very hazy/foggy conditions")
    
    # Ozone levels correlate with temperature and sunlight
    if ozone > 80:
        conditions.append("Sunny and warm")
    elif ozone > 40:
        conditions.append("Partly sunny")
    else:
        conditions.append("Cloudy or cool")
    
    # NO2 levels indicate traffic and urban activity
    if no2 > 80:
        conditions.append("High urban activity")
    
    # SO2 can indicate industrial activity or certain weather patterns
    if so2 > 40:
        conditions.append("Industrial influence")
    
    return ", ".join(conditions)

# Example prediction for next day
print("\n" + "="*60)
print("NEXT DAY AIR QUALITY FORECAST")
print("="*60)

# Get the last available data point
last_data = X_test.iloc[-1:].values
last_prediction = model.predict(scaler.transform(last_data))[0]

print(f"\nPredicted values for next 24 hours:")
for i, col in enumerate(pollutants):
    print(f"{col:20s}: {last_prediction[i]:8.2f}")

print(f"\nWeather interpretation: {interpret_air_quality_as_weather(last_prediction)}")

# Save model and scaler
import joblib
joblib.dump(model, 'multi_parameter_model.pkl')
joblib.dump(scaler, 'multi_parameter_scaler.pkl')
print("\nModel saved successfully!")

# Create a function for real-time predictions
def predict_next_day_conditions(current_hour_data, model, scaler, feature_cols):
    """
    Predict air quality conditions for the next 24 hours
    """
    # Ensure data has all required features
    features = current_hour_data[feature_cols]
    features_scaled = scaler.transform(features.values.reshape(1, -1))
    
    # Make prediction
    predictions = model.predict(features_scaled)[0]
    
    # Create result dictionary
    result = {
        'timestamp': pd.Timestamp.now() + pd.Timedelta(hours=24),
        'predictions': {}
    }
    
    for i, col in enumerate(pollutants):
        result['predictions'][col] = predictions[i]
    
    result['weather_interpretation'] = interpret_air_quality_as_weather(predictions)
    
    return result

print("\nPrediction system ready! The model can predict:")
print("- PM2.5 and PM10 (particulate matter - affects visibility)")
print("- Ozone (correlates with temperature and sunlight)")
print("- NO2 (urban activity indicator)")
print("- SO2 (industrial activity indicator)")
print("\nAll predictions are for 24 hours ahead.")
