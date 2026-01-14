import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Load station information
station_info = pd.read_csv('dataset/stations_info.csv')
print("Station Information:")
print(station_info.head())
print(f"\nTotal stations: {len(station_info)}")

# Let's work with Delhi data (DL001) as an example
# You can change this to any other station
station_file = 'dataset/DL001.csv'
print(f"\nLoading data from: {station_file}")

# Load the data
data = pd.read_csv(station_file)
print(f"\nData shape: {data.shape}")
print("\nColumn names:")
print(data.columns.tolist())

# Display first few rows
print("\nFirst 5 rows:")
print(data.head())

# Convert date columns to datetime
data['From Date'] = pd.to_datetime(data['From Date'])
data['To Date'] = pd.to_datetime(data['To Date'])

# Extract date features
data['year'] = data['From Date'].dt.year
data['month'] = data['From Date'].dt.month
data['day'] = data['From Date'].dt.day
data['hour'] = data['From Date'].dt.hour
data['dayofweek'] = data['From Date'].dt.dayofweek
data['is_weekend'] = (data['dayofweek'] >= 5).astype(int)

# List of pollutant columns
pollutant_cols = ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'NO (ug/m3)', 'NO2 (ug/m3)', 
                  'NOx (ppb)', 'NH3 (ug/m3)', 'SO2 (ug/m3)', 'CO (mg/m3)', 
                  'Ozone (ug/m3)', 'Benzene (ug/m3)']

# Check data types and missing values
print("\nData Info:")
print(data[pollutant_cols].info())

# Convert pollutant columns to numeric, handling empty strings
for col in pollutant_cols:
    data[col] = pd.to_numeric(data[col], errors='coerce')

# Check missing values
print("\nMissing values per column:")
print(data[pollutant_cols].isnull().sum())

# Fill missing values with forward fill then backward fill
data[pollutant_cols] = data[pollutant_cols].fillna(method='ffill').fillna(method='bfill')

# Create lag features (previous day's values)
for col in pollutant_cols:
    # 24-hour lag (previous day same hour)
    data[f'{col}_lag_24h'] = data[col].shift(24)
    # 1-hour lag
    data[f'{col}_lag_1h'] = data[col].shift(1)
    # 7-day lag (previous week same hour)
    data[f'{col}_lag_7d'] = data[col].shift(24*7)

# Create rolling statistics
for col in pollutant_cols:
    # 24-hour rolling mean
    data[f'{col}_rolling_mean_24h'] = data[col].rolling(window=24, min_periods=1).mean()
    # 24-hour rolling std
    data[f'{col}_rolling_std_24h'] = data[col].rolling(window=24, min_periods=1).std()

# Drop rows with NaN values after feature engineering
data = data.dropna()

print(f"\nData shape after feature engineering: {data.shape}")

# Prepare features and target
# We'll predict PM2.5 for the next day (24 hours ahead)
target_col = 'PM2.5 (ug/m3)'

# Create target variable (24 hours ahead)
data['target'] = data[target_col].shift(-24)

# Remove rows where target is NaN
data = data.dropna(subset=['target'])

# Select features
feature_cols = [col for col in data.columns if col not in ['From Date', 'To Date', 'target'] + pollutant_cols]
X = data[feature_cols]
y = data['target']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest model
print("\nTraining Random Forest model...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)

# Make predictions
y_pred_train = rf_model.predict(X_train_scaled)
y_pred_test = rf_model.predict(X_test_scaled)

# Evaluate model
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)

print(f"\nModel Performance:")
print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE: {test_rmse:.2f}")
print(f"Train R²: {train_r2:.3f}")
print(f"Test R²: {test_r2:.3f}")

# Feature importance
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 20 Most Important Features:")
print(feature_importance.head(20))

# Create visualizations
plt.style.use('seaborn-v0_8-darkgrid')

# 1. Actual vs Predicted values
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

ax1.scatter(y_test, y_pred_test, alpha=0.5)
ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax1.set_xlabel('Actual PM2.5')
ax1.set_ylabel('Predicted PM2.5')
ax1.set_title('Actual vs Predicted PM2.5 (Test Set)')

# 2. Time series of predictions
test_dates = data.loc[X_test.index, 'From Date']
ax2.plot(test_dates.iloc[:500], y_test.iloc[:500].values, label='Actual', alpha=0.7)
ax2.plot(test_dates.iloc[:500], y_pred_test[:500], label='Predicted', alpha=0.7)
ax2.set_xlabel('Date')
ax2.set_ylabel('PM2.5 (ug/m3)')
ax2.set_title('PM2.5 Predictions - First 500 Test Samples')
ax2.legend()
ax2.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('air_quality_predictions.png', dpi=300, bbox_inches='tight')
print("\nVisualization saved as 'air_quality_predictions.png'")

# 3. Feature importance plot
plt.figure(figsize=(10, 8))
top_features = feature_importance.head(20)
plt.barh(top_features['feature'], top_features['importance'])
plt.xlabel('Importance')
plt.title('Top 20 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("Feature importance plot saved as 'feature_importance.png'")

# Save the model and scaler
import joblib
joblib.dump(rf_model, 'air_quality_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel and scaler saved!")

# Function to make predictions for next 24 hours
def predict_next_24_hours(current_data, model, scaler):
    """
    Predict air quality for the next 24 hours
    """
    predictions = []
    
    for hour in range(24):
        # Prepare features
        features = current_data[feature_cols]
        features_scaled = scaler.transform(features.values.reshape(1, -1))
        
        # Make prediction
        pred = model.predict(features_scaled)[0]
        predictions.append(pred)
        
        # Update current_data with prediction for next iteration
        # This is a simplified version - in practice, you'd update all features
        
    return predictions

print("\nModel training complete! You can now use this model to predict PM2.5 levels 24 hours ahead.")
print("\nTo predict air quality for other pollutants or stations:")
print("1. Change the 'station_file' variable to use a different station")
print("2. Change the 'target_col' variable to predict a different pollutant")
