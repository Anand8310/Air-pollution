import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DatasetProcessor:
    def __init__(self):
        self.required_columns = ['PM2.5', 'PM10', 'Ozone', 'NO2', 'SO2']
        self.column_variants = {
            'PM2.5': ['pm2.5', 'pm25', 'pm 2.5', 'pm-2.5'],
            'PM10': ['pm10', 'pm 10', 'pm-10'],
            'Ozone': ['ozone', 'o3', 'oz'],
            'NO2': ['no2', 'no2', 'nitrogen dioxide'],
            'SO2': ['so2', 'so2', 'sulfur dioxide']
        }
        self.date_columns = ['From Date', 'To Date', 'Date', 'Timestamp', 'DateTime', 'date_time', 'time']
        self.processed_data = None
        self.feature_columns = None
        
    def validate_dataset(self, df):
        """Validate if the uploaded dataset has required columns"""
        errors = []
        warnings_list = []
        
        # Check if dataframe is empty
        if df.empty:
            errors.append("Dataset is empty")
            return False, errors, warnings_list
        
        # Check for required pollutant columns
        missing_pollutants = []
        available_pollutants = []
        
        for req_col in self.required_columns:
            # Check for exact match or variants in column names
            found = False
            for col in df.columns:
                col_lower = col.lower().strip()
                # Check for direct containment of the required column name (e.g. "PM2.5" in "PM2.5 (ug/m3)")
                if req_col.lower() in col_lower:
                    available_pollutants.append(col)
                    found = True
                    break
                
                # Check variants
                if req_col in self.column_variants:
                    for variant in self.column_variants[req_col]:
                        if variant in col_lower:
                            available_pollutants.append(col)
                            found = True
                            break
                if found:
                    break
            
            if not found:
                missing_pollutants.append(req_col)
        
        if len(missing_pollutants) > 3:  # Allow some flexibility
            errors.append(f"Too many missing pollutant columns. Missing: {missing_pollutants}. \nFound columns in file: {list(df.columns)}")
        elif missing_pollutants:
            warnings_list.append(f"Missing columns (will be estimated): {missing_pollutants}")
        
        # Check for date column
        date_col_found = False
        for date_col in self.date_columns:
            if any(date_col.lower() in col.lower() for col in df.columns):
                date_col_found = True
                break
        
        if not date_col_found:
            warnings_list.append("No clear date column found. Will use row index for time series.")
        
        # Check data quality
        if len(df) < 100:
            warnings_list.append(f"Dataset is quite small ({len(df)} rows). More data would improve predictions.")
        
        return len(errors) == 0, errors, warnings_list
    
    def preprocess_dataset(self, df):
        """Preprocess the uploaded dataset"""
        try:
            # Create a copy to avoid modifying original
            data = df.copy()
            
            # Map column names to standard names
            column_mapping = {}
            for req_col in self.required_columns:
                for col in data.columns:
                    col_lower = col.lower().strip()
                    # Check for direct containment
                    if req_col.lower() in col_lower:
                        column_mapping[col] = req_col
                        break
                    
                    # Check variants
                    if req_col in self.column_variants:
                        found_variant = False
                        for variant in self.column_variants[req_col]:
                            if variant in col_lower:
                                column_mapping[col] = req_col
                                found_variant = True
                                break
                        if found_variant:
                            break
            
            # Rename columns
            data = data.rename(columns=column_mapping)
            
            # Find and process date column
            date_col = None
            for date_col_name in self.date_columns:
                matching_cols = [col for col in data.columns if date_col_name.lower() in col.lower()]
                if matching_cols:
                    date_col = matching_cols[0]
                    break
            
            if date_col:
                try:
                    data[date_col] = pd.to_datetime(data[date_col])
                    data = data.sort_values(date_col)
                    
                    # Extract temporal features
                    data['year'] = data[date_col].dt.year
                    data['month'] = data[date_col].dt.month
                    data['day'] = data[date_col].dt.day
                    data['hour'] = data[date_col].dt.hour
                    data['dayofweek'] = data[date_col].dt.dayofweek
                    data['is_weekend'] = (data['dayofweek'] >= 5).astype(int)
                    
                    # Cyclical encoding
                    data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
                    data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24)
                    data['day_of_year'] = data[date_col].dt.dayofyear
                    data['day_sin'] = np.sin(2 * np.pi * data['day_of_year'] / 365)
                    data['day_cos'] = np.cos(2 * np.pi * data['day_of_year'] / 365)
                    
                except:
                    # If date parsing fails, create basic time features
                    data['hour'] = np.arange(len(data)) % 24
                    data['day'] = (np.arange(len(data)) // 24) % 30 + 1
                    data['month'] = ((np.arange(len(data)) // (24*30)) % 12) + 1
                    data['year'] = 2024
                    data['dayofweek'] = (np.arange(len(data)) // 24) % 7
                    data['is_weekend'] = (data['dayofweek'] >= 5).astype(int)
            else:
                # Create synthetic time features based on row index
                data['hour'] = np.arange(len(data)) % 24
                data['day'] = (np.arange(len(data)) // 24) % 30 + 1
                data['month'] = ((np.arange(len(data)) // (24*30)) % 12) + 1
                data['year'] = 2024
                data['dayofweek'] = (np.arange(len(data)) // 24) % 7
                data['is_weekend'] = (data['dayofweek'] >= 5).astype(int)
            
            # Process pollutant columns
            pollutants = [col for col in self.required_columns if col in data.columns]
            
            # Convert to numeric and handle missing values
            for col in pollutants:
                data[col] = pd.to_numeric(data[col], errors='coerce')
            
            # Fill missing pollutant values
            for col in pollutants:
                # Forward fill then backward fill
                data[col] = data[col].ffill().bfill()
                
                # If still missing, use median
                if data[col].isnull().any():
                    data[col] = data[col].fillna(data[col].median())
            
            # Create missing pollutants with estimated values
            for req_col in self.required_columns:
                if req_col not in data.columns:
                    if req_col == 'PM2.5' and 'PM10' in data.columns:
                        data[req_col] = data['PM10'] * 0.6  # Typical PM2.5/PM10 ratio
                    elif req_col == 'PM10' and 'PM2.5' in data.columns:
                        data[req_col] = data['PM2.5'] * 1.67
                    else:
                        # Use median values from typical air quality data
                        defaults = {
                            'PM2.5': 50,
                            'PM10': 80,
                            'Ozone': 45,
                            'NO2': 60,
                            'SO2': 20
                        }
                        # Add some variation
                        base_val = defaults.get(req_col, 50)
                        data[req_col] = np.random.normal(base_val, base_val * 0.2, len(data))
                        data[req_col] = np.clip(data[req_col], 0, None)
            
            # Create lag features
            for col in self.required_columns:
                data[f'{col}_lag_1h'] = data[col].shift(1)
                data[f'{col}_lag_6h'] = data[col].shift(6)
                data[f'{col}_lag_24h'] = data[col].shift(24)
                
                # Rolling statistics
                data[f'{col}_rolling_mean_6h'] = data[col].rolling(window=6, min_periods=1).mean()
                data[f'{col}_rolling_mean_24h'] = data[col].rolling(window=24, min_periods=1).mean()
                data[f'{col}_rolling_std_24h'] = data[col].rolling(window=24, min_periods=1).std()
                
                # Rate of change
                data[f'{col}_change_1h'] = data[col].diff()
                data[f'{col}_change_24h'] = data[col].diff(24)
            
            # Drop rows with NaN values after feature engineering
            data = data.dropna()
            
            if len(data) < 50:
                raise ValueError("Not enough data after preprocessing. Need at least 50 samples.")
            
            self.processed_data = data
            return True, data, "Dataset processed successfully"
            
        except Exception as e:
            return False, None, f"Error processing dataset: {str(e)}"
    
    def prepare_training_data(self, data, prediction_hours=24):
        """Prepare features and targets for model training"""
        try:
            # Create targets (predictions for next 24 hours)
            targets = {}
            for col in self.required_columns:
                targets[f'{col}_target'] = data[col].shift(-prediction_hours)
            
            target_df = pd.DataFrame(targets)
            combined_data = pd.concat([data, target_df], axis=1)
            combined_data = combined_data.dropna()
            
            if len(combined_data) < 30:
                raise ValueError("Not enough data for training after creating targets")
            
            # Select features (exclude dates, targets, and original pollutants)
            exclude_terms = ['Date', 'date', 'target'] + self.required_columns
            feature_cols = [col for col in combined_data.columns 
                          if not any(term in col for term in exclude_terms)]
            
            X = combined_data[feature_cols]
            y = combined_data[[f'{col}_target' for col in self.required_columns]]
            
            self.feature_columns = feature_cols
            
            return True, X, y, feature_cols, "Training data prepared successfully"
            
        except Exception as e:
            return False, None, None, None, f"Error preparing training data: {str(e)}"
    
    def get_sample_data_info(self, df, num_rows=5):
        """Get sample data information for preview"""
        # Convert data types to strings for JSON serialization
        data_types = {col: str(dtype) for col, dtype in df.dtypes.items()}
        
        # Convert missing values counts to regular Python integers
        missing_values = {col: int(count) for col, count in df.isnull().sum().items()}
        
        # Get sample data and convert to JSON-serializable format
        sample_data = df.head(num_rows).copy()
        
        # Convert any datetime columns to strings
        for col in sample_data.columns:
            if sample_data[col].dtype == 'datetime64[ns]' or 'datetime' in str(sample_data[col].dtype):
                sample_data[col] = sample_data[col].astype(str)
            # Convert float64 to regular float
            elif 'float' in str(sample_data[col].dtype):
                sample_data[col] = sample_data[col].astype(float)
            # Convert int64 to regular int
            elif 'int' in str(sample_data[col].dtype):
                sample_data[col] = sample_data[col].astype(int)
        
        # Replace NaN/None values with "N/A" for display
        sample_data = sample_data.fillna("N/A")
        
        info = {
            'shape': list(df.shape),  # Convert tuple to list for JSON
            'columns': df.columns.tolist(),
            'sample_data': sample_data.to_dict('records'),
            'data_types': data_types,
            'missing_values': missing_values
        }
        return info
