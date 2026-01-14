import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.pollutants = ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'Ozone (ug/m3)', 'NO2 (ug/m3)', 'SO2 (ug/m3)']
        self.training_history = []
        self.model_performance = {}
        
    def train_model(self, X, y, feature_cols, test_size=0.2, random_state=42):
        """Train the multi-output prediction model"""
        try:
            training_start = datetime.now()
            
            # Store feature columns
            self.feature_columns = feature_cols
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state, shuffle=False
            )
            
            # Scale features
            self.scaler = StandardScaler()
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train multi-output model
            self.model = MultiOutputRegressor(
                RandomForestRegressor(
                    n_estimators=100, 
                    random_state=random_state, 
                    n_jobs=-1,
                    max_depth=20,
                    min_samples_split=5,
                    min_samples_leaf=2
                )
            )
            
            # Fit the model
            self.model.fit(X_train_scaled, y_train)
            
            # Make predictions
            y_pred_train = self.model.predict(X_train_scaled)
            y_pred_test = self.model.predict(X_test_scaled)
            
            # Calculate performance metrics
            performance = {}
            for i, pollutant in enumerate(self.pollutants):
                train_rmse = np.sqrt(mean_squared_error(y_train.iloc[:, i], y_pred_train[:, i]))
                test_rmse = np.sqrt(mean_squared_error(y_test.iloc[:, i], y_pred_test[:, i]))
                train_r2 = r2_score(y_train.iloc[:, i], y_pred_train[:, i])
                test_r2 = r2_score(y_test.iloc[:, i], y_pred_test[:, i])
                
                performance[pollutant] = {
                    'train_rmse': float(train_rmse),
                    'test_rmse': float(test_rmse),
                    'train_r2': float(train_r2),
                    'test_r2': float(test_r2)
                }
            
            # Overall performance
            overall_test_rmse = np.mean([performance[p]['test_rmse'] for p in self.pollutants])
            overall_test_r2 = np.mean([performance[p]['test_r2'] for p in self.pollutants])
            
            performance['overall'] = {
                'test_rmse': float(overall_test_rmse),
                'test_r2': float(overall_test_r2)
            }
            
            training_end = datetime.now()
            training_time = (training_end - training_start).total_seconds()
            
            # Store performance
            self.model_performance = performance
            
            # Record training history
            training_record = {
                'timestamp': training_start.isoformat(),
                'training_time_seconds': training_time,
                'data_shape': X.shape,
                'performance': performance,
                'feature_count': len(feature_cols)
            }
            self.training_history.append(training_record)
            
            return True, performance, f"Model trained successfully in {training_time:.2f} seconds"
            
        except Exception as e:
            return False, {}, f"Error training model: {str(e)}"
    
    def save_model(self, model_path='user_trained_model.pkl', scaler_path='user_trained_scaler.pkl', metadata_path='model_metadata.json'):
        """Save the trained model, scaler, and metadata"""
        try:
            if self.model is None or self.scaler is None:
                raise ValueError("No model to save. Train a model first.")
            
            # Save model and scaler
            joblib.dump(self.model, model_path)
            joblib.dump(self.scaler, scaler_path)
            
            # Save metadata
            metadata = {
                'feature_columns': self.feature_columns,
                'pollutants': self.pollutants,
                'performance': self.model_performance,
                'training_history': self.training_history,
                'model_type': 'MultiOutputRegressor(RandomForestRegressor)',
                'created_at': datetime.now().isoformat()
            }
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            return True, "Model saved successfully"
            
        except Exception as e:
            return False, f"Error saving model: {str(e)}"
    
    def load_model(self, model_path='user_trained_model.pkl', scaler_path='user_trained_scaler.pkl', metadata_path='model_metadata.json'):
        """Load a previously trained model"""
        try:
            # Check if files exist
            if not all(os.path.exists(path) for path in [model_path, scaler_path, metadata_path]):
                return False, "Model files not found"
            
            # Load model and scaler
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            
            # Load metadata
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            
            self.feature_columns = metadata.get('feature_columns', [])
            self.pollutants = metadata.get('pollutants', self.pollutants)
            self.model_performance = metadata.get('performance', {})
            self.training_history = metadata.get('training_history', [])
            
            return True, "Model loaded successfully"
            
        except Exception as e:
            return False, f"Error loading model: {str(e)}"
    
    def predict(self, features):
        """Make predictions using the trained model"""
        try:
            if self.model is None or self.scaler is None:
                raise ValueError("No model loaded. Train or load a model first.")
            
            # Ensure features have the correct columns
            if isinstance(features, pd.DataFrame):
                missing_cols = set(self.feature_columns) - set(features.columns)
                if missing_cols:
                    # Add missing columns with default values
                    for col in missing_cols:
                        features[col] = 0
                
                # Select and reorder columns
                features = features[self.feature_columns]
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Make predictions
            predictions = self.model.predict(features_scaled)
            
            # Convert to dictionary format
            result = {}
            for i, pollutant in enumerate(self.pollutants):
                if len(predictions.shape) == 1:
                    result[pollutant] = float(predictions[i])
                else:
                    result[pollutant] = float(predictions[0, i])
            
            return True, result, "Prediction successful"
            
        except Exception as e:
            return False, {}, f"Error making prediction: {str(e)}"
    
    def get_feature_importance(self, top_n=20):
        """Get feature importance from the trained model"""
        try:
            if self.model is None:
                raise ValueError("No model loaded")
            
            # Get importances from all estimators
            importances = []
            for i, estimator in enumerate(self.model.estimators_):
                importance_dict = dict(zip(self.feature_columns, estimator.feature_importances_))
                importances.append(importance_dict)
            
            # Average importances across all pollutants
            avg_importance = {}
            for feature in self.feature_columns:
                avg_importance[feature] = np.mean([imp[feature] for imp in importances])
            
            # Sort by importance
            sorted_importance = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
            
            return True, sorted_importance[:top_n], "Feature importance calculated"
            
        except Exception as e:
            return False, [], f"Error calculating feature importance: {str(e)}"
    
    def get_model_status(self):
        """Get current model status and performance"""
        status = {
            'is_trained': self.model is not None,
            'feature_count': len(self.feature_columns) if self.feature_columns else 0,
            'performance': self.model_performance,
            'last_training': self.training_history[-1] if self.training_history else None
        }
        return status
    
    def validate_input_features(self, input_data):
        """Validate that input data has all required features"""
        try:
            if self.feature_columns is None:
                return False, "No trained model available"
            
            if isinstance(input_data, dict):
                # Convert dict to DataFrame
                input_df = pd.DataFrame([input_data])
            else:
                input_df = input_data.copy()
            
            missing_features = set(self.feature_columns) - set(input_df.columns)
            
            if missing_features:
                # Create missing features with default values
                for feature in missing_features:
                    if 'lag' in feature.lower():
                        # For lag features, use current values
                        base_feature = feature.replace('_lag_1h', '').replace('_lag_6h', '').replace('_lag_24h', '')
                        if base_feature in input_df.columns:
                            input_df[feature] = input_df[base_feature]
                        else:
                            input_df[feature] = 50  # Default value
                    elif 'rolling' in feature.lower():
                        # For rolling features, use current values
                        input_df[feature] = 50
                    elif 'change' in feature.lower():
                        # For change features, use zero
                        input_df[feature] = 0
                    elif 'hour' in feature.lower():
                        if 'sin' in feature.lower():
                            input_df[feature] = 0
                        elif 'cos' in feature.lower():
                            input_df[feature] = 1
                        else:
                            input_df[feature] = 12  # Default hour
                    elif 'day' in feature.lower():
                        if 'sin' in feature.lower() or 'cos' in feature.lower():
                            input_df[feature] = 0.5
                        else:
                            input_df[feature] = 15  # Default day
                    elif 'month' in feature.lower():
                        input_df[feature] = 6  # Default month
                    elif 'year' in feature.lower():
                        input_df[feature] = 2024
                    elif 'weekend' in feature.lower():
                        input_df[feature] = 0
                    else:
                        input_df[feature] = 50  # Default value
            
            return True, input_df[self.feature_columns]
            
        except Exception as e:
            return False, f"Error validating input features: {str(e)}"
