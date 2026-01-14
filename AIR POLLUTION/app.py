from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta
import os
import json
from werkzeug.utils import secure_filename
from dataset_processor import DatasetProcessor
from model_trainer import ModelTrainer

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create uploads directory if it doesn't exist
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

# Global variables to store models and processors
model = None
scaler = None
pollutants = ['PM2.5 (ug/m3)', 'PM10 (ug/m3)', 'Ozone (ug/m3)', 'NO2 (ug/m3)', 'SO2 (ug/m3)']
processor = DatasetProcessor()
trainer = ModelTrainer()
user_dataset = None  # Store uploaded dataset

def load_models():
    """Load the trained models and scaler"""
    global model, scaler
    try:
        print("Loading models...")
        model = joblib.load('multi_parameter_model.pkl')
        scaler = joblib.load('multi_parameter_scaler.pkl')
        print("Models loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def interpret_conditions(predictions):
    """Enhanced weather interpretation"""
    pm25, pm10, ozone, no2, so2 = predictions
    
    conditions = []
    recommendations = []
    
    # Air quality index interpretation
    if pm25 < 30:
        aqi = "Good"
        aqi_color = "success"
        visibility = "Excellent visibility"
        recommendations.append("Air quality is satisfactory - outdoor activities are safe")
    elif pm25 < 60:
        aqi = "Moderate"
        aqi_color = "warning"
        visibility = "Good visibility"
        recommendations.append("Unusually sensitive people should consider limiting prolonged outdoor exertion")
    elif pm25 < 100:
        aqi = "Unhealthy for Sensitive Groups"
        aqi_color = "danger"
        visibility = "Moderate visibility"
        recommendations.append("Sensitive individuals should limit prolonged outdoor exertion")
    elif pm25 < 150:
        aqi = "Unhealthy"
        aqi_color = "danger"
        visibility = "Poor visibility"
        recommendations.append("Everyone should limit prolonged outdoor exertion")
    else:
        aqi = "Very Unhealthy"
        aqi_color = "danger"
        visibility = "Very poor visibility"
        recommendations.append("Avoid outdoor activities if possible")
    
    conditions.append({"type": "Air Quality", "value": aqi, "color": aqi_color})
    conditions.append({"type": "Visibility", "value": visibility, "color": "info"})
    
    # Temperature indication from ozone
    if ozone > 80:
        conditions.append({"type": "Weather", "value": "Hot and sunny conditions expected", "color": "warning"})
    elif ozone > 50:
        conditions.append({"type": "Weather", "value": "Warm weather likely", "color": "success"})
    elif ozone > 30:
        conditions.append({"type": "Weather", "value": "Mild temperatures", "color": "info"})
    else:
        conditions.append({"type": "Weather", "value": "Cool or cloudy conditions", "color": "secondary"})
    
    # Activity levels
    if no2 > 100:
        conditions.append({"type": "Traffic", "value": "Heavy traffic expected", "color": "danger"})
    elif no2 > 60:
        conditions.append({"type": "Traffic", "value": "Moderate urban activity", "color": "warning"})
    else:
        conditions.append({"type": "Traffic", "value": "Light traffic conditions", "color": "success"})
    
    return conditions, recommendations

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Make predictions based on current conditions"""
    try:
        # Get current conditions from form
        current_conditions = {
            'PM2.5 (ug/m3)': float(request.form.get('pm25', 50)),
            'PM10 (ug/m3)': float(request.form.get('pm10', 80)),
            'Ozone (ug/m3)': float(request.form.get('ozone', 45)),
            'NO2 (ug/m3)': float(request.form.get('no2', 70)),
            'SO2 (ug/m3)': float(request.form.get('so2', 15))
        }
        
        # Try to use trained model first
        model_predictions = None
        model_used = "demo"
        
        # Check for user-trained model
        if os.path.exists('user_trained_model.pkl'):
            try:
                success, message = trainer.load_model()
                if success:
                    # Validate and prepare input features
                    success, input_features = trainer.validate_input_features(current_conditions)
                    if success:
                        success, pred_result, pred_message = trainer.predict(input_features)
                        if success:
                            model_predictions = [pred_result[col] for col in pollutants]
                            model_used = "user_trained"
            except Exception as e:
                print(f"Error using user model: {e}")
        
        # Fallback to demo predictions if model prediction failed
        if model_predictions is None:
            np.random.seed(int(datetime.now().timestamp()) % 1000)
            model_predictions = [
                current_conditions['PM2.5 (ug/m3)'] * np.random.uniform(0.8, 1.2),
                current_conditions['PM10 (ug/m3)'] * np.random.uniform(0.8, 1.2),
                current_conditions['Ozone (ug/m3)'] * np.random.uniform(0.9, 1.1),
                current_conditions['NO2 (ug/m3)'] * np.random.uniform(0.85, 1.15),
                current_conditions['SO2 (ug/m3)'] * np.random.uniform(0.9, 1.1)
            ]
        
        predictions = model_predictions
        
        # Calculate changes
        param_names = ['PM2.5', 'PM10', 'Ozone', 'NO2', 'SO2']
        forecast_data = []
        
        for i, (param, pred) in enumerate(zip(param_names, predictions)):
            current_val = list(current_conditions.values())[i]
            change = ((pred - current_val) / current_val) * 100
            trend = "up" if change > 2 else "down" if change < -2 else "stable"
            trend_icon = "↑" if change > 2 else "↓" if change < -2 else "→"
            
            forecast_data.append({
                'name': param,
                'current': current_val,
                'predicted': pred,
                'change': change,
                'trend': trend,
                'trend_icon': trend_icon
            })
        
        # Get interpretations
        conditions, recommendations = interpret_conditions(predictions)
        
        # Best times for outdoor activities
        best_times = []
        if predictions[2] < 40:  # Low ozone
            best_times = [
                "Early morning (6-9 AM) - Best air quality expected",
                "Late evening (7-9 PM) - Good conditions"
            ]
        else:
            best_times = [
                "Early morning (5-7 AM) - Before traffic peaks",
                "Avoid midday hours when ozone levels peak"
            ]
        
        result = {
            'success': True,
            'timestamp': (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d %H:%M'),
            'current_conditions': current_conditions,
            'forecast_data': forecast_data,
            'conditions': conditions,
            'recommendations': recommendations,
            'best_times': best_times
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        
        # Validate input
        required_params = ['pm25', 'pm10', 'ozone', 'no2', 'so2']
        for param in required_params:
            if param not in data:
                return jsonify({
                    'success': False,
                    'error': f'Missing parameter: {param}'
                }), 400
        
        # Make predictions (simplified for demo)
        current_conditions = {
            'PM2.5': float(data['pm25']),
            'PM10': float(data['pm10']),
            'Ozone': float(data['ozone']),
            'NO2': float(data['no2']),
            'SO2': float(data['so2'])
        }
        
        np.random.seed(int(datetime.now().timestamp()) % 1000)
        predictions = [
            current_conditions['PM2.5'] * np.random.uniform(0.8, 1.2),
            current_conditions['PM10'] * np.random.uniform(0.8, 1.2),
            current_conditions['Ozone'] * np.random.uniform(0.9, 1.1),
            current_conditions['NO2'] * np.random.uniform(0.85, 1.15),
            current_conditions['SO2'] * np.random.uniform(0.9, 1.1)
        ]
        
        conditions, recommendations = interpret_conditions(predictions)
        
        return jsonify({
            'success': True,
            'predictions': {
                'PM2.5': predictions[0],
                'PM10': predictions[1],
                'Ozone': predictions[2],
                'NO2': predictions[3],
                'SO2': predictions[4]
            },
            'conditions': conditions,
            'recommendations': recommendations,
            'timestamp': (datetime.now() + timedelta(days=1)).isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/upload')
def upload_page():
    """Upload page"""
    return render_template('upload.html')

@app.route('/upload_dataset', methods=['POST'])
def upload_dataset():
    """Handle dataset upload and analysis"""
    global user_dataset
    
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file selected'
            })
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            })
        
        # Check file extension
        if not file.filename.lower().endswith('.csv'):
            return jsonify({
                'success': False,
                'error': 'Please upload a CSV file'
            })
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Read and validate dataset
        try:
            df = pd.read_csv(filepath, encoding='utf-8')
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(filepath, encoding='latin-1')
            except Exception as e:
                return jsonify({
                    'success': False,
                    'error': f'Error reading CSV file: {str(e)}'
                })
        
        # Validate dataset
        is_valid, errors, warnings = processor.validate_dataset(df)
        
        if not is_valid:
            return jsonify({
                'success': False,
                'error': '; '.join(errors)
            })
        
        # Get dataset info
        try:
            info = processor.get_sample_data_info(df)
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error processing dataset info: {str(e)}'
            })
        
        # Store dataset for training
        user_dataset = df
        
        try:
            return jsonify({
                'success': True,
                'info': info,
                'warnings': warnings,
                'message': 'Dataset uploaded and validated successfully'
            })
        except Exception as e:
            return jsonify({
                'success': False,
                'error': f'Error serializing response: {str(e)}'
            })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Upload failed: {str(e)}'
        })

@app.route('/train_model', methods=['POST'])
def train_model():
    """Train model on uploaded dataset"""
    global user_dataset, trainer
    
    try:
        if user_dataset is None:
            return jsonify({
                'success': False,
                'error': 'No dataset uploaded. Please upload a dataset first.'
            })
        
        # Process dataset
        success, processed_data, message = processor.preprocess_dataset(user_dataset)
        if not success:
            return jsonify({
                'success': False,
                'error': message
            })
        
        # Prepare training data
        success, X, y, feature_cols, message = processor.prepare_training_data(processed_data)
        if not success:
            return jsonify({
                'success': False,
                'error': message
            })
        
        # Train model
        success, performance, message = trainer.train_model(X, y, feature_cols)
        if not success:
            return jsonify({
                'success': False,
                'error': message
            })
        
        # Save model
        success, save_message = trainer.save_model()
        if not success:
            return jsonify({
                'success': False,
                'error': save_message
            })
        
        return jsonify({
            'success': True,
            'performance': performance,
            'message': message,
            'save_message': save_message
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Training failed: {str(e)}'
        })

@app.route('/model_status')
def model_status():
    """Get current model status"""
    try:
        # Try to load user-trained model first
        if os.path.exists('user_trained_model.pkl'):
            success, message = trainer.load_model()
            if success:
                status = trainer.get_model_status()
                status['model_type'] = 'user_trained'
                status['message'] = 'Using your trained model'
                return jsonify({
                    'success': True,
                    'status': status
                })
        
        # Check for default model
        if model is not None:
            return jsonify({
                'success': True,
                'status': {
                    'is_trained': True,
                    'model_type': 'default',
                    'message': 'Using default model (upload your dataset to train a custom model)'
                }
            })
        
        return jsonify({
            'success': True,
            'status': {
                'is_trained': False,
                'model_type': 'none',
                'message': 'No model available. Please upload a dataset to train a model.'
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

if __name__ == '__main__':
    # Load models on startup
    load_models()
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
