"""
Flask API Server for API Abuse Risk Scoring System
"""
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_preprocessing import DataPreprocessor
from utils import validate_request_data, calculate_risk_level, calculate_risk_score

# Initialize Flask app
app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

# Global variables for models and preprocessor
models = {}
preprocessor = None
metrics = {}

def load_all_models():
    """Load all trained models and preprocessor"""
    global models, preprocessor, metrics
    
    print("\n" + "="*60)
    print("LOADING MODELS AND PREPROCESSOR")
    print("="*60)
    
    try:
        # Load models
        for model_name in ['random_forest', 'xgboost', 'gradient_boosting']:
            models[model_name] = joblib.load(MODEL_FILES[model_name])
            print(f"  Loaded {model_name}")
        
        # Load preprocessor
        preprocessor = DataPreprocessor()
        if not preprocessor.load_preprocessor():
            raise RuntimeError("Preprocessor artifacts are missing or incomplete")
        
        # Load metrics
        metrics_file = MODEL_DIR / 'metrics.joblib'
        metrics = joblib.load(metrics_file)
        print(f"  Loaded metrics")
        
        print("="*60)
        print("All models loaded successfully!")
        print("="*60 + "\n")
        
        return True
    except Exception as e:
        print(f"\nError loading models: {e}")
        print("Please run 'python backend/train_model.py' first to train models.\n")
        return False

def predict_risk(request_data: dict, model_name: str = 'random_forest'):
    """Predict risk score for a single request"""
    try:
        # Prepare data
        X = preprocessor.prepare_single_request(request_data)
        
        # Get model
        model = models.get(model_name, models['random_forest'])
        
        # Predict
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]  # Probability of abuse
        
        # Calculate risk score
        risk_score = calculate_risk_score(probability)
        risk_level = calculate_risk_level(risk_score)
        
        return {
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_score': risk_score,
            'risk_level': risk_level,
            'is_abuse': bool(prediction == 1)
        }
    except Exception as e:
        raise Exception(f"Prediction error: {str(e)}")

@app.route('/')
def index():
    """Serve frontend"""
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': len(models) > 0,
        'available_models': list(models.keys())
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Single request prediction endpoint"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate data
        is_valid, message = validate_request_data(data)
        if not is_valid:
            return jsonify({'error': message}), 400
        
        # Get model name (optional)
        model_name = data.get('model', 'random_forest')
        if model_name not in models:
            model_name = 'random_forest'
        
        # Predict
        result = predict_risk(data, model_name)
        
        # Add request info
        result['request_info'] = {
            'ip_address': data.get('ip_address'),
            'endpoint': data.get('endpoint'),
            'method': data.get('method'),
            'status_code': data.get('status_code')
        }
        result['model_used'] = model_name
        result['timestamp'] = datetime.now().isoformat()
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        # Get request data
        data = request.get_json()
        
        if not data or 'requests' not in data:
            return jsonify({'error': 'No requests provided'}), 400
        
        requests_data = data['requests']
        model_name = data.get('model', 'random_forest')
        
        # Validate batch size
        if len(requests_data) > 1000:
            return jsonify({'error': 'Batch size too large (max: 1000)'}), 400
        
        # Predict for each request
        results = []
        errors = []
        
        for idx, req_data in enumerate(requests_data):
            try:
                # Validate
                is_valid, message = validate_request_data(req_data)
                if not is_valid:
                    errors.append({'index': idx, 'error': message})
                    continue
                
                # Predict
                result = predict_risk(req_data, model_name)
                result['index'] = idx
                results.append(result)
                
            except Exception as e:
                errors.append({'index': idx, 'error': str(e)})
        
        return jsonify({
            'total': len(requests_data),
            'successful': len(results),
            'failed': len(errors),
            'results': results,
            'errors': errors if errors else None,
            'model_used': model_name,
            'timestamp': datetime.now().isoformat()
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """Get model performance metrics"""
    try:
        return jsonify({
            'metrics': metrics,
            'models': list(models.keys()),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get available models"""
    return jsonify({
        'models': list(models.keys()),
        'default': 'random_forest',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/features', methods=['GET'])
def get_features():
    """Get feature information"""
    try:
        return jsonify({
            'features': preprocessor.feature_names,
            'total_features': len(preprocessor.feature_names),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    """Get system statistics"""
    try:
        # Calculate stats from loaded data
        df = preprocessor.load_data()
        
        stats = {
            'total_requests': len(df),
            'abuse_cases': int(df[TARGET_COLUMN].sum()) if TARGET_COLUMN in df.columns else 0,
            'normal_cases': int((df[TARGET_COLUMN] == 0).sum()) if TARGET_COLUMN in df.columns else 0,
            'abuse_percentage': float(df[TARGET_COLUMN].mean() * 100) if TARGET_COLUMN in df.columns else 0,
            'unique_ips': int(df['ip_address'].nunique()) if 'ip_address' in df.columns else 0,
            'unique_endpoints': int(df['endpoint'].nunique()) if 'endpoint' in df.columns else 0,
            'avg_response_time': float(df['response_time'].mean()) if 'response_time' in df.columns else 0,
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500

def main():
    """Main function to start the server"""
    print("\n" + "="*70)
    print("API ABUSE RISK SCORING SYSTEM - API SERVER")
    print("="*70 + "\n")
    
    # Load models
    if not load_all_models():
        print("Warning: Models not loaded. Train models first.")
        print("Run: python backend/train_model.py\n")
        return
    
    # Print available endpoints
    print("Available Endpoints:")
    print("  • GET  /                    - Frontend dashboard")
    print("  • GET  /api/health          - Health check")
    print("  • POST /api/predict         - Single prediction")
    print("  • POST /api/batch_predict   - Batch prediction")
    print("  • GET  /api/metrics         - Model metrics")
    print("  • GET  /api/models          - Available models")
    print("  • GET  /api/features        - Feature information")
    print("  • GET  /api/statistics      - System statistics")
    print("\n" + "="*70)
    print(f"🚀 Starting server on http://{API_HOST}:{API_PORT}")
    print("="*70 + "\n")
    
    # Start server
    app.run(host=API_HOST, port=API_PORT, debug=DEBUG_MODE)

if __name__ == "__main__":
    main()
