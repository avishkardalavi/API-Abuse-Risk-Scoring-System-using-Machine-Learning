# 🛡️ AI-Based API Abuse Risk Scoring System

A production-ready machine learning system that analyzes API requests in real-time to detect abuse, anomalies, and security threats.

## ✨ Features

- **🤖 3 ML Models**: Random Forest, XGBoost, Gradient Boosting with time-based holdout evaluation
- **📊 Real-time Risk Scoring**: 0-100 scale with Low/Medium/High classification
- **🌐 Interactive Web Dashboard**: Modern, responsive UI for monitoring
- **🔌 RESTful API**: Easy integration with existing systems
- **📈 Trained on Real Data**: 20,000 actual API logs with 52.73% abuse cases

## 📁 Project Structure

```
ML-MINI-PROJECT/
├── backend/               # Python ML Backend
│   ├── app.py            # Flask API server
│   ├── train_model.py    # Model training
│   ├── data_preprocessing.py  # Feature engineering
│   ├── model_evaluation.py    # Performance analysis
│   ├── config.py         # Configuration
│   ├── utils.py          # Helper functions
│   └── models/           # Trained models (generated)
├── frontend/             # Web Interface
│   ├── index.html        # Dashboard
│   ├── style.css         # Styling
│   └── script.js         # Interactivity
├── public/               # Original Dataset
│   └── api-logs.csv      # Your 20,000 records
├── data/                 # Processed Data
│   └── api_requests.csv  # Formatted for training
├── train.py              # Simple training script
├── run_server.py         # Server launcher
├── requirements.txt      # Dependencies
└── README.md            # This file
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models (First Time Only)
```bash
python train.py
```
This loads `data/api_requests.csv` (20k records) and trains 3 models. Takes ~30 seconds.

### 3. Start the API Server
```bash
python run_server.py
```
Server starts on `http://localhost:5000`

### 4. Open the Dashboard
- Open `frontend/index.html` in your browser
- Or visit `http://localhost:5000/static/index.html`

That's it! Your system is ready. 🎉

## 📡 API Endpoints

### 1. Predict Risk Score
```http
POST /api/predict
Content-Type: application/json

{
  "ip_address": "192.168.1.100",
  "endpoint": "/api/users",
  "method": "GET",
  "status_code": 200,
  "response_time": 150,
  "payload_size": 1024,
  "user_agent": "Mozilla/5.0"
}
```

### 2. Batch Prediction
```http
POST /api/batch_predict
Content-Type: application/json

{
  "requests": [...]
}
```

### 3. Model Metrics
```http
GET /api/metrics
```

### 4. Health Check
```http
GET /api/health
```

## Model Features

The system analyzes these key features:
- **IP Address Patterns**: Frequency and reputation
- **Request Patterns**: Endpoint access patterns
- **HTTP Methods**: GET, POST, PUT, DELETE usage
- **Status Codes**: Error rates and patterns
- **Response Time**: Latency analysis
- **Payload Size**: Data volume patterns
- **User Agent**: Client identification
- **Temporal Patterns**: Time-based behavior

## Risk Score Interpretation

- **0-30**: Low Risk - Normal behavior
- **31-60**: Medium Risk - Requires monitoring
- **61-100**: High Risk - Potential abuse detected

## Technologies Used

- **Backend**: Python, Flask, scikit-learn, XGBoost, pandas, numpy
- **Frontend**: HTML5, CSS3, JavaScript, Chart.js
- **ML Models**: Random Forest, XGBoost, Gradient Boosting
- **Data Processing**: pandas, numpy, scikit-learn

## Usage Examples

### Python Client
```python
import requests

data = {
    "ip_address": "10.0.0.5",
    "endpoint": "/api/data",
    "method": "POST",
    "status_code": 201,
    "response_time": 89,
    "payload_size": 2048,
    "user_agent": "Python/requests"
}

response = requests.post("http://localhost:5000/api/predict", json=data)
print(response.json())
```

### JavaScript Client
```javascript
fetch('http://localhost:5000/api/predict', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify(requestData)
})
.then(res => res.json())
.then(data => console.log(data));
```

## Model Performance

The project now reports holdout metrics on unseen time-ordered data instead of training on the full dataset first.

Current saved holdout metrics:
- Random Forest: Accuracy 73.88%, F1 71.20%
- XGBoost: Accuracy 70.70%, F1 69.78%
- Gradient Boosting: Accuracy 71.00%, F1 69.28%

Important:
- `payload_size` in the processed dataset matches `request_count` from the public source logs
- payload-derived features are excluded from training to avoid proxy leakage
- the training pipeline saves a label audit report at `backend/models/label_audit.json`

## Contributing
Feel free to enhance the system with:
- Additional ML models
- More features
- Advanced visualizations
- Real-time monitoring

## License
This project is for educational purposes.

## Author
Created as ML Mini Project - 2026
