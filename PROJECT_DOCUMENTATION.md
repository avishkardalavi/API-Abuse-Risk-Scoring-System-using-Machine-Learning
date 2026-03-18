# API Abuse Risk Scoring System - Complete Project Documentation

## 1. Project Summary

This project is an end-to-end machine learning system that predicts API abuse risk for incoming API requests.

It includes:
- A Python backend for preprocessing, model training, evaluation, and inference
- A Flask API server exposing prediction and analytics endpoints
- A web frontend dashboard for interactive risk scoring and metrics visualization
- Pretrained model artifacts and processed dataset

The system outputs:
- Abuse prediction (normal or abuse)
- Probability score
- Risk score from 0 to 100
- Risk level (Low, Medium, High)

## 2. Problem It Solves

Given metadata from an API request (IP, endpoint, method, status code, response time, payload size, user agent, timestamp), the system estimates whether the request appears abusive and assigns a severity score.

This helps with:
- Security monitoring
- Alert prioritization
- Abuse detection automation
- Operational visibility

## 3. End-to-End Architecture

```text
Input Request Data
      |
      v
Feature Engineering (backend/data_preprocessing.py)
      |
      v
Encoding + Scaling
      |
      v
ML Model Inference (Random Forest / XGBoost / Gradient Boosting)
      |
      v
Risk Score + Risk Level
      |
      +--> Flask API JSON response
      |
      +--> Frontend dashboard visualization
```

## 4. Technology Stack

Backend:
- Python 3.13
- Flask, Flask-CORS
- scikit-learn
- XGBoost
- pandas, numpy, joblib

Frontend:
- HTML
- CSS
- JavaScript
- Chart.js (CDN)

Data:
- CSV-based input dataset

## 5. Repository Structure

```text
ML-MINI-PROJECT/
|-- backend/
|   |-- __init__.py
|   |-- app.py
|   |-- config.py
|   |-- data_preprocessing.py
|   |-- model_evaluation.py
|   |-- train_model.py
|   |-- utils.py
|   `-- models/
|       |-- random_forest_model.joblib
|       |-- xgboost_model.joblib
|       |-- gradient_boosting_model.joblib
|       |-- scaler.joblib
|       |-- feature_names.joblib
|       |-- label_encoders.joblib
|       `-- metrics.joblib
|-- data/
|   `-- api_requests.csv
|-- frontend/
|   |-- index.html
|   |-- script.js
|   `-- style.css
|-- public/
|   `-- api-logs.csv
|-- train.py
|-- run_server.py
|-- requirements.txt
|-- README.md
`-- PROJECT_DOCUMENTATION.md
```

## 6. Core Modules Explained

### 6.1 backend/config.py
Contains all global configuration:
- Path settings
- Model hyperparameters
- Feature expectations
- API host and port
- Risk thresholds

### 6.2 backend/utils.py
Contains helper functions:
- IP feature extraction
- endpoint parsing
- user-agent feature extraction
- timestamp feature extraction
- request payload validation
- risk score and level mapping
- sample data generation

### 6.3 backend/data_preprocessing.py
Implements preprocessing pipeline:
1. Load dataset
2. Engineer features
3. Encode categorical variables
4. Select final feature set
5. Fill missing values
6. Scale data
7. Save and load preprocessing artifacts

### 6.4 backend/train_model.py
Training pipeline:
- Initializes 3 ML models
- Creates a time-based holdout split before preprocessing
- Fits preprocessing artifacts on train data only
- Excludes payload-derived features from modeling because they proxy request_count in the source data
- Trains all models
- Computes accuracy, precision, recall, F1, AUC on the saved holdout set
- Saves models, metrics, holdout metadata, and label audit report

### 6.5 backend/model_evaluation.py
Evaluation pipeline:
- Loads trained models and metrics
- Runs detailed evaluation reports
- Prints confusion matrix and classification report
- Displays feature importance
- Shows sample predictions

### 6.6 backend/app.py
Flask application server:
- Loads models and preprocessor
- Exposes API endpoints
- Serves frontend static files
- Handles health checks and errors

## 7. API Endpoints

Base URL:
- http://127.0.0.1:5000

### 7.1 GET /
Returns frontend index page.

### 7.2 GET /api/health
Returns service health and loaded model names.

### 7.3 GET /api/models
Returns available model list.

### 7.4 GET /api/features
Returns final engineered feature names.

### 7.5 GET /api/metrics
Returns model performance metrics.

### 7.6 GET /api/statistics
Returns dataset-level statistics.

### 7.7 POST /api/predict
Predicts a single request.

Request body example:
```json
{
  "ip_address": "192.168.1.100",
  "endpoint": "/api/users",
  "method": "GET",
  "status_code": 200,
  "response_time": 120,
  "payload_size": 512,
  "user_agent": "Mozilla/5.0",
  "model": "random_forest"
}
```

Response fields:
- prediction
- probability
- risk_score
- risk_level
- is_abuse
- model_used
- timestamp

### 7.8 POST /api/batch_predict
Predicts many requests in one call.

Rules:
- JSON must include requests array
- Maximum batch size: 1000

## 8. Frontend Flow

The dashboard in frontend/index.html does the following:
- Loads statistics and metrics at startup
- Performs periodic health checks
- Submits risk prediction form to /api/predict
- Displays score gauge, risk badge, interpretation text
- Renders model comparison chart using Chart.js

Main client logic is in frontend/script.js.

## 9. Setup From Scratch (Windows PowerShell)

### 9.1 Open project folder
```powershell
cd D:\ML-MINI-PROJECT
```

### 9.2 Create virtual environment
```powershell
python -m venv .venv
```

### 9.3 Activate virtual environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 9.4 Install dependencies
```powershell
python -m pip install -r requirements.txt
```

## 10. How To Run The Project

### 10.1 Train models (first run or after dataset changes)
```powershell
python train.py
```

### 10.2 Start the API server
```powershell
python run_server.py
```

### 10.3 Open the web UI
Use either:
- http://127.0.0.1:5000/
- or open frontend/index.html directly in browser

Recommended:
- Use the served URL from Flask so API calls are same-origin.

## 11. Quick Functional Test Commands

After server starts, run these checks.

### 11.1 Health check
```powershell
Invoke-WebRequest -Uri "http://127.0.0.1:5000/api/health" -UseBasicParsing
```

### 11.2 Single prediction test
```powershell
$body = @{
  ip_address   = "192.168.1.100"
  endpoint     = "/api/users"
  method       = "GET"
  status_code  = 200
  response_time= 120
  payload_size = 512
  user_agent   = "Mozilla/5.0"
  model        = "random_forest"
} | ConvertTo-Json

Invoke-WebRequest -Uri "http://127.0.0.1:5000/api/predict" -Method Post -ContentType "application/json" -Body $body -UseBasicParsing
```

## 12. Validation Results (Latest Run)

Verified successful during runtime checks:
- Frontend route / returned 200
- Static files /style.css and /script.js returned 200
- API routes /api/health, /api/models, /api/features, /api/metrics, /api/statistics returned 200
- /api/predict returned 200 for valid payload
- Invalid input on /api/predict returned 400 as expected
- Unknown endpoint returned 404 as expected
- Oversized batch request returned 400 as expected
- Training and evaluation scripts executed successfully

## 13. Data and Model Artifacts

Input dataset:
- data/api_requests.csv

Saved audit and evaluation metadata:
- backend/models/holdout_metadata.joblib
- backend/models/label_audit.json

Generated/trained artifacts:
- backend/models/random_forest_model.joblib
- backend/models/xgboost_model.joblib
- backend/models/gradient_boosting_model.joblib
- backend/models/scaler.joblib
- backend/models/feature_names.joblib
- backend/models/label_encoders.joblib
- backend/models/metrics.joblib

## 14. Risk Score Interpretation

- 0 to 30: Low risk
- 31 to 60: Medium risk
- 61 to 100: High risk

## 15. Common Troubleshooting

### Issue: Module not found
Fix:
```powershell
python -m pip install -r requirements.txt
```

### Issue: Models not loading on server start
Fix:
```powershell
python train.py
```

### Issue: Frontend shows server offline
Checks:
1. Confirm server is running on port 5000
2. Open http://127.0.0.1:5000/api/health
3. If health fails, restart server

### Issue: PowerShell script activation blocked
Fix example:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

## 16. Cleanup Notes

Safe to remove when generated:
- __pycache__ folders
- temporary logs

Keep these required runtime assets:
- backend/models/*.joblib
- data/api_requests.csv
- frontend/*

## 17. Suggested Future Improvements

- Add unit and integration tests (pytest)
- Add model drift monitoring
- Add authentication for API endpoints
- Add request logging and alerting
- Add Docker support for reproducible deployment
- Add CI pipeline for automated training and checks

## 18. One-Command Daily Workflow

```powershell
cd D:\ML-MINI-PROJECT
.\.venv\Scripts\Activate.ps1
python run_server.py
```

Then open:
- http://127.0.0.1:5000/

---

This file is the complete single-file reference for understanding, running, and validating the project from scratch.
