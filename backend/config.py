"""
Configuration settings for API Abuse Risk Scoring System
"""
import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths
DATA_DIR = BASE_DIR / 'data'
MODEL_DIR = BASE_DIR / 'backend' / 'models'
DATA_FILE = DATA_DIR / 'api_requests.csv'

# Create directories if they don't exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Model settings
MODEL_CONFIG = {
    'random_forest': {
        'n_estimators': 400,
        'max_depth': 18,
        'min_samples_split': 4,
        'min_samples_leaf': 1,
        'class_weight': 'balanced',
        'random_state': 42
    },
    'xgboost': {
        'n_estimators': 200,
        'max_depth': 10,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42
    },
    'gradient_boosting': {
        'n_estimators': 150,
        'max_depth': 8,
        'learning_rate': 0.1,
        'min_samples_split': 5,
        'random_state': 42
    }
}

# Feature engineering settings
FEATURE_CONFIG = {
    'ip_frequency_window': '1H',  # Time window for IP frequency
    'endpoint_categories': ['users', 'auth', 'data', 'admin', 'api'],
    'status_code_groups': {
        'success': [200, 201, 202, 204],
        'redirect': [301, 302, 303, 304, 307, 308],
        'client_error': [400, 401, 403, 404, 405, 409, 422, 429],
        'server_error': [500, 501, 502, 503, 504]
    }
}

# Risk score thresholds
RISK_THRESHOLDS = {
    'low': 30,
    'medium': 60,
    'high': 100
}

# Training settings
TRAIN_TEST_SPLIT = 0.2
VALIDATION_SPLIT = 0.1
RANDOM_STATE = 42

# Holdout evaluation settings
HOLDOUT_STRATEGY = 'time'
HOLDOUT_TIMESTAMP_COLUMN = 'timestamp'
HOLDOUT_ID_COLUMN = 'request_id'

# API settings
API_HOST = '0.0.0.0'
API_PORT = 5000
DEBUG_MODE = True

# Feature columns expected in the dataset
EXPECTED_FEATURES = [
    'ip_address',
    'endpoint',
    'method',
    'status_code',
    'response_time',
    'payload_size',
    'user_agent',
    'timestamp'
]

# Curated model features. Aggregate IP-history and payload-derived features are
# intentionally excluded because they leak global context or act as direct label proxies.
MODEL_FEATURE_COLUMNS = [
    'ip_first_octet',
    'ip_second_octet',
    'ip_is_private',
    'endpoint_length',
    'endpoint_depth',
    'has_query_params',
    'has_admin',
    'has_api',
    'endpoint_encoded',
    'method_encoded',
    'status_code',
    'status_category_encoded',
    'is_error',
    'response_time',
    'response_time_log',
    'is_slow_response',
    'ua_is_bot',
    'ua_is_mobile',
    'ua_length',
    'hour',
    'day_of_week',
    'is_weekend',
    'is_night'
]

# Target column
TARGET_COLUMN = 'is_abuse'

# Model file names
MODEL_FILES = {
    'random_forest': MODEL_DIR / 'random_forest_model.joblib',
    'xgboost': MODEL_DIR / 'xgboost_model.joblib',
    'gradient_boosting': MODEL_DIR / 'gradient_boosting_model.joblib',
    'scaler': MODEL_DIR / 'scaler.joblib',
    'feature_names': MODEL_DIR / 'feature_names.joblib',
    'label_encoders': MODEL_DIR / 'label_encoders.joblib',
    'preprocessor_state': MODEL_DIR / 'preprocessor_state.joblib'
}

HOLDOUT_METADATA_FILE = MODEL_DIR / 'holdout_metadata.joblib'
LABEL_AUDIT_FILE = MODEL_DIR / 'label_audit.json'
