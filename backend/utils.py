"""
Utility functions for API Abuse Risk Scoring System
"""
import hashlib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, List
import re

def extract_ip_features(ip: str) -> Dict[str, Any]:
    """Extract features from IP address"""
    try:
        parts = ip.split('.')
        if len(parts) == 4:
            return {
                'ip_first_octet': int(parts[0]),
                'ip_second_octet': int(parts[1]),
                'ip_is_private': is_private_ip(ip)
            }
    except:
        pass
    
    return {
        'ip_first_octet': 0,
        'ip_second_octet': 0,
        'ip_is_private': 0
    }

def is_private_ip(ip: str) -> int:
    """Check if IP is private"""
    private_ranges = [
        (10, 0, 0, 0, 10, 255, 255, 255),
        (172, 16, 0, 0, 172, 31, 255, 255),
        (192, 168, 0, 0, 192, 168, 255, 255)
    ]
    
    try:
        octets = [int(x) for x in ip.split('.')]
        if len(octets) != 4:
            return 0
        
        for start1, start2, start3, start4, end1, end2, end3, end4 in private_ranges:
            if (start1, start2, start3, start4) <= tuple(octets) <= (end1, end2, end3, end4):
                return 1
    except:
        pass
    
    return 0

def extract_endpoint_features(endpoint: str) -> Dict[str, Any]:
    """Extract features from endpoint URL"""
    features = {
        'endpoint_length': len(endpoint),
        'endpoint_depth': endpoint.count('/'),
        'has_query_params': 1 if '?' in endpoint else 0,
        'has_admin': 1 if 'admin' in endpoint.lower() else 0,
        'has_api': 1 if 'api' in endpoint.lower() else 0
    }
    return features

def extract_user_agent_features(user_agent: str) -> Dict[str, Any]:
    """Extract features from user agent string"""
    if not user_agent or user_agent == 'unknown':
        return {
            'ua_is_bot': 0,
            'ua_is_mobile': 0,
            'ua_length': 0
        }
    
    user_agent_lower = user_agent.lower()
    bot_keywords = ['bot', 'crawler', 'spider', 'scraper', 'curl', 'wget']
    mobile_keywords = ['mobile', 'android', 'iphone', 'ipad']
    
    return {
        'ua_is_bot': 1 if any(keyword in user_agent_lower for keyword in bot_keywords) else 0,
        'ua_is_mobile': 1 if any(keyword in user_agent_lower for keyword in mobile_keywords) else 0,
        'ua_length': len(user_agent)
    }

def extract_temporal_features(timestamp) -> Dict[str, Any]:
    """Extract temporal features from timestamp"""
    try:
        if isinstance(timestamp, str):
            dt = pd.to_datetime(timestamp)
        else:
            dt = timestamp
        
        return {
            'hour': dt.hour,
            'day_of_week': dt.dayofweek,
            'is_weekend': 1 if dt.dayofweek >= 5 else 0,
            'is_night': 1 if dt.hour < 6 or dt.hour > 22 else 0
        }
    except:
        return {
            'hour': 12,
            'day_of_week': 0,
            'is_weekend': 0,
            'is_night': 0
        }

def categorize_status_code(status_code: int) -> str:
    """Categorize HTTP status code"""
    if 200 <= status_code < 300:
        return 'success'
    elif 300 <= status_code < 400:
        return 'redirect'
    elif 400 <= status_code < 500:
        return 'client_error'
    elif 500 <= status_code < 600:
        return 'server_error'
    else:
        return 'unknown'

def calculate_risk_level(risk_score: float) -> str:
    """Convert risk score to risk level"""
    if risk_score <= 30:
        return 'Low'
    elif risk_score <= 60:
        return 'Medium'
    else:
        return 'High'

def calculate_risk_score(probability: float) -> int:
    """Convert probability to risk score (0-100)"""
    return int(probability * 100)

def validate_request_data(data: Dict[str, Any]) -> tuple[bool, str]:
    """Validate incoming request data"""
    required_fields = ['ip_address', 'endpoint', 'method', 'status_code', 
                      'response_time', 'payload_size']
    
    # Check required fields
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: {field}"
    
    # Validate data types and ranges
    try:
        if not isinstance(data['status_code'], int) or not (100 <= data['status_code'] < 600):
            return False, "Invalid status_code"
        
        if not isinstance(data['response_time'], (int, float)) or data['response_time'] < 0:
            return False, "Invalid response_time"
        
        if not isinstance(data['payload_size'], (int, float)) or data['payload_size'] < 0:
            return False, "Invalid payload_size"
        
        if data['method'] not in ['GET', 'POST', 'PUT', 'DELETE', 'PATCH', 'HEAD', 'OPTIONS']:
            return False, "Invalid HTTP method"
        
    except Exception as e:
        return False, f"Validation error: {str(e)}"
    
    return True, "Valid"

def get_model_metrics_summary(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Format model metrics for API response"""
    return {
        'accuracy': round(metrics.get('accuracy', 0), 4),
        'precision': round(metrics.get('precision', 0), 4),
        'recall': round(metrics.get('recall', 0), 4),
        'f1_score': round(metrics.get('f1_score', 0), 4),
        'auc_roc': round(metrics.get('auc_roc', 0), 4)
    }

def create_sample_data(n_samples: int = 100) -> pd.DataFrame:
    """Create sample data for testing"""
    np.random.seed(42)
    
    methods = ['GET', 'POST', 'PUT', 'DELETE']
    endpoints = ['/api/users', '/api/data', '/api/auth', '/api/admin', '/api/posts']
    status_codes = [200, 201, 400, 401, 403, 404, 500, 503]
    
    data = {
        'request_id': [f'req_{i}' for i in range(n_samples)],
        'ip_address': [f'{np.random.randint(1, 255)}.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}.{np.random.randint(1, 255)}' for _ in range(n_samples)],
        'endpoint': np.random.choice(endpoints, n_samples),
        'method': np.random.choice(methods, n_samples),
        'status_code': np.random.choice(status_codes, n_samples),
        'response_time': np.random.exponential(100, n_samples),
        'payload_size': np.random.exponential(1000, n_samples),
        'timestamp': pd.date_range(start='2024-01-01', periods=n_samples, freq='1min'),
        'user_agent': ['Mozilla/5.0' if np.random.rand() > 0.2 else 'bot' for _ in range(n_samples)],
        'is_abuse': np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
    }
    
    return pd.DataFrame(data)
