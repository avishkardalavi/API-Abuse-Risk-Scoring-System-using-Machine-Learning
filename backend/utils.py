"""
Utility functions for API Abuse Risk Scoring System
"""
import hashlib
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Any, List
import re
from sklearn.model_selection import train_test_split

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

def create_holdout_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    strategy: str = 'time',
    target_column: str = 'is_abuse',
    timestamp_column: str = 'timestamp',
    id_column: str = 'request_id',
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Create a reproducible holdout split for honest model evaluation."""
    if len(df) < 2:
        raise ValueError("Need at least 2 rows to create a holdout split")

    working_df = df.copy()
    metadata: Dict[str, Any] = {
        'requested_strategy': strategy,
        'test_size': float(test_size),
        'row_count': int(len(working_df))
    }

    if strategy == 'time' and timestamp_column in working_df.columns:
        working_df[timestamp_column] = pd.to_datetime(working_df[timestamp_column], errors='coerce')
        if working_df[timestamp_column].notna().any():
            working_df = working_df.sort_values(timestamp_column).reset_index(drop=True)
            split_index = int(len(working_df) * (1 - test_size))
            split_index = min(max(split_index, 1), len(working_df) - 1)

            train_df = working_df.iloc[:split_index].copy()
            test_df = working_df.iloc[split_index:].copy()

            metadata['strategy_used'] = 'time'
            metadata['split_index'] = int(split_index)
            metadata['train_size'] = int(len(train_df))
            metadata['test_size_rows'] = int(len(test_df))

            first_holdout_timestamp = test_df[timestamp_column].iloc[0]
            metadata['holdout_start_timestamp'] = (
                first_holdout_timestamp.isoformat()
                if pd.notna(first_holdout_timestamp)
                else None
            )

            if id_column in working_df.columns:
                metadata['id_column'] = id_column
                metadata['holdout_ids'] = test_df[id_column].astype(str).tolist()

            return train_df, test_df, metadata

    split_kwargs: Dict[str, Any] = {
        'test_size': test_size,
        'random_state': random_state
    }
    if target_column in working_df.columns and working_df[target_column].nunique() > 1:
        split_kwargs['stratify'] = working_df[target_column]

    train_df, test_df = train_test_split(working_df, **split_kwargs)
    metadata['strategy_used'] = 'stratified_random'
    metadata['train_size'] = int(len(train_df))
    metadata['test_size_rows'] = int(len(test_df))
    if id_column in working_df.columns:
        metadata['id_column'] = id_column
        metadata['holdout_ids'] = test_df[id_column].astype(str).tolist()

    return train_df.copy(), test_df.copy(), metadata

def restore_holdout_split(
    df: pd.DataFrame,
    metadata: Dict[str, Any] | None,
    target_column: str = 'is_abuse',
    timestamp_column: str = 'timestamp',
    id_column: str = 'request_id',
    random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct a previously saved holdout split."""
    metadata = metadata or {}
    restored_id_column = metadata.get('id_column', id_column)
    holdout_ids = metadata.get('holdout_ids')

    if holdout_ids and restored_id_column in df.columns:
        holdout_id_set = set(str(value) for value in holdout_ids)
        mask = df[restored_id_column].astype(str).isin(holdout_id_set)
        test_df = df.loc[mask].copy()
        train_df = df.loc[~mask].copy()
        if not test_df.empty and not train_df.empty:
            return train_df, test_df

    train_df, test_df, _ = create_holdout_split(
        df,
        test_size=float(metadata.get('test_size', 0.2)),
        strategy=metadata.get('requested_strategy', metadata.get('strategy_used', 'time')),
        target_column=target_column,
        timestamp_column=timestamp_column,
        id_column=restored_id_column,
        random_state=random_state
    )
    return train_df, test_df
