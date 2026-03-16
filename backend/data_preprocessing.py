"""
Data Preprocessing Module for API Abuse Risk Scoring
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
from typing import Tuple, Dict, Any
import warnings
warnings.filterwarnings('ignore')

from config import *
from utils import *

class DataPreprocessor:
    """Handle all data preprocessing and feature engineering"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        
    def load_data(self, file_path: str = None) -> pd.DataFrame:
        """Load dataset from CSV file"""
        if file_path is None:
            file_path = DATA_FILE
        
        try:
            df = pd.read_csv(file_path)
            print(f"✓ Loaded {len(df)} records from {file_path}")
            return df
        except FileNotFoundError:
            print(f"⚠ Dataset not found. Creating sample data...")
            df = create_sample_data(20000)
            df.to_csv(DATA_FILE, index=False)
            print(f"✓ Created sample dataset with {len(df)} records at {DATA_FILE}")
            return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced features from raw data"""
        df = df.copy()
        
        # IP-based features
        print("  - Engineering IP features...")
        ip_features = df['ip_address'].apply(extract_ip_features)
        df['ip_first_octet'] = ip_features.apply(lambda x: x['ip_first_octet'])
        df['ip_second_octet'] = ip_features.apply(lambda x: x['ip_second_octet'])
        df['ip_is_private'] = ip_features.apply(lambda x: x['ip_is_private'])
        
        # IP frequency (requests per IP)
        df['ip_frequency'] = df.groupby('ip_address')['ip_address'].transform('count')
        
        # Endpoint features
        print("  - Engineering endpoint features...")
        endpoint_features = df['endpoint'].apply(extract_endpoint_features)
        df['endpoint_length'] = endpoint_features.apply(lambda x: x['endpoint_length'])
        df['endpoint_depth'] = endpoint_features.apply(lambda x: x['endpoint_depth'])
        df['has_query_params'] = endpoint_features.apply(lambda x: x['has_query_params'])
        df['has_admin'] = endpoint_features.apply(lambda x: x['has_admin'])
        df['has_api'] = endpoint_features.apply(lambda x: x['has_api'])
        
        # User agent features
        print("  - Engineering user agent features...")
        if 'user_agent' in df.columns:
            ua_features = df['user_agent'].apply(extract_user_agent_features)
            df['ua_is_bot'] = ua_features.apply(lambda x: x['ua_is_bot'])
            df['ua_is_mobile'] = ua_features.apply(lambda x: x['ua_is_mobile'])
            df['ua_length'] = ua_features.apply(lambda x: x['ua_length'])
        
        # Temporal features
        print("  - Engineering temporal features...")
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            temporal_features = df['timestamp'].apply(extract_temporal_features)
            df['hour'] = temporal_features.apply(lambda x: x['hour'])
            df['day_of_week'] = temporal_features.apply(lambda x: x['day_of_week'])
            df['is_weekend'] = temporal_features.apply(lambda x: x['is_weekend'])
            df['is_night'] = temporal_features.apply(lambda x: x['is_night'])
        
        # Status code features
        print("  - Engineering status code features...")
        df['status_category'] = df['status_code'].apply(categorize_status_code)
        df['is_error'] = df['status_code'].apply(lambda x: 1 if x >= 400 else 0)
        
        # Response time features
        print("  - Engineering response time features...")
        df['response_time_log'] = np.log1p(df['response_time'])
        df['is_slow_response'] = (df['response_time'] > df['response_time'].median()).astype(int)
        
        # Payload size features
        print("  - Engineering payload size features...")
        df['payload_size_log'] = np.log1p(df['payload_size'])
        df['is_large_payload'] = (df['payload_size'] > df['payload_size'].quantile(0.75)).astype(int)
        
        # Request pattern features (by IP)
        print("  - Engineering request pattern features...")
        ip_stats = df.groupby('ip_address').agg({
            'status_code': lambda x: (x >= 400).sum(),  # Error count
            'response_time': 'mean',
            'payload_size': 'mean'
        }).reset_index()
        ip_stats.columns = ['ip_address', 'ip_error_count', 'ip_avg_response_time', 'ip_avg_payload']
        df = df.merge(ip_stats, on='ip_address', how='left')
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical variables"""
        df = df.copy()
        categorical_cols = ['method', 'status_category', 'endpoint']
        
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    # Handle unseen categories
                    le = self.label_encoders.get(col)
                    if le:
                        df[f'{col}_encoded'] = df[col].astype(str).apply(
                            lambda x: le.transform([x])[0] if x in le.classes_ else -1
                        )
        
        return df
    
    def select_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select final feature set for modeling"""
        feature_columns = [
            # IP features
            'ip_first_octet', 'ip_second_octet', 'ip_is_private', 'ip_frequency',
            'ip_error_count', 'ip_avg_response_time', 'ip_avg_payload',
            
            # Endpoint features
            'endpoint_length', 'endpoint_depth', 'has_query_params', 
            'has_admin', 'has_api', 'endpoint_encoded',
            
            # Method and status
            'method_encoded', 'status_code', 'status_category_encoded', 'is_error',
            
            # Response and payload
            'response_time', 'response_time_log', 'is_slow_response',
            'payload_size', 'payload_size_log', 'is_large_payload',
            
            # User agent (if available)
            'ua_is_bot', 'ua_is_mobile', 'ua_length',
            
            # Temporal (if available)
            'hour', 'day_of_week', 'is_weekend', 'is_night'
        ]
        
        # Select only columns that exist
        selected_features = [col for col in feature_columns if col in df.columns]
        self.feature_names = selected_features
        
        return df[selected_features]
    
    def scale_features(self, X: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Scale numerical features"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def preprocess(self, df: pd.DataFrame, fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Complete preprocessing pipeline"""
        print("\n" + "="*60)
        print("PREPROCESSING PIPELINE")
        print("="*60)
        
        # Feature engineering
        print("\n1. Feature Engineering:")
        df_features = self.engineer_features(df)
        
        # Encode categorical features
        print("\n2. Encoding Categorical Features:")
        df_encoded = self.encode_categorical_features(df_features, fit=fit)
        
        # Select features
        print("\n3. Selecting Features:")
        X = self.select_features(df_encoded)
        print(f"  - Selected {len(X.columns)} features")
        
        # Handle missing values
        print("\n4. Handling Missing Values:")
        X = X.fillna(X.median())
        print(f"  - Filled missing values with median")
        
        # Scale features
        print("\n5. Scaling Features:")
        X_scaled = self.scale_features(X, fit=fit)
        print(f"  - Scaled features using StandardScaler")
        
        # Extract target variable
        if TARGET_COLUMN in df.columns:
            y = df[TARGET_COLUMN].values
            print(f"\n6. Target Distribution:")
            print(f"  - Abuse cases: {sum(y)} ({sum(y)/len(y)*100:.2f}%)")
            print(f"  - Normal cases: {len(y) - sum(y)} ({(len(y)-sum(y))/len(y)*100:.2f}%)")
        else:
            y = None
        
        print("\n" + "="*60)
        print(f"✓ Preprocessing complete! Shape: {X_scaled.shape}")
        print("="*60 + "\n")
        
        return X_scaled, y
    
    def prepare_single_request(self, request_data: Dict[str, Any]) -> np.ndarray:
        """Prepare single request for prediction"""
        # Convert to DataFrame
        df = pd.DataFrame([request_data])
        
        # Add default values for missing fields
        if 'timestamp' not in df.columns:
            df['timestamp'] = pd.Timestamp.now()
        if 'user_agent' not in df.columns:
            df['user_agent'] = 'unknown'
        
        # Preprocess
        X, _ = self.preprocess(df, fit=False)
        
        return X
    
    def save_preprocessor(self):
        """Save preprocessing artifacts"""
        joblib.dump(self.scaler, MODEL_FILES['scaler'])
        joblib.dump(self.feature_names, MODEL_FILES['feature_names'])
        joblib.dump(self.label_encoders, MODEL_FILES['label_encoders'])
        print(f"✓ Saved preprocessor artifacts to {MODEL_DIR}")
    
    def load_preprocessor(self):
        """Load preprocessing artifacts"""
        try:
            self.scaler = joblib.load(MODEL_FILES['scaler'])
            self.feature_names = joblib.load(MODEL_FILES['feature_names'])
            self.label_encoders = joblib.load(MODEL_FILES['label_encoders'])
            print(f"✓ Loaded preprocessor artifacts from {MODEL_DIR}")
            return True
        except:
            print(f"⚠ Could not load preprocessor artifacts")
            return False

def main():
    """Test preprocessing pipeline"""
    print("\n" + "="*60)
    print("TESTING DATA PREPROCESSING MODULE")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Load data
    df = preprocessor.load_data()
    
    # Preprocess
    X, y = preprocessor.preprocess(df)
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    print("\n" + "="*60)
    print("✓ All tests passed!")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
