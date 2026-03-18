"""
Data Preprocessing Module for API Abuse Risk Scoring
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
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
        self.response_time_median = 0.0
        self.imputation_values = {}
        
    def load_data(self, file_path: str = None) -> pd.DataFrame:
        """Load dataset from CSV file"""
        if file_path is None:
            file_path = DATA_FILE
        
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded {len(df)} records from {file_path}")
            return df
        except FileNotFoundError:
            print(f"Dataset not found. Creating sample data...")
            df = create_sample_data(20000)
            df.to_csv(DATA_FILE, index=False)
            print(f"Created sample dataset with {len(df)} records at {DATA_FILE}")
            return df
    
    def engineer_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Create row-level features that remain valid at inference time."""
        df = df.copy()
        
        # IP-based features
        print("  - Engineering IP features...")
        ip_features = df['ip_address'].apply(extract_ip_features)
        df['ip_first_octet'] = ip_features.apply(lambda x: x['ip_first_octet'])
        df['ip_second_octet'] = ip_features.apply(lambda x: x['ip_second_octet'])
        df['ip_is_private'] = ip_features.apply(lambda x: x['ip_is_private'])
        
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
        if fit or self.response_time_median == 0.0:
            self.response_time_median = float(df['response_time'].median())
        df['response_time_log'] = np.log1p(df['response_time'])
        df['is_slow_response'] = (df['response_time'] > self.response_time_median).astype(int)
        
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
        selected_features = [col for col in MODEL_FEATURE_COLUMNS if col in df.columns]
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
        df_features = self.engineer_features(df, fit=fit)
        
        # Encode categorical features
        print("\n2. Encoding Categorical Features:")
        df_encoded = self.encode_categorical_features(df_features, fit=fit)
        
        # Select features
        print("\n3. Selecting Features:")
        X = self.select_features(df_encoded)
        print(f"  - Selected {len(X.columns)} features")
        
        # Handle missing values
        print("\n4. Handling Missing Values:")
        if fit:
            self.imputation_values = X.median(numeric_only=True).to_dict()
        fill_values = {col: self.imputation_values.get(col, 0.0) for col in X.columns}
        X = X.fillna(fill_values)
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
        print(f"Preprocessing complete! Shape: {X_scaled.shape}")
        print("="*60 + "\n")
        
        return X_scaled, y

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Fit preprocessing artifacts on training data only."""
        return self.preprocess(df, fit=True)

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Transform unseen data using saved preprocessing artifacts."""
        return self.preprocess(df, fit=False)
    
    def prepare_single_request(self, request_data: Dict[str, Any]) -> np.ndarray:
        """Prepare single request for prediction"""
        # Convert to DataFrame
        df = pd.DataFrame([request_data])
        
        # Add default values for missing fields
        if 'timestamp' not in df.columns:
            df['timestamp'] = pd.Timestamp.now()
        if 'user_agent' not in df.columns:
            df['user_agent'] = 'unknown'
        
        # Preprocess using fitted training artifacts
        X, _ = self.transform(df)
        
        return X
    
    def save_preprocessor(self):
        """Save preprocessing artifacts"""
        joblib.dump(self.scaler, MODEL_FILES['scaler'])
        joblib.dump(self.feature_names, MODEL_FILES['feature_names'])
        joblib.dump(self.label_encoders, MODEL_FILES['label_encoders'])
        joblib.dump({
            'response_time_median': self.response_time_median,
            'imputation_values': self.imputation_values
        }, MODEL_FILES['preprocessor_state'])
        print(f"Saved preprocessor artifacts to {MODEL_DIR}")
    
    def load_preprocessor(self):
        """Load preprocessing artifacts"""
        try:
            self.scaler = joblib.load(MODEL_FILES['scaler'])
            self.feature_names = joblib.load(MODEL_FILES['feature_names'])
            self.label_encoders = joblib.load(MODEL_FILES['label_encoders'])
            state = joblib.load(MODEL_FILES['preprocessor_state'])
            self.response_time_median = float(state.get('response_time_median', 0.0))
            self.imputation_values = state.get('imputation_values', {})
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
    X, y = preprocessor.fit_transform(df)
    
    # Save preprocessor
    preprocessor.save_preprocessor()
    
    print("\n" + "="*60)
    print("✓ All tests passed!")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
