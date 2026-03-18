"""
Model Training Script for API Abuse Risk Scoring System
"""
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_preprocessing import DataPreprocessor
from utils import create_holdout_split

class ModelTrainer:
    """Train and manage multiple ML models"""
    
    def __init__(self):
        self.models = {}
        self.metrics = {}
        self.preprocessor = DataPreprocessor()
        self.holdout_metadata = {}
        self.audit_report = {}

    def audit_labels(self, df: pd.DataFrame):
        """Inspect the label for signals that can make metrics unrealistically easy."""
        audit = {
            'target_column': TARGET_COLUMN,
            'row_count': int(len(df)),
            'positive_rate': float(df[TARGET_COLUMN].mean()) if TARGET_COLUMN in df.columns else None,
            'warnings': []
        }

        public_data_file = BASE_DIR / 'public' / 'api-logs.csv'
        if public_data_file.exists() and 'payload_size' in df.columns:
            source_df = pd.read_csv(public_data_file)
            if 'request_count' in source_df.columns and len(source_df) == len(df):
                payload_matches_request_count = bool(
                    (df['payload_size'].reset_index(drop=True) == source_df['request_count'].reset_index(drop=True)).all()
                )
                audit['payload_matches_public_request_count'] = payload_matches_request_count
                if payload_matches_request_count:
                    audit['warnings'].append(
                        "payload_size exactly matches public.request_count; payload-derived features are excluded from training."
                    )

        if 'user_agent' in df.columns and TARGET_COLUMN in df.columns:
            bot_mask = df['user_agent'].astype(str).str.lower().eq('bot')
            if bot_mask.any():
                bot_abuse_rate = float(df.loc[bot_mask, TARGET_COLUMN].mean())
                audit['bot_abuse_rate'] = bot_abuse_rate
                audit['bot_row_count'] = int(bot_mask.sum())
                if bot_abuse_rate >= 0.99:
                    audit['warnings'].append(
                        "Rows with user_agent='Bot' are almost perfectly aligned with the abuse label."
                    )

        if 'status_code' in df.columns and TARGET_COLUMN in df.columns:
            unauthorized_mask = df['status_code'] == 401
            if unauthorized_mask.any():
                unauthorized_abuse_rate = float(df.loc[unauthorized_mask, TARGET_COLUMN].mean())
                audit['status_401_abuse_rate'] = unauthorized_abuse_rate
                audit['status_401_count'] = int(unauthorized_mask.sum())
                if unauthorized_abuse_rate >= 0.8:
                    audit['warnings'].append(
                        "status_code=401 has a very high abuse rate and may be a direct proxy for the label."
                    )

        return audit

    def save_audit_report(self):
        """Persist label audit output for later review."""
        with open(LABEL_AUDIT_FILE, 'w', encoding='utf-8') as audit_file:
            json.dump(self.audit_report, audit_file, indent=2)
        print(f"  Saved label audit report")
        
    def initialize_models(self):
        """Initialize ML models with configuration"""
        print("\n" + "="*60)
        print("INITIALIZING MODELS")
        print("="*60)
        
        self.models = {
            'random_forest': RandomForestClassifier(**MODEL_CONFIG['random_forest']),
            'xgboost': XGBClassifier(**MODEL_CONFIG['xgboost'], eval_metric='logloss'),
            'gradient_boosting': GradientBoostingClassifier(**MODEL_CONFIG['gradient_boosting'])
        }
        
        for name in self.models.keys():
            print(f"  Initialized {name}")
        
        print("="*60)
    
    def train_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray,
                   X_test: np.ndarray, y_test: np.ndarray):
        """Train a single model"""
        print(f"\n{'='*60}")
        print(f"TRAINING: {model_name.upper()}")
        print(f"{'='*60}")
        
        model = self.models[model_name]
        
        # Train
        print("  - Fitting model...")
        model.fit(X_train, y_train)
        
        # Predict
        print("  - Making predictions...")
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        print("  - Calculating metrics...")
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_pred_proba)
        }
        
        self.metrics[model_name] = metrics
        
        # Print results
        print(f"\n  Results:")
        print(f"    • Accuracy:  {metrics['accuracy']:.4f}")
        print(f"    • Precision: {metrics['precision']:.4f}")
        print(f"    • Recall:    {metrics['recall']:.4f}")
        print(f"    • F1-Score:  {metrics['f1_score']:.4f}")
        print(f"    • AUC-ROC:   {metrics['auc_roc']:.4f}")
        
        print(f"\n  - Holdout evaluation uses unseen data only")
        
        print(f"{'='*60}")
        
        return model, metrics
    
    def train_all_models(self):
        """Train all models"""
        print("\n" + "="*70)
        print("STARTING MODEL TRAINING PIPELINE")
        print("="*70)
        
        # Load raw data and audit label quality
        print("\n[Step 1] Loading raw data...")
        df = self.preprocessor.load_data()
        self.audit_report = self.audit_labels(df)
        self.save_audit_report()
        if self.audit_report.get('warnings'):
            print("  - Label audit warnings:")
            for warning in self.audit_report['warnings']:
                print(f"    WARNING: {warning}")
        
        # Split raw data before fitting preprocessing artifacts
        print(f"\n[Step 2] Creating {HOLDOUT_STRATEGY}-based holdout split...")
        train_df, test_df, self.holdout_metadata = create_holdout_split(
            df,
            test_size=TRAIN_TEST_SPLIT,
            strategy=HOLDOUT_STRATEGY,
            target_column=TARGET_COLUMN,
            timestamp_column=HOLDOUT_TIMESTAMP_COLUMN,
            id_column=HOLDOUT_ID_COLUMN,
            random_state=RANDOM_STATE
        )
        print(f"  - Strategy used: {self.holdout_metadata.get('strategy_used', HOLDOUT_STRATEGY)}")
        print(f"  - Training set: {len(train_df)} samples")
        print(f"  - Holdout set: {len(test_df)} samples")
        if self.holdout_metadata.get('holdout_start_timestamp'):
            print(f"  - Holdout starts at: {self.holdout_metadata['holdout_start_timestamp']}")

        # Fit preprocessing on train only and transform holdout separately
        print(f"\n[Step 3] Fitting preprocessing on train set only...")
        X_train, y_train = self.preprocessor.fit_transform(train_df)
        X_test, y_test = self.preprocessor.transform(test_df)
        
        # Initialize models
        print(f"\n[Step 4] Initializing models...")
        self.initialize_models()
        
        # Train each model
        print(f"\n[Step 5] Training models...")
        for model_name in self.models.keys():
            self.train_model(model_name, X_train, y_train, X_test, y_test)
        
        # Save models and preprocessor
        print(f"\n[Step 6] Saving models...")
        self.save_all()
        
        # Print summary
        self.print_summary()
        
        print("\n" + "="*70)
        print("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70 + "\n")
    
    def save_all(self):
        """Save all models and preprocessor"""
        # Save models
        for model_name, model in self.models.items():
            joblib.dump(model, MODEL_FILES[model_name])
            print(f"  Saved {model_name} model")
        
        # Save preprocessor
        self.preprocessor.save_preprocessor()

        # Save holdout metadata
        joblib.dump(self.holdout_metadata, HOLDOUT_METADATA_FILE)
        print(f"  Saved holdout metadata")
        
        # Save metrics
        metrics_file = MODEL_DIR / 'metrics.joblib'
        joblib.dump(self.metrics, metrics_file)
        print(f"  Saved metrics")
    
    def print_summary(self):
        """Print training summary"""
        print("\n" + "="*70)
        print("MODEL PERFORMANCE SUMMARY")
        print("="*70)
        print(f"\nHoldout Strategy: {self.holdout_metadata.get('strategy_used', HOLDOUT_STRATEGY)}")
        if self.audit_report.get('warnings'):
            print("Label Audit Warnings:")
            for warning in self.audit_report['warnings']:
                print(f"  • {warning}")
        print(f"\n{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-"*70)
        
        for model_name, metrics in self.metrics.items():
            print(f"{model_name:<20} "
                  f"{metrics['accuracy']:<12.4f} "
                  f"{metrics['precision']:<12.4f} "
                  f"{metrics['recall']:<12.4f} "
                  f"{metrics['f1_score']:<12.4f}")
        
        # Find best model
        best_model = max(self.metrics.items(), key=lambda x: x[1]['f1_score'])
        print("-"*70)
        print(f"\nBest Model: {best_model[0].upper()} (F1-Score: {best_model[1]['f1_score']:.4f})")
        print("="*70)

def main():
    """Main training function"""
    # Create trainer
    trainer = ModelTrainer()
    
    # Train all models
    trainer.train_all_models()
    
    print("\nNext Steps:")
    print("   1. Start the API server: python backend/app.py")
    print("   2. Open the frontend: Open frontend/index.html in browser")
    print("   3. Test predictions using the web interface\n")

if __name__ == "__main__":
    main()
