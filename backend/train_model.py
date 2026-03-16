"""
Model Training Script for API Abuse Risk Scoring System
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_preprocessing import DataPreprocessor
from utils import get_model_metrics_summary

class ModelTrainer:
    """Train and manage multiple ML models"""
    
    def __init__(self):
        self.models = {}
        self.metrics = {}
        self.preprocessor = DataPreprocessor()
        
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
            print(f"  ✓ Initialized {name}")
        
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
        
        # Cross-validation
        print(f"\n  - Running 5-fold cross-validation...")
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1')
        print(f"    • CV F1-Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        print(f"{'='*60}")
        
        return model, metrics
    
    def train_all_models(self):
        """Train all models"""
        print("\n" + "="*70)
        print("STARTING MODEL TRAINING PIPELINE")
        print("="*70)
        
        # Load and preprocess data
        print("\n[Step 1] Loading and preprocessing data...")
        df = self.preprocessor.load_data()
        X, y = self.preprocessor.preprocess(df, fit=True)
        
        # Split data
        print(f"\n[Step 2] Splitting data (train: {int((1-TRAIN_TEST_SPLIT)*100)}%, test: {int(TRAIN_TEST_SPLIT*100)}%)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TRAIN_TEST_SPLIT, random_state=RANDOM_STATE, stratify=y
        )
        print(f"  - Training set: {X_train.shape[0]} samples")
        print(f"  - Test set: {X_test.shape[0]} samples")
        
        # Initialize models
        print(f"\n[Step 3] Initializing models...")
        self.initialize_models()
        
        # Train each model
        print(f"\n[Step 4] Training models...")
        for model_name in self.models.keys():
            self.train_model(model_name, X_train, y_train, X_test, y_test)
        
        # Save models and preprocessor
        print(f"\n[Step 5] Saving models...")
        self.save_all()
        
        # Print summary
        self.print_summary()
        
        print("\n" + "="*70)
        print("✓ TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70 + "\n")
    
    def save_all(self):
        """Save all models and preprocessor"""
        # Save models
        for model_name, model in self.models.items():
            joblib.dump(model, MODEL_FILES[model_name])
            print(f"  ✓ Saved {model_name} model")
        
        # Save preprocessor
        self.preprocessor.save_preprocessor()
        
        # Save metrics
        metrics_file = MODEL_DIR / 'metrics.joblib'
        joblib.dump(self.metrics, metrics_file)
        print(f"  ✓ Saved metrics")
    
    def print_summary(self):
        """Print training summary"""
        print("\n" + "="*70)
        print("MODEL PERFORMANCE SUMMARY")
        print("="*70)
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
        print(f"\n🏆 Best Model: {best_model[0].upper()} (F1-Score: {best_model[1]['f1_score']:.4f})")
        print("="*70)

def main():
    """Main training function"""
    # Create trainer
    trainer = ModelTrainer()
    
    # Train all models
    trainer.train_all_models()
    
    print("\n💡 Next Steps:")
    print("   1. Start the API server: python backend/app.py")
    print("   2. Open the frontend: Open frontend/index.html in browser")
    print("   3. Test predictions using the web interface\n")

if __name__ == "__main__":
    main()
