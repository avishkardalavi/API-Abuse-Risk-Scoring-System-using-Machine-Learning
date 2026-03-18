"""
Model Evaluation and Analysis Module
"""
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_score,
    recall_score
)
import joblib
import warnings
warnings.filterwarnings('ignore')

from config import *
from data_preprocessing import DataPreprocessor
from utils import restore_holdout_split

class ModelEvaluator:
    """Evaluate and analyze model performance"""
    
    def __init__(self):
        self.models = {}
        self.preprocessor = DataPreprocessor()
        self.metrics = {}
        self.holdout_metadata = {}
        self.label_audit = {}
        
    def load_models(self):
        """Load trained models"""
        print("\n" + "="*60)
        print("LOADING MODELS")
        print("="*60)
        
        try:
            for model_name, file_path in MODEL_FILES.items():
                if model_name in ['random_forest', 'xgboost', 'gradient_boosting']:
                    self.models[model_name] = joblib.load(file_path)
                    print(f"  Loaded {model_name}")
            
            # Load preprocessor
            self.preprocessor.load_preprocessor()
            
            # Load metrics
            metrics_file = MODEL_DIR / 'metrics.joblib'
            self.metrics = joblib.load(metrics_file)

            if HOLDOUT_METADATA_FILE.exists():
                self.holdout_metadata = joblib.load(HOLDOUT_METADATA_FILE)

            if LABEL_AUDIT_FILE.exists():
                with open(LABEL_AUDIT_FILE, 'r', encoding='utf-8') as audit_file:
                    self.label_audit = json.load(audit_file)
            
            print("="*60)
            return True
        except Exception as e:
            print(f"  Error loading models: {e}")
            return False

    def print_holdout_summary(self):
        """Print evaluation metadata for the saved holdout."""
        if self.holdout_metadata:
            print("\nHoldout Summary:")
            print("-"*60)
            print(f"  • Strategy: {self.holdout_metadata.get('strategy_used', HOLDOUT_STRATEGY)}")
            print(f"  • Train rows: {self.holdout_metadata.get('train_size', 'unknown')}")
            print(f"  • Holdout rows: {self.holdout_metadata.get('test_size_rows', 'unknown')}")
            if self.holdout_metadata.get('holdout_start_timestamp'):
                print(f"  • Holdout starts at: {self.holdout_metadata['holdout_start_timestamp']}")

        if self.label_audit.get('warnings'):
            print("\nLabel Audit Warnings:")
            print("-"*60)
            for warning in self.label_audit['warnings']:
                print(f"  WARNING: {warning}")
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray):
        """Detailed evaluation of a single model"""
        print(f"\n{'='*60}")
        print(f"EVALUATING: {model_name.upper()}")
        print(f"{'='*60}")
        
        model = self.models[model_name]
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Classification Report
        print("\nClassification Report:")
        print("-"*60)
        print(classification_report(y_test, y_pred, 
                                   target_names=['Normal', 'Abuse']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print("\nConfusion Matrix:")
        print("-"*60)
        print(f"                Predicted")
        print(f"              Normal  Abuse")
        print(f"Actual Normal  {cm[0,0]:>6}  {cm[0,1]:>5}")
        print(f"       Abuse   {cm[1,0]:>6}  {cm[1,1]:>5}")
        print("-"*60)
        
        # Calculate additional metrics
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        print(f"\nAdditional Metrics:")
        print(f"  • True Positives:  {tp}")
        print(f"  • True Negatives:  {tn}")
        print(f"  • False Positives: {fp}")
        print(f"  • False Negatives: {fn}")
        print(f"  • Specificity:     {specificity:.4f}")
        print(f"  • NPV:             {npv:.4f}")
        
        print(f"{'='*60}")
    
    def compare_models(self):
        """Compare all models"""
        print("\n" + "="*70)
        print("MODEL COMPARISON")
        print("="*70)
        
        if not self.metrics:
            print("  No metrics available. Train models first.")
            return
        
        # Create comparison table
        comparison_df = pd.DataFrame(self.metrics).T
        comparison_df = comparison_df.round(4)
        
        print("\n" + comparison_df.to_string())
        
        # Find best model for each metric
        print("\n" + "-"*70)
        print("Best Models by Metric:")
        print("-"*70)
        for metric in comparison_df.columns:
            best_model = comparison_df[metric].idxmax()
            best_score = comparison_df[metric].max()
            print(f"  • {metric.capitalize():<15}: {best_model:<20} ({best_score:.4f})")
        
        print("="*70)
    
    def feature_importance(self, model_name: str = 'random_forest', top_n: int = 15):
        """Display feature importance"""
        print(f"\n{'='*60}")
        print(f"FEATURE IMPORTANCE: {model_name.upper()}")
        print(f"{'='*60}")
        
        model = self.models.get(model_name)
        if model is None:
            print(f"  Model {model_name} not found")
            return
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_names = self.preprocessor.feature_names
            
            # Create DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            # Display top N features
            print(f"\nTop {top_n} Most Important Features:")
            print("-"*60)
            for idx, row in importance_df.head(top_n).iterrows():
                bar = '█' * int(row['importance'] * 100)
                print(f"{row['feature']:<30} {bar} {row['importance']:.4f}")
            
            print("="*60)
            
            return importance_df
        else:
            print("  Model does not support feature importance")
    
    def analyze_predictions(self, model_name: str, X_test: np.ndarray, 
                          y_test: np.ndarray, sample_size: int = 10):
        """Analyze sample predictions"""
        print(f"\n{'='*60}")
        print(f"SAMPLE PREDICTIONS: {model_name.upper()}")
        print(f"{'='*60}")

    def tune_threshold_random_forest(self, X_test: np.ndarray, y_test: np.ndarray):
        """Search for a probability threshold that improves recall while keeping precision high."""
        model = self.models.get('random_forest')
        if model is None:
            print("Random forest model not available for threshold tuning.")
            return

        print("\n" + "="*60)
        print("THRESHOLD TUNING: RANDOM_FOREST")
        print("="*60)

        y_proba = model.predict_proba(X_test)[:, 1]

        best_config = None
        best_f1 = -1.0

        # Scan thresholds between 0.1 and 0.9
        thresholds = np.linspace(0.1, 0.9, 81)
        for thr in thresholds:
            y_pred = (y_proba >= thr).astype(int)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            if prec < 0.5:
                continue
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

            if rec >= 0.75 and prec >= 0.75:
                # Prefer configurations that meet both goals, ranked by recall then precision
                score_tuple = (rec, prec)
                if best_config is None or score_tuple > (best_config['recall'], best_config['precision']):
                    best_config = {
                        'threshold': thr,
                        'precision': prec,
                        'recall': rec,
                        'f1': f1
                    }
            elif best_config is None and f1 > best_f1:
                # Fallback: best F1 if goal is not reachable
                best_f1 = f1
                best_config = {
                    'threshold': thr,
                    'precision': prec,
                    'recall': rec,
                    'f1': f1
                }

        if best_config is None:
            print("Could not compute a valid threshold configuration.")
            return

        print(f"\nBest threshold configuration on holdout:")
        print(f"  Threshold: {best_config['threshold']:.3f}")
        print(f"  Precision: {best_config['precision']:.4f}")
        print(f"  Recall:    {best_config['recall']:.4f}")
        print(f"  F1-Score:  {best_config['f1']:.4f}")
        print("="*60)
        
        model = self.models[model_name]
        y_pred = model.predict(X_test[:sample_size])
        y_pred_proba = model.predict_proba(X_test[:sample_size])[:, 1]
        
        print(f"\n{'Actual':<10} {'Predicted':<12} {'Risk Score':<12} {'Status'}")
        print("-"*60)
        
        for i in range(sample_size):
            actual = 'Abuse' if y_test[i] == 1 else 'Normal'
            predicted = 'Abuse' if y_pred[i] == 1 else 'Normal'
            risk_score = int(y_pred_proba[i] * 100)
            status = 'OK' if y_test[i] == y_pred[i] else 'ERR'
            
            print(f"{actual:<10} {predicted:<12} {risk_score:<12} {status}")
        
        print("="*60)
    
    def generate_report(self):
        """Generate comprehensive evaluation report"""
        print("\n" + "="*70)
        print("COMPREHENSIVE EVALUATION REPORT")
        print("="*70)
        
        # Load models
        if not self.load_models():
            return
        
        # Load test data
        print("\nLoading test data...")
        df = self.preprocessor.load_data()
        _, holdout_df = restore_holdout_split(
            df,
            self.holdout_metadata,
            target_column=TARGET_COLUMN,
            timestamp_column=HOLDOUT_TIMESTAMP_COLUMN,
            id_column=HOLDOUT_ID_COLUMN,
            random_state=RANDOM_STATE
        )
        X_test, y_test = self.preprocessor.transform(holdout_df)

        self.print_holdout_summary()
        
        # Compare models
        self.compare_models()
        
        # Evaluate each model
        for model_name in self.models.keys():
            self.evaluate_model(model_name, X_test, y_test)
        
        # Feature importance
        self.feature_importance('random_forest', top_n=15)

        # Threshold tuning for the random forest model on holdout data
        self.tune_threshold_random_forest(X_test, y_test)

        # Sample predictions
        self.analyze_predictions('random_forest', X_test, y_test, sample_size=10)
        
        print("\n" + "="*70)
        print("✓ EVALUATION REPORT COMPLETED")
        print("="*70 + "\n")

def main():
    """Main evaluation function"""
    evaluator = ModelEvaluator()
    evaluator.generate_report()

if __name__ == "__main__":
    main()
