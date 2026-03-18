"""
Standalone script to analyze feature importance and tune the decision threshold
for the random forest model on the saved holdout set.
"""
import numpy as np
import joblib

from config import MODEL_DIR, MODEL_FILES, HOLDOUT_METADATA_FILE, TARGET_COLUMN, HOLDOUT_TIMESTAMP_COLUMN, HOLDOUT_ID_COLUMN, RANDOM_STATE
from data_preprocessing import DataPreprocessor
from utils import restore_holdout_split
from sklearn.metrics import precision_score, recall_score


def main():
    print("\n" + "=" * 70)
    print("RANDOM FOREST FEATURE IMPORTANCE AND THRESHOLD TUNING")
    print("=" * 70)

    # Load full dataset and reconstruct holdout
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data()

    if HOLDOUT_METADATA_FILE.exists():
        holdout_metadata = joblib.load(HOLDOUT_METADATA_FILE)
    else:
        holdout_metadata = {}

    _, holdout_df = restore_holdout_split(
        df,
        holdout_metadata,
        target_column=TARGET_COLUMN,
        timestamp_column=HOLDOUT_TIMESTAMP_COLUMN,
        id_column=HOLDOUT_ID_COLUMN,
        random_state=RANDOM_STATE,
    )

    # Use saved preprocessing artifacts
    if not preprocessor.load_preprocessor():
        print("Could not load preprocessor artifacts; run training first.")
        return

    X_test, y_test = preprocessor.transform(holdout_df)

    # Load random forest model
    rf_model = joblib.load(MODEL_FILES["random_forest"])

    # Feature importance
    if hasattr(rf_model, "feature_importances_"):
        importances = rf_model.feature_importances_
        feature_names = preprocessor.feature_names

        print("\nTop 15 features by importance:")
        print("-" * 60)
        pairs = sorted(
            zip(feature_names, importances), key=lambda x: x[1], reverse=True
        )
        for name, imp in pairs[:15]:
            print(f"{name:<30} {imp:.4f}")

    # Threshold tuning
    print("\n" + "-" * 60)
    print("Searching decision thresholds (goal: recall>=0.75, precision>=0.75)")
    print("-" * 60)

    y_proba = rf_model.predict_proba(X_test)[:, 1]

    best_config = None
    best_f1 = -1.0

    thresholds = np.linspace(0.1, 0.9, 81)
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        if prec < 0.5:
            continue
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        if rec >= 0.75 and prec >= 0.75:
            score_tuple = (rec, prec)
            if best_config is None or score_tuple > (
                best_config["recall"],
                best_config["precision"],
            ):
                best_config = {
                    "threshold": thr,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                }
        elif best_config is None and f1 > best_f1:
            best_f1 = f1
            best_config = {
                "threshold": thr,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }

    if best_config is None:
        print("Could not compute a valid threshold configuration.")
        return

    print("\nBest threshold configuration on holdout:")
    print(f"  Threshold: {best_config['threshold']:.3f}")
    print(f"  Precision: {best_config['precision']:.4f}")
    print(f"  Recall:    {best_config['recall']:.4f}")
    print(f"  F1-Score:  {best_config['f1']:.4f}")

    print("\n" + "=" * 70)
    print("THRESHOLD TUNING COMPLETED")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

