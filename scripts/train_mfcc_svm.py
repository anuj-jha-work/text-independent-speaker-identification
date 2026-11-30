
from pathlib import Path
from typing import Any, cast
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# SVC(probability=True) is deprecated in sklearn 1.9 but still works until
# 1.11. The suggested CalibratedClassifierCV replacement lowered accuracy in
# our tests, so we keep probability=True and silence the notice.
warnings.filterwarnings(
    "ignore", message=".*`probability` parameter was deprecated.*",
    category=FutureWarning,
)

# sklearn's type stubs declare zero_division as str, but 0 is a valid value
# (score undefined classes as 0 without warning). Any keeps Pyright quiet.
ZERO_DIVISION: Any = 0

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FEATURE_PATH = (
    PROJECT_ROOT / "data" / "features" / "mfcc_features.npz"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "mfcc_svm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not FEATURE_PATH.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURE_PATH}"
        )

    # Load cached MFCC features and their original split labels.
    data = np.load(FEATURE_PATH, allow_pickle=False)

    X = data["X"]
    y = data["y"].astype(str)
    splits = data["split"].astype(str)
    audio_paths = data["audio_paths"].astype(str)

    print("Loaded feature matrix:", X.shape)
    print("Unique speakers:", len(np.unique(y)))
    print("Split counts:")
    print(pd.Series(splits).value_counts().to_string())

    # Use the existing split from the candidate manifest.
    train_mask = splits == "train"
    test_mask = splits == "test"

    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            "Both train and test recordings must be present."
        )

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    # Confirm every test speaker also occurs in training.
    train_speakers = set(y_train)
    test_speakers = set(y_test)

    if train_speakers != test_speakers:
        raise ValueError(
            "Train/test speaker sets differ. "
            f"Missing from train: {sorted(test_speakers - train_speakers)}; "
            f"Missing from test: {sorted(train_speakers - test_speakers)}"
        )

    print("\nTraining recordings:", len(y_train))
    print("Testing recordings:", len(y_test))
    print("Speakers in each split:", len(train_speakers))

    # Base pipeline without hyperparameters fixed - GridSearchCV will tune C
    # and gamma over the 160-dim feature space. The search runs without
    # probability=True (Platt scaling adds an internal CV per fit and does not
    # change predict() decisions); the final refit enables it for the app.
    base_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=42
        )),
    ])

    param_grid = {
        "svm__C":     [0.1, 1, 10, 100],
        "svm__gamma": ["scale", "auto", 1e-3, 1e-4],
    }

    print("\nRunning GridSearchCV (cv=3, 16 combinations)...")
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_cv_score = grid_search.best_score_
    print(f"Best params:    {best_params}")
    print(f"Best CV score:  {best_cv_score:.4f}")

    print("\nRefitting best MFCC + SVM with probability=True...")
    model = cast(Pipeline, clone(grid_search.best_estimator_))
    model.set_params(svm__probability=True)
    model.fit(X_train, y_train)

    print("\nPredicting test speakers...")
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=ZERO_DIVISION
    )

    report = classification_report(
        y_test,
        predictions,
        labels=sorted(train_speakers),
        zero_division=ZERO_DIVISION,
        output_dict=True
    )

    print("\n===== MFCC + SVM RESULTS =====")
    print(f"Test accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro-F1:      {macro_f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=ZERO_DIVISION))

    # Save the trained pipeline, including its fitted scaler.
    model_path = OUTPUT_DIR / "mfcc_svm_model.joblib"
    joblib.dump(model, model_path)

    # Save individual test predictions for later error analysis.
    predictions_path = OUTPUT_DIR / "test_predictions.csv"
    pd.DataFrame({
        "audio_path": audio_paths[test_mask],
        "true_speaker": y_test,
        "predicted_speaker": predictions,
        "correct": y_test == predictions,
    }).to_csv(predictions_path, index=False)

    # Save summary metrics and per-speaker scores.
    metrics = {
        "model": "MFCC + StandardScaler + RBF SVM",
        "feature_file": str(FEATURE_PATH),
        "feature_count": int(X.shape[1]),
        "recordings_total": int(len(y)),
        "recordings_train": int(train_mask.sum()),
        "recordings_test": int(test_mask.sum()),
        "speaker_count": int(len(train_speakers)),
        "best_params": best_params,
        "best_cv_score": float(best_cv_score),
        "test_accuracy": float(accuracy),
        "test_macro_f1": float(macro_f1),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=sorted(train_speakers)
        ).tolist(),
        "speaker_label_order": sorted(train_speakers),
    }

    metrics_path = OUTPUT_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print("\nSaved model:", model_path)
    print("Saved predictions:", predictions_path)
    print("Saved metrics:", metrics_path)


if __name__ == "__main__":
    main()
