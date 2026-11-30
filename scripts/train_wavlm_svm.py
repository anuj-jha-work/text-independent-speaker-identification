
from pathlib import Path
from typing import Any, cast
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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

LAYER_INDEX = 5

ROOT = Path(__file__).resolve().parent.parent

FEATURES_PATH = (
    ROOT / "data" / "features" / "wavlm_layers"
    / "wavlm_layers.npz"
)
OUTPUT_DIR = ROOT / "results" / "wavlm_svm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not FEATURES_PATH.is_file():
        raise FileNotFoundError(f"Features not found: {FEATURES_PATH}")

    data = np.load(FEATURES_PATH, allow_pickle=False)

    # Use Layer 5 mean pooling (optimal layer discovered via video-disjoint CV)
    X_all_layers = data["X_mean"].astype(np.float32)
    X = X_all_layers[:, LAYER_INDEX]
    y = data["y"].astype(str)
    split = data["split"].astype(str)
    audio_paths = data["audio_paths"].astype(str)
    video_ids = np.array([Path(p).parent.name for p in audio_paths])

    print("WavLM Selected Layer:", LAYER_INDEX)
    print("Feature matrix:", X.shape)
    print("Total recordings:", len(y))
    print("Unique speakers:", len(np.unique(y)))
    print("Non-finite values:", int((~np.isfinite(X)).sum()))

    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains NaN or infinity.")

    train_mask = split == "train"
    test_mask = split == "test"

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]
    groups_train = video_ids[train_mask]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing split is empty.")

    if set(y_train) != set(y_test):
        raise ValueError("Train/test speaker classes do not match.")

    print("Training recordings:", len(X_train))
    print("Testing recordings:", len(X_test))
    print("Training speakers:", len(np.unique(y_train)))
    print("Testing speakers:", len(np.unique(y_test)))
    print("Training unique videos:", len(np.unique(groups_train)))

    # Standardization is fitted only on the training data (inside each fold).
    # StratifiedGroupKFold ensures video sessions are disjoint across CV folds.
    base_model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", random_state=42)),
    ])

    param_grid = {
        "svm__C": [1, 10, 100],
        "svm__gamma": ["scale", 1e-3, 1e-4],
        "svm__class_weight": [None, "balanced"],
    }

    print("\nRunning GridSearchCV with StratifiedGroupKFold (cv=3, 18 combinations)...")
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        base_model,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        verbose=1,
    )
    grid_search.fit(X_train, y_train, groups=groups_train)

    best_params = grid_search.best_params_
    best_cv_score = grid_search.best_score_
    print(f"Best params:    {best_params}")
    print(f"Best CV score:  {best_cv_score:.4f}")

    # Refit the best configuration with probability=True so the app can
    # show confidence scores via predict_proba().
    print("\nRefitting best WavLM Layer 5 + SVM with probability=True...")
    model = cast(Pipeline, clone(grid_search.best_estimator_))
    model.set_params(svm__probability=True)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=ZERO_DIVISION,
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=ZERO_DIVISION,
    )

    print("\n--- WavLM + SVM Results ---")
    print(f"Test accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro-F1: {macro_f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=ZERO_DIVISION))

    joblib.dump(model, OUTPUT_DIR / "wavlm_svm_model.joblib")

    pd.DataFrame({
        "audio_path": audio_paths[test_mask],
        "true_speaker": y_test,
        "predicted_speaker": predictions,
        "correct": y_test == predictions,
    }).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    labels = sorted(np.unique(y))
    matrix = confusion_matrix(y_test, predictions, labels=labels)

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    metrics = {
        "model": "WavLM-base-plus layer 5 mean pooling + RBF SVM",
        "selected_layer": LAYER_INDEX,
        "feature_dimensions": int(X.shape[1]),
        "total_recordings": int(len(y)),
        "train_recordings": int(train_mask.sum()),
        "test_recordings": int(test_mask.sum()),
        "speakers": int(len(np.unique(y))),
        "best_params": best_params,
        "best_cv_score": float(best_cv_score),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "classification_report": report,
    }

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved model and evaluation results to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
