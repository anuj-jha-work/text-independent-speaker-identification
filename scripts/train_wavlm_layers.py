"""Compare WavLM layers / pooling strategies for speaker ID (improvement D).

Reads data/features/wavlm_layers/wavlm_layers.npz (from
extract_wavlm_layers.py) and evaluates a fixed StandardScaler + RBF SVM on:
  * each single layer (mean pooling)
  * the best single layer with mean+std pooling
  * uniform average of all layers, and of the top-k layers

Selection uses 3-fold CV on the TRAINING set only; the test set is scored
once for the chosen configuration so the reported accuracy stays unbiased.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = ROOT / "data" / "features" / "wavlm_layers" / "wavlm_layers.npz"
OUTPUT_DIR = ROOT / "results" / "wavlm_layers"


def make_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10, gamma="scale")),
    ])


def cv_score(X, y, cv, groups):
    return float(cross_val_score(make_model(), X, y, cv=cv, groups=groups, n_jobs=-1).mean())


def main():
    data = np.load(FEATURES_PATH, allow_pickle=False)
    X_mean = data["X_mean"].astype(np.float32)
    X_std = data["X_std"].astype(np.float32)
    y = data["y"].astype(str)
    split = data["split"].astype(str)
    audio_paths = data["audio_paths"].astype(str)
    video_ids = np.array([Path(p).parent.name for p in audio_paths])

    train = split == "train"
    test = split == "test"
    y_train, y_test = y[train], y[test]
    groups_train = video_ids[train]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)

    num_layers = X_mean.shape[1]
    print(f"Recordings: {len(y)} | train {train.sum()} | test {test.sum()}")
    print(f"Unique train videos: {len(np.unique(groups_train))}")
    print(f"Layers: {num_layers}\n")

    results = []

    # 1. Each layer individually (mean pooling).
    for layer in range(num_layers):
        score = cv_score(X_mean[train, layer], y_train, cv, groups_train)
        results.append({"config": f"layer_{layer}_mean", "cv_acc": score})
        print(f"layer {layer:2d} mean      CV acc = {score:.4f}", flush=True)

    layer_scores = np.array([r["cv_acc"] for r in results])
    ranked = np.argsort(layer_scores)[::-1]
    best_layer = int(ranked[0])

    # 2. Best layer with mean + std pooling.
    def mean_std(layer, mask):
        return np.hstack([X_mean[mask, layer], X_std[mask, layer]])

    score = cv_score(mean_std(best_layer, train), y_train, cv, groups_train)
    results.append({"config": f"layer_{best_layer}_mean_std", "cv_acc": score})
    print(f"layer {best_layer:2d} mean+std  CV acc = {score:.4f}")

    # 3. Average of all layers and of the top-k layers.
    for k in (3, 5, num_layers):
        layers = sorted(ranked[:k].tolist())
        X_avg = X_mean[:, layers].mean(axis=1)
        score = cv_score(X_avg[train], y_train, cv, groups_train)
        results.append({"config": f"avg_top{k}_{layers}", "cv_acc": score})
        print(f"avg top-{k:<2d} {layers}  CV acc = {score:.4f}")

    # Pick the best configuration on CV, then score it once on test.
    best = max(results, key=lambda r: r["cv_acc"])
    name = best["config"]
    if name.endswith("_mean_std"):
        build = lambda m: mean_std(best_layer, m)
    elif name.startswith("avg_top"):
        k = int(name.split("_")[1][3:])
        layers = sorted(ranked[:k].tolist())
        build = lambda m: X_mean[m][:, layers].mean(axis=1)
    else:
        layer = int(name.split("_")[1])
        build = lambda m: X_mean[m, layer]

    model = make_model().fit(build(train), y_train)
    test_acc = float((model.predict(build(test)) == y_test).mean())

    baseline = float(
        (make_model().fit(X_mean[train, -1], y_train)
         .predict(X_mean[test, -1]) == y_test).mean()
    )

    print(f"\nBest config:           {name} (CV {best['cv_acc']:.4f})")
    print(f"Test acc (best):       {test_acc:.4f}")
    print(f"Test acc (last layer): {baseline:.4f}  <- current pipeline")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT_DIR / "layer_comparison.csv", index=False)
    with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "best_config": name,
            "best_cv_acc": best["cv_acc"],
            "best_test_acc": test_acc,
            "last_layer_test_acc": baseline,
            "layer_ranking": ranked.tolist(),
        }, f, indent=2)
    print("Saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
