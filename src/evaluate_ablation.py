"""Feature ablation: does the classifier depend on absolute part size?
Uses repeated stratified 4-fold CV (20 repeats) on the synthetic dataset."""
import json
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from ml_classifier import BASE, FEATURE_COLUMNS, load_dataframe

SIZE = ["volume_mm3", "surface_area_mm2", "bbox_length", "bbox_width", "bbox_height"]


def main():
    df = load_dataframe()
    cv = RepeatedStratifiedKFold(n_splits=4, n_repeats=20, random_state=0)
    sets = {
        "all features": FEATURE_COLUMNS,
        "size only": SIZE,
        "without size": [c for c in FEATURE_COLUMNS if c not in SIZE],
    }
    results = {}
    for name, cols in sets.items():
        clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
        scores = cross_val_score(clf, df[cols].values, df["type"], cv=cv)
        results[name] = {"n_features": len(cols), "mean": round(float(scores.mean()), 4),
                         "std": round(float(scores.std()), 4)}
        print(f"{name:14s} ({len(cols):2d}): {scores.mean():.3f} +/- {scores.std():.3f}")
    with open(os.path.join(BASE, "outputs", "ablation_report.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
