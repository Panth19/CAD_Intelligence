"""
AI Component Recognition
==========================
Level 1 model: classical ML (Random Forest) trained on engineered geometric
features (volume, surface area, bbox dims, face/edge/vertex counts,
curvature stats, detected feature counts) to classify component type.

This mirrors the "geometry features -> Random Forest / XGBoost" baseline
approach: a defensible, explainable first model before moving to
point-cloud / 3D deep-learning approaches.
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

BASE = os.path.join(os.path.dirname(__file__), "..")
DATASET_PATH = os.path.join(BASE, "data", "processed", "components_dataset.json")
MODEL_PATH = os.path.join(BASE, "models", "component_classifier.joblib")
LABEL_ENCODER_PATH = os.path.join(BASE, "models", "label_encoder.joblib")
REPORT_PATH = os.path.join(BASE, "outputs", "ml_evaluation_report.json")

FEATURE_COLUMNS = [
    "volume_mm3", "surface_area_mm2", "bbox_length", "bbox_width", "bbox_height",
    "aspect_ratio", "num_faces", "num_edges", "num_vertices",
    "curvature_mean", "curvature_std",
    "detected_holes", "detected_planar", "detected_cylindrical", "detected_fillets",
]


def load_dataframe() -> pd.DataFrame:
    with open(DATASET_PATH) as f:
        data = json.load(f)
    rows = []
    for d in data:
        gf = d["geometry_features"]
        det = d["detected_features"]
        rows.append({
            "component_id": d["component_id"], "type": d["type"], "assembly": d["assembly"],
            "volume_mm3": gf["volume_mm3"], "surface_area_mm2": gf["surface_area_mm2"],
            "bbox_length": gf["bbox_mm"]["length"], "bbox_width": gf["bbox_mm"]["width"],
            "bbox_height": gf["bbox_mm"]["height"], "aspect_ratio": gf["aspect_ratio"] or 0,
            "num_faces": gf["num_faces"], "num_edges": gf["num_edges"], "num_vertices": gf["num_vertices"],
            "curvature_mean": gf["curvature"]["mean"], "curvature_std": gf["curvature"]["std"],
            "detected_holes": det["detected_holes_topological"], "detected_planar": det["detected_planar_faces"],
            "detected_cylindrical": det["detected_cylindrical_faces"], "detected_fillets": det["detected_fillet_like_patches"],
        })
    return pd.DataFrame(rows)


def train():
    df = load_dataframe()
    X = df[FEATURE_COLUMNS].values
    y_raw = df["type"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()

    cv_scores = cross_val_score(clf, X, y, cv=4)

    importances = dict(zip(FEATURE_COLUMNS, clf.feature_importances_.round(4).tolist()))
    importances = dict(sorted(importances.items(), key=lambda kv: -kv[1]))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(le, LABEL_ENCODER_PATH)

    result = {
        "n_samples": len(df), "n_train": len(X_train), "n_test": len(X_test),
        "classes": le.classes_.tolist(),
        "test_accuracy": round(float(acc), 4),
        "cross_val_accuracy_mean": round(float(cv_scores.mean()), 4),
        "cross_val_accuracy_std": round(float(cv_scores.std()), 4),
        "cross_val_scores": [round(float(s), 4) for s in cv_scores],
        "classification_report": report,
        "confusion_matrix": cm,
        "feature_importances": importances,
    }
    with open(REPORT_PATH, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Trained on {len(X_train)} samples, tested on {len(X_test)}")
    print(f"Test accuracy: {acc:.3f}  |  4-fold CV accuracy: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")
    print("Top features:", list(importances.items())[:5])
    print(f"Model -> {MODEL_PATH}")
    print(f"Report -> {REPORT_PATH}")
    return result


def predict_from_features(feature_dict: dict) -> dict:
    """Load saved model and predict component type + probabilities for a
    single new component's geometry feature dict (same schema as FEATURE_COLUMNS)."""
    clf = joblib.load(MODEL_PATH)
    le = joblib.load(LABEL_ENCODER_PATH)
    x = np.array([[feature_dict.get(c, 0) for c in FEATURE_COLUMNS]])
    probs = clf.predict_proba(x)[0]
    order = np.argsort(-probs)
    ranked = [{"type": le.classes_[i], "confidence": round(float(probs[i]) * 100, 1)} for i in order]
    return {"prediction": ranked[0]["type"], "confidence": ranked[0]["confidence"], "top_predictions": ranked[:3]}


if __name__ == "__main__":
    train()
