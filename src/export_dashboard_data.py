import json
import os
import sqlite3

import trimesh

BASE = os.path.join(os.path.dirname(__file__), "..")
PROCESSED = os.path.join(BASE, "data", "processed")

with open(os.path.join(PROCESSED, "components_dataset.json")) as f:
    components = json.load(f)
with open(os.path.join(PROCESSED, "assembly_structure.json")) as f:
    assembly_data = json.load(f)
with open(os.path.join(PROCESSED, "knowledge_graph.json")) as f:
    kg = json.load(f)
with open(os.path.join(BASE, "outputs", "ml_evaluation_report.json")) as f:
    ml_report = json.load(f)

conn = sqlite3.connect(os.path.join(PROCESSED, "engineering.db"))
conn.row_factory = sqlite3.Row
predictions = {r["component_id"]: {"prediction": r["ai_prediction"], "confidence": r["ai_confidence"]}
               for r in conn.execute("SELECT component_id, ai_prediction, ai_confidence FROM components")}
conn.close()

def load_mesh(filename):
    """Vertices and faces of the actual STL, for the dashboard's 3D viewer."""
    mesh = trimesh.load(os.path.join(PROCESSED, "..", "cad_models", filename))
    return {"v": mesh.vertices.round(2).tolist(), "f": mesh.faces.tolist()}


dashboard_components = []
for c in components:
    gf = c["geometry_features"]
    det = c["detected_features"]
    pred = predictions.get(c["component_id"], {})
    dashboard_components.append({
        "mesh": load_mesh(c["file"]),
        "id": c["component_id"], "type": c["type"], "assembly": c["assembly"], "file": c["file"],
        "volume": gf["volume_mm3"], "area": gf["surface_area_mm2"],
        "bbox": gf["bbox_mm"], "faces": gf["num_faces"], "edges": gf["num_edges"],
        "vertices": gf["num_vertices"], "watertight": gf["is_watertight"],
        "simplification": c["simplification"],
        "detected": det, "ground_truth": c["ground_truth_features"],
        "prediction": pred.get("prediction"), "confidence": pred.get("confidence"),
    })

graph_nodes = [{"id": n["id"], "type": n.get("node_type"), "label": n.get("label")} for n in kg["nodes"]]
graph_edges = [{"source": e["source"], "target": e["target"], "relation": e.get("relation")} for e in kg["edges"]]

output = {
    "components": dashboard_components,
    "assembly_tree": assembly_data["assembly_tree"],
    "connections": assembly_data["connections"],
    "graph": {"nodes": graph_nodes, "edges": graph_edges},
    "ml_report": {
        "n_samples": ml_report["n_samples"], "n_train": ml_report["n_train"], "n_test": ml_report["n_test"],
        "test_accuracy": ml_report["test_accuracy"],
        "cv_accuracy_mean": ml_report["cross_val_accuracy_mean"],
        "cv_accuracy_std": ml_report["cross_val_accuracy_std"],
        "cv_scores": ml_report["cross_val_scores"],
        "classes": ml_report["classes"],
        "confusion_matrix": ml_report["confusion_matrix"],
        "feature_importances": ml_report["feature_importances"],
    },
}

out_path = os.path.join(BASE, "outputs", "dashboard_data.json")
with open(out_path, "w") as f:
    json.dump(output, f)
print(f"Dashboard dataset -> {out_path}  ({os.path.getsize(out_path)/1024:.1f} KB)")
