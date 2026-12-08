"""
Structured Engineering Database
==================================
SQLite-backed store for processed components. Populated from the pipeline
output; queried by the FastAPI layer and the natural-language search engine.
"""
import json
import os
import sqlite3

BASE = os.path.join(os.path.dirname(__file__), "..")
DB_PATH = os.path.join(BASE, "data", "processed", "engineering.db")
DATASET_PATH = os.path.join(BASE, "data", "processed", "components_dataset.json")

SCHEMA = """
CREATE TABLE IF NOT EXISTS components (
    component_id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    assembly TEXT NOT NULL,
    file TEXT NOT NULL,
    volume_mm3 REAL, surface_area_mm2 REAL,
    bbox_length REAL, bbox_width REAL, bbox_height REAL,
    aspect_ratio REAL, num_faces INTEGER, num_edges INTEGER, num_vertices INTEGER,
    is_watertight INTEGER,
    detected_holes INTEGER, detected_planar INTEGER, detected_cylindrical INTEGER,
    detected_fillets INTEGER, detected_chamfers INTEGER,
    ai_prediction TEXT, ai_confidence REAL,
    raw_json TEXT
);
CREATE TABLE IF NOT EXISTS connections (
    source TEXT, target TEXT, relation TEXT
);
"""


def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(rebuild=True):
    if rebuild and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = get_conn()
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def populate():
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    from ml_classifier import predict_from_features, FEATURE_COLUMNS

    with open(DATASET_PATH) as f:
        components = json.load(f)
    assembly_path = os.path.join(BASE, "data", "processed", "assembly_structure.json")
    with open(assembly_path) as f:
        assembly_data = json.load(f)

    conn = init_db(rebuild=True)
    cur = conn.cursor()
    for c in components:
        gf = c["geometry_features"]
        det = c["detected_features"]
        feat_dict = {
            "volume_mm3": gf["volume_mm3"], "surface_area_mm2": gf["surface_area_mm2"],
            "bbox_length": gf["bbox_mm"]["length"], "bbox_width": gf["bbox_mm"]["width"],
            "bbox_height": gf["bbox_mm"]["height"], "aspect_ratio": gf["aspect_ratio"] or 0,
            "num_faces": gf["num_faces"], "num_edges": gf["num_edges"], "num_vertices": gf["num_vertices"],
            "curvature_mean": gf["curvature"]["mean"], "curvature_std": gf["curvature"]["std"],
            "detected_holes": det["detected_holes_topological"], "detected_planar": det["detected_planar_faces"],
            "detected_cylindrical": det["detected_cylindrical_faces"], "detected_fillets": det["detected_fillet_like_patches"],
        }
        try:
            pred = predict_from_features(feat_dict)
            ai_pred, ai_conf = pred["prediction"], pred["confidence"]
        except Exception:
            ai_pred, ai_conf = None, None

        cur.execute(
            """INSERT INTO components VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                c["component_id"], c["type"], c["assembly"], c["file"],
                gf["volume_mm3"], gf["surface_area_mm2"],
                gf["bbox_mm"]["length"], gf["bbox_mm"]["width"], gf["bbox_mm"]["height"],
                gf["aspect_ratio"], gf["num_faces"], gf["num_edges"], gf["num_vertices"],
                int(gf["is_watertight"]),
                det["detected_holes_topological"], det["detected_planar_faces"],
                det["detected_cylindrical_faces"], det["detected_fillet_like_patches"],
                det["detected_chamfer_like_patches"],
                ai_pred, ai_conf,
                json.dumps(c),
            ),
        )
    for edge in assembly_data["connections"]:
        cur.execute("INSERT INTO connections VALUES (?,?,?)", (edge["source"], edge["target"], edge["relation"]))

    conn.commit()
    n = cur.execute("SELECT COUNT(*) FROM components").fetchone()[0]
    n_edges = cur.execute("SELECT COUNT(*) FROM connections").fetchone()[0]
    conn.close()
    print(f"Database populated: {n} components, {n_edges} connections -> {DB_PATH}")


if __name__ == "__main__":
    populate()
