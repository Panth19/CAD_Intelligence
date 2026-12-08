"""
FastAPI Backend - AI-Powered CAD Intelligence & Component Recognition Platform
=================================================================================
Exposes ingestion, processing, recognition, querying and knowledge-graph
endpoints over the processed component dataset + a live upload/process path
for new CAD files.
"""
import json
import os
import shutil
import sys
import tempfile

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(__file__))
import database
import geometry_processing as gp
import feature_detection as fd
from ml_classifier import predict_from_features, FEATURE_COLUMNS
import search_assistant

BASE = os.path.join(os.path.dirname(__file__), "..")
KG_JSON = os.path.join(BASE, "data", "processed", "knowledge_graph.json")

app = FastAPI(
    title="AI-Powered CAD Intelligence & Component Recognition Platform",
    description="Processes CAD/3D geometry, recognizes components and features, "
                "builds an engineering knowledge graph, and exposes it via API.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _feat_dict_from_geometry(gf, det):
    return {
        "volume_mm3": gf["volume_mm3"], "surface_area_mm2": gf["surface_area_mm2"],
        "bbox_length": gf["bbox_mm"]["length"], "bbox_width": gf["bbox_mm"]["width"],
        "bbox_height": gf["bbox_mm"]["height"], "aspect_ratio": gf["aspect_ratio"] or 0,
        "num_faces": gf["num_faces"], "num_edges": gf["num_edges"], "num_vertices": gf["num_vertices"],
        "curvature_mean": gf["curvature"]["mean"], "curvature_std": gf["curvature"]["std"],
        "detected_holes": det["detected_holes_topological"], "detected_planar": det["detected_planar_faces"],
        "detected_cylindrical": det["detected_cylindrical_faces"], "detected_fillets": det["detected_fillet_like_patches"],
    }


class SearchQuery(BaseModel):
    query: str


@app.get("/")
def root():
    return {
        "name": "AI-Powered CAD Intelligence & Component Recognition Platform",
        "status": "online",
        "endpoints": [
            "POST /upload-cad", "POST /process-model", "POST /recognize-component",
            "GET /components", "GET /components/{id}", "GET /assembly/{id}",
            "GET /component/{id}/features", "GET /graph", "GET /graph/{id}",
            "POST /search-engineering-data", "GET /stats",
        ],
    }


@app.get("/stats")
def stats():
    conn = database.get_conn()
    cur = conn.cursor()
    n = cur.execute("SELECT COUNT(*) c FROM components").fetchone()["c"]
    by_type = cur.execute("SELECT type, COUNT(*) c FROM components GROUP BY type ORDER BY c DESC").fetchall()
    by_assembly = cur.execute("SELECT assembly, COUNT(*) c FROM components GROUP BY assembly ORDER BY c DESC").fetchall()
    n_edges = cur.execute("SELECT COUNT(*) c FROM connections").fetchone()["c"]
    conn.close()
    return {
        "total_components": n, "total_connections": n_edges,
        "by_type": {r["type"]: r["c"] for r in by_type},
        "by_assembly": {r["assembly"]: r["c"] for r in by_assembly},
    }


@app.get("/components")
def list_components(type: str = None, assembly: str = None):
    conn = database.get_conn()
    sql = "SELECT component_id, type, assembly, volume_mm3, surface_area_mm2, detected_holes, ai_prediction, ai_confidence FROM components WHERE 1=1"
    params = []
    if type:
        sql += " AND LOWER(type) = ?"
        params.append(type.lower())
    if assembly:
        sql += " AND LOWER(assembly) = ?"
        params.append(assembly.lower())
    rows = conn.execute(sql, params).fetchall()
    conn.close()
    return {"count": len(rows), "components": [dict(r) for r in rows]}


@app.get("/components/{component_id}")
def get_component(component_id: str):
    conn = database.get_conn()
    row = conn.execute("SELECT raw_json FROM components WHERE component_id = ?", [component_id]).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail=f"Component {component_id} not found")
    return json.loads(row["raw_json"])


@app.get("/component/{component_id}/features")
def get_component_features(component_id: str):
    conn = database.get_conn()
    row = conn.execute("SELECT raw_json FROM components WHERE component_id = ?", [component_id]).fetchone()
    conn.close()
    if not row:
        raise HTTPException(status_code=404, detail=f"Component {component_id} not found")
    data = json.loads(row["raw_json"])
    return {
        "component_id": component_id,
        "geometry_features": data["geometry_features"],
        "detected_features": data["detected_features"],
        "ground_truth_features": data.get("ground_truth_features"),
    }


@app.get("/assembly/{assembly_name}")
def get_assembly(assembly_name: str):
    conn = database.get_conn()
    rows = conn.execute(
        "SELECT component_id, type, volume_mm3, detected_holes FROM components WHERE LOWER(assembly) = ?",
        [assembly_name.lower()],
    ).fetchall()
    conn.close()
    if not rows:
        raise HTTPException(status_code=404, detail=f"Assembly '{assembly_name}' not found or empty")
    return {"assembly": assembly_name, "component_count": len(rows), "components": [dict(r) for r in rows]}


@app.get("/graph")
def get_full_graph():
    if not os.path.exists(KG_JSON):
        raise HTTPException(status_code=404, detail="Knowledge graph not built yet - run knowledge_graph.py")
    with open(KG_JSON) as f:
        return json.load(f)


@app.get("/graph/{component_id}")
def get_component_subgraph(component_id: str):
    if not os.path.exists(KG_JSON):
        raise HTTPException(status_code=404, detail="Knowledge graph not built yet")
    with open(KG_JSON) as f:
        g = json.load(f)
    edges = [e for e in g["edges"] if e["source"] == component_id or e["target"] == component_id]
    node_ids = {component_id} | {e["source"] for e in edges} | {e["target"] for e in edges}
    nodes = [n for n in g["nodes"] if n["id"] in node_ids]
    return {"center": component_id, "nodes": nodes, "edges": edges}


@app.post("/process-model")
async def process_model(file: UploadFile = File(...)):
    """Run the full ingestion -> clean -> simplify -> feature-extraction ->
    feature-detection pipeline on an uploaded CAD file."""
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = gp.process(tmp_path, do_simplify=True, target_ratio=0.5)
        det = fd.detect_features(result["mesh_full"])
        return {
            "file": file.filename,
            "raw_faces": result["raw_faces"],
            "geometry_features": result["geometry_features"],
            "simplification": result["simplification"],
            "detected_features": det,
        }
    except gp.CADIngestionError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")
    finally:
        os.remove(tmp_path)


@app.post("/recognize-component")
async def recognize_component(file: UploadFile = File(...)):
    """Full pipeline + AI component-type classification for an uploaded file."""
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        result = gp.process(tmp_path, do_simplify=True, target_ratio=0.5)
        det = fd.detect_features(result["mesh_full"])
        feat_dict = _feat_dict_from_geometry(result["geometry_features"], det)
        prediction = predict_from_features(feat_dict)
        return {
            "file": file.filename,
            "prediction": prediction,
            "geometry_features": result["geometry_features"],
            "detected_features": det,
        }
    except gp.CADIngestionError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recognition failed: {e}")
    finally:
        os.remove(tmp_path)


@app.post("/upload-cad")
async def upload_cad(file: UploadFile = File(...)):
    """Ingest + validate a CAD file and store it, returning a quick validity report
    (full processing happens via /process-model or /recognize-component)."""
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        mesh = gp.ingest(tmp_path)
        return {
            "file": file.filename, "status": "valid", "format": suffix.lstrip("."),
            "num_faces": int(len(mesh.faces)), "num_vertices": int(len(mesh.vertices)),
            "is_watertight": bool(mesh.is_watertight),
        }
    except gp.CADIngestionError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        os.remove(tmp_path)


@app.post("/search-engineering-data")
def search_engineering_data(q: SearchQuery):
    conn = database.get_conn()
    result = search_assistant.query(conn, q.query)
    conn.close()
    return result
