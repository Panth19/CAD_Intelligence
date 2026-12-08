"""
Geometry Processing Module
===========================
Pipeline stage: Raw CAD -> validation -> cleaning -> simplification ->
geometric feature extraction -> AI-ready representation.

Supports STL / OBJ / PLY / GLB natively via trimesh. STEP/IGES ingestion
is supported when the optional `pythonocc-core` (OpenCASCADE bindings) is
installed in the environment; when it is not available (it requires a
conda/OCCT binary distribution not installable via pip), STEP files are
reported as unsupported at ingestion time rather than silently faked.
"""
import os
import numpy as np
import trimesh

try:
    import OCC  # noqa: F401
    STEP_SUPPORTED = True
except ImportError:
    STEP_SUPPORTED = False


class CADIngestionError(Exception):
    pass


def ingest(filepath: str) -> trimesh.Trimesh:
    """Load a CAD/mesh file and validate it. Raises CADIngestionError on
    unsupported formats or unrecoverable geometry."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".step", ".stp", ".iges", ".igs") and not STEP_SUPPORTED:
        raise CADIngestionError(
            f"STEP/IGES ingestion requires OpenCASCADE (pythonocc-core), which is "
            f"not installed in this environment. Supported formats here: "
            f".stl, .obj, .ply, .glb. Export '{os.path.basename(filepath)}' to STL/OBJ first."
        )
    if not os.path.exists(filepath):
        raise CADIngestionError(f"File not found: {filepath}")
    mesh = trimesh.load(filepath, force="mesh")
    if mesh is None or len(mesh.vertices) == 0:
        raise CADIngestionError(f"Could not parse geometry from {filepath}")
    return mesh


def clean(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Remove degenerate/duplicate geometry and fix winding/normals."""
    mesh = mesh.copy()
    mesh.remove_infinite_values()
    mesh.merge_vertices()
    mesh.update_faces(mesh.unique_faces())  # drop duplicate faces
    mesh.remove_unreferenced_vertices()
    try:
        mesh.fix_normals()
    except Exception:
        pass
    return mesh


def normalize(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Center geometry at the origin (does not rescale - real-world units
    such as mm are preserved for accurate engineering measurements)."""
    mesh = mesh.copy()
    mesh.apply_translation(-mesh.bounding_box.centroid)
    return mesh


def simplify(mesh: trimesh.Trimesh, target_ratio: float = 0.5, min_faces: int = 200):
    """Mesh decimation (quadric edge collapse). Returns (simplified_mesh, stats)."""
    original_faces = len(mesh.faces)
    target = max(min_faces, int(original_faces * target_ratio))
    if original_faces <= target:
        return mesh, {"original_faces": original_faces, "simplified_faces": original_faces,
                       "reduction_pct": 0.0, "method": "skipped (already below target)"}
    try:
        simplified = mesh.simplify_quadric_decimation(face_count=target)
        method = "quadric_edge_collapse"
    except Exception:
        simplified = mesh
        method = "unavailable_fallback_original"
    new_faces = len(simplified.faces)
    reduction = 100.0 * (1 - new_faces / original_faces) if original_faces else 0.0
    return simplified, {
        "original_faces": original_faces, "simplified_faces": new_faces,
        "reduction_pct": round(reduction, 1), "method": method,
    }


def extract_geometry_features(mesh: trimesh.Trimesh) -> dict:
    """Compute real engineering-relevant geometric properties."""
    bbox = mesh.bounding_box.extents  # [length, width, height] in mesh units (mm)
    try:
        volume = float(mesh.volume) if mesh.is_volume else float(abs(mesh.convex_hull.volume))
    except Exception:
        volume = 0.0
    try:
        surface_area = float(mesh.area)
    except Exception:
        surface_area = 0.0
    try:
        com = mesh.center_mass.tolist() if mesh.is_volume else mesh.centroid.tolist()
    except Exception:
        com = mesh.centroid.tolist()

    l, w, h = sorted(bbox.tolist(), reverse=True)
    aspect_ratio = round(l / h, 3) if h > 1e-9 else None

    # Discrete curvature statistics (mean angular deficit at vertices)
    try:
        curv = trimesh.curvature.discrete_gaussian_curvature_measure(
            mesh, mesh.vertices, radius=max(bbox) * 0.02
        )
        curv_stats = {
            "mean": float(np.mean(curv)), "std": float(np.std(curv)),
            "max": float(np.max(curv)), "min": float(np.min(curv)),
        }
    except Exception:
        curv_stats = {"mean": 0.0, "std": 0.0, "max": 0.0, "min": 0.0}

    euler_number = int(mesh.euler_number) if hasattr(mesh, "euler_number") else None
    # genus (topological handle count) => proxy for through-holes: g = (2 - euler)/2 for closed orientable surface
    genus = None
    if euler_number is not None and mesh.is_watertight:
        genus = max(0, (2 - euler_number) // 2)

    return {
        "volume_mm3": round(volume, 2),
        "surface_area_mm2": round(surface_area, 2),
        "bbox_mm": {"length": round(bbox[0], 2), "width": round(bbox[1], 2), "height": round(bbox[2], 2)},
        "center_of_mass": [round(c, 3) for c in com],
        "aspect_ratio": aspect_ratio,
        "num_faces": int(len(mesh.faces)),
        "num_edges": int(len(mesh.edges_unique)),
        "num_vertices": int(len(mesh.vertices)),
        "is_watertight": bool(mesh.is_watertight),
        "euler_number": euler_number,
        "topological_genus": genus,
        "curvature": curv_stats,
    }


def process(filepath: str, do_simplify: bool = True, target_ratio: float = 0.5) -> dict:
    """Run the full ingestion -> clean -> normalize -> (simplify) -> feature
    extraction pipeline on a single CAD file. Returns a structured dict."""
    raw = ingest(filepath)
    raw_faces = len(raw.faces)
    mesh = clean(raw)
    mesh = normalize(mesh)
    simp_stats = None
    features_mesh = mesh
    if do_simplify:
        features_mesh, simp_stats = simplify(mesh, target_ratio=target_ratio)
    features = extract_geometry_features(mesh)  # feature extraction on cleaned full-res mesh for accuracy
    return {
        "file": os.path.basename(filepath),
        "raw_faces": raw_faces,
        "geometry_features": features,
        "simplification": simp_stats,
        "mesh_full": mesh,
        "mesh_simplified": features_mesh,
    }


if __name__ == "__main__":
    import json
    import glob
    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "cad_models", "*.stl")))[:3]
    for f in files:
        result = process(f)
        result.pop("mesh_full"); result.pop("mesh_simplified")
        print(json.dumps(result, indent=2))
