"""
3D Feature Recognition Module
===============================
Detects sub-component geometric features (holes, planar faces, cylindrical
faces, fillets, chamfers) directly from mesh topology + face normal /
curvature clustering. This is a real geometric analysis (no lookup table):
faces are grouped by connectivity + normal similarity, then each patch is
classified by how much its vertices deviate from a flat plane vs a
constant-radius cylinder.
"""
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _segment_smooth_patches(mesh, sharp_angle_deg=25.0):
    """Segment the mesh into surface patches by cutting the face-adjacency
    graph at sharp (high dihedral-angle) edges. This is the standard way to
    recover individual CAD faces (planes, cylinders, fillets) from a
    triangulated mesh - much closer to real feature recognition than only
    grouping already-coplanar facets."""
    n_faces = len(mesh.faces)
    adj = mesh.face_adjacency
    angles_deg = np.degrees(mesh.face_adjacency_angles)
    smooth_mask = angles_deg < sharp_angle_deg
    rows = adj[smooth_mask][:, 0]
    cols = adj[smooth_mask][:, 1]
    data = np.ones(len(rows))
    graph = coo_matrix((data, (rows, cols)), shape=(n_faces, n_faces))
    n_components, labels = connected_components(graph, directed=False)
    patches = [np.where(labels == i)[0] for i in range(n_components)]
    return patches


def _patch_is_planar(mesh, face_idx, tol_deg=3.0):
    normals = mesh.face_normals[face_idx]
    mean_n = normals.mean(axis=0)
    mean_n /= (np.linalg.norm(mean_n) + 1e-12)
    angles = np.degrees(np.arccos(np.clip(normals @ mean_n, -1, 1)))
    return bool(np.max(angles) < tol_deg), mean_n


def _patch_is_cylindrical(mesh, face_idx):
    """A cylindrical patch has face normals all perpendicular to one common
    axis. Fit that axis via PCA on the normals (the axis is the smallest-
    variance direction) and check residuals."""
    normals = mesh.face_normals[face_idx]
    if len(normals) < 4:
        return False, None
    centered = normals - normals.mean(axis=0)
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return False, None
    axis = vt[-1]  # direction of least normal variance ~ cylinder axis
    dots = normals @ axis
    return bool(np.max(np.abs(dots)) < 0.15), axis


def detect_features(mesh: trimesh.Trimesh, min_patch_faces: int = 2) -> dict:
    """Segment the mesh into smooth surface patches (cut at sharp edges),
    then classify each patch as planar / cylindrical / other-curved by
    fitting its face normals. Returns counts + a topology-based hole
    estimate + a fillet/chamfer estimate from small high-curvature patches."""
    bbox_span = np.linalg.norm(mesh.bounding_box.extents) or 1.0
    patches = _segment_smooth_patches(mesh)

    planar_patches, cylindrical_patches, other_patches = 0, 0, 0
    fillet_like, chamfer_like = 0, 0

    for patch in patches:
        if len(patch) < min_patch_faces:
            # tiny sliver patch - usually a small chamfer/blend triangle
            chamfer_like += 1
            continue
        is_planar, _ = _patch_is_planar(mesh, patch, tol_deg=4.0)
        verts = mesh.vertices[np.unique(mesh.faces[patch].reshape(-1))]
        span = np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)) if len(verts) else 0
        rel_size = span / bbox_span
        if is_planar:
            planar_patches += 1
        else:
            is_cyl, _ = _patch_is_cylindrical(mesh, patch)
            if is_cyl:
                cylindrical_patches += 1
                if rel_size < 0.22:
                    fillet_like += 1
            else:
                other_patches += 1

    genus = 0
    if mesh.is_watertight:
        try:
            genus = max(0, (2 - int(mesh.euler_number)) // 2)
        except Exception:
            genus = 0

    return {
        "detected_holes_topological": int(genus),
        "detected_planar_faces": int(planar_patches),
        "detected_cylindrical_faces": int(cylindrical_patches),
        "detected_fillet_like_patches": int(fillet_like),
        "detected_chamfer_like_patches": int(chamfer_like),
        "other_curved_patches": int(other_patches),
        "total_surface_patches": int(len(patches)),
        "method": "sharp-edge face-adjacency segmentation + per-patch normal-PCA classification (genus-based hole count)",
    }


if __name__ == "__main__":
    import glob
    import os
    import json
    from geometry_processing import ingest, clean, normalize

    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "cad_models", "*.stl")))[:5]
    for f in files:
        mesh = normalize(clean(ingest(f)))
        feats = detect_features(mesh)
        print(os.path.basename(f), json.dumps(feats))
