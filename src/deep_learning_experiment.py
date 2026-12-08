"""
Geometry + visual deep learning experiment (separate from the main pipeline).

Compares, on identical stratified 4-fold splits of freshly generated parts:
  - Random Forest on engineered features (with and without size features)
  - PointNet-style network on surface point clouds
  - CNN on three orthographic depth views
  - Late fusion of the point and view encoders
Point clouds and views are scaled to unit size, so the networks see shape only.
Views are computed from the sampled points; they are not photorealistic renders.

Run: pip install -r requirements-dl.txt && python src/deep_learning_experiment.py
"""
import json
import os
import random
import tempfile

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from torch import nn

import feature_detection as fd
import generate_data as gd
import geometry_processing as gp
from ml_classifier import BASE, FEATURE_COLUMNS

PER_CLASS, N_POINTS, RES, EPOCHS, SEED = 60, 512, 32, 40, 0
SIZE = ["volume_mm3", "surface_area_mm2", "bbox_length", "bbox_width", "bbox_height"]


def unit_scale(p):
    p = p - (p.max(0) + p.min(0)) / 2
    return p / np.linalg.norm(p, axis=1).max()


def depth_views(p):
    """Three orthographic depth maps (along x, y, z) of a unit-scaled cloud."""
    views = np.zeros((3, RES, RES), dtype=np.float32)
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        iu = np.clip(((p[:, u] + 1) / 2 * RES).astype(int), 0, RES - 1)
        iv = np.clip(((p[:, v] + 1) / 2 * RES).astype(int), 0, RES - 1)
        np.maximum.at(views[axis], (iv, iu), ((p[:, axis] + 1.5) / 2.5).astype(np.float32))
    return views


def engineered_features(mesh, path):
    mesh.export(path)
    res = gp.process(path, do_simplify=False)
    g, d = res["geometry_features"], fd.detect_features(res["mesh_full"])
    row = {**g, **{f"bbox_{k}": v for k, v in g["bbox_mm"].items()},
           "aspect_ratio": g["aspect_ratio"] or 0,
           "curvature_mean": g["curvature"]["mean"], "curvature_std": g["curvature"]["std"],
           "detected_holes": d["detected_holes_topological"], "detected_planar": d["detected_planar_faces"],
           "detected_cylindrical": d["detected_cylindrical_faces"],
           "detected_fillets": d["detected_fillet_like_patches"]}
    return [row[c] for c in FEATURE_COLUMNS]


def build_dataset():
    random.seed(123)
    np.random.seed(123)
    X, pts, rot, y = [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for label, name in enumerate(gd.ALL_TYPES):
            for _ in range(PER_CLASS):
                mesh, _ = gd.GENERATORS[name]()
                mesh.apply_translation(-mesh.bounding_box.centroid)
                p, _ = trimesh.sample.sample_surface(mesh, N_POINTS, seed=len(y))
                p = np.asarray(p)
                X.append(engineered_features(mesh, os.path.join(tmp, "part.stl")))
                pts.append(unit_scale(p))
                rot.append(unit_scale(p @ Rotation.random(random_state=len(y)).as_matrix().T))
                y.append(label)
    return np.array(X), np.float32(pts), np.float32(rot), np.array(y)


class Net(nn.Module):
    def __init__(self, mode, n_classes):
        super().__init__()
        self.mode = mode
        self.points = nn.Sequential(
            nn.Conv1d(3, 32, 1), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU())
        layers, c = [], 3
        for out in (16, 32, 64):
            layers += [nn.Conv2d(c, out, 3, padding=1), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)]
            c = out
        self.views = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(256, 128), nn.ReLU())
        width = 256 if mode == "fusion" else 128
        self.head = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, n_classes))

    def forward(self, p, v):
        z = []
        if self.mode in ("points", "fusion"):
            z.append(self.points(p.transpose(1, 2)).max(dim=2).values)
        if self.mode in ("views", "fusion"):
            z.append(self.views(v))
        return self.head(torch.cat(z, dim=1))


def fit_predict(mode, pts, views, y, train, tests):
    torch.manual_seed(SEED)
    net = Net(mode, len(gd.ALL_TYPES))
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    rng = np.random.default_rng(SEED)
    P, V, Y = torch.from_numpy(pts), torch.from_numpy(views), torch.from_numpy(y)
    net.train()
    for _ in range(EPOCHS):
        for batch in np.array_split(rng.permutation(train), len(train) // 32):
            opt.zero_grad()
            nn.functional.cross_entropy(net(P[batch], V[batch]), Y[batch]).backward()
            opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        return [net(torch.from_numpy(p), torch.from_numpy(v)).argmax(1).numpy() for p, v in tests]


def main():
    X, pts, rot, y = build_dataset()
    views = np.stack([depth_views(p) for p in pts])
    rot_views = np.stack([depth_views(p) for p in rot])
    print(f"{len(y)} parts, {len(gd.ALL_TYPES)} classes")
    folds = list(StratifiedKFold(4, shuffle=True, random_state=SEED).split(X, y))
    results = {}

    shape_cols = [i for i, c in enumerate(FEATURE_COLUMNS) if c not in SIZE]
    for name, cols in [("rf_all_features", list(range(len(FEATURE_COLUMNS)))), ("rf_without_size", shape_cols)]:
        acc = []
        for tr, te in folds:
            clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")
            acc.append((clf.fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols]) == y[te]).mean())
        results[name] = {"mean": float(np.mean(acc)), "std": float(np.std(acc))}
        print(name, results[name], flush=True)

    for mode in ("points", "views", "fusion"):
        acc, acc_rot = [], []
        for tr, te in folds:
            a, b = fit_predict(mode, pts, views, y, tr, [(pts[te], views[te]), (rot[te], rot_views[te])])
            acc.append((a == y[te]).mean())
            acc_rot.append((b == y[te]).mean())
        results[mode] = {"mean": float(np.mean(acc)), "std": float(np.std(acc)),
                         "rotated_test_mean": float(np.mean(acc_rot))}
        print(mode, results[mode], flush=True)

    os.makedirs(os.path.join(BASE, "outputs"), exist_ok=True)
    with open(os.path.join(BASE, "outputs", "deep_learning_report.json"), "w") as f:
        json.dump({"n_parts": len(y), "points": N_POINTS, "view_resolution": RES,
                   "epochs": EPOCHS, "seed": SEED, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
