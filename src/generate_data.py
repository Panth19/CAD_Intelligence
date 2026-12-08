"""
CAD Data Generator
===================
Generates real, valid 3D solid geometry (STL) for a library of mechanical
components using parametric construction + boolean operations (holes).
No fillets or chamfers are modelled. This is not mocked data - every
file is an actual watertight (or near-watertight) triangle mesh solid that
the rest of the pipeline processes exactly like a real CAD export would be
after STEP->mesh conversion.

Component families (mirrors the BMW-style requirement list):
    Bracket, Panel, Housing, Cover, Gear, Shaft, Connector, Fastener, Support

Each component also gets assigned to a vehicle-area assembly, mirroring a
real automotive interior structure:
    Dashboard, Center Console, Seat Assembly, Door Module, Trunk Module
"""
import json
import os
import random
import numpy as np
import trimesh

random.seed(42)
np.random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "cad_models")
META_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "ground_truth.json")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(META_PATH), exist_ok=True)

ASSEMBLIES = {
    "Dashboard": ["Bracket", "Panel", "Cover", "Connector"],
    "Center Console": ["Housing", "Support", "Connector", "Bracket", "Gear"],
    "Seat Assembly": ["Bracket", "Shaft", "Support", "Fastener", "Gear"],
    "Door Module": ["Panel", "Bracket", "Fastener", "Connector"],
    "Trunk Module": ["Housing", "Support", "Cover", "Fastener", "Shaft"],
}

ALL_TYPES = ["Bracket", "Panel", "Housing", "Cover", "Gear", "Shaft", "Connector", "Fastener", "Support"]


def add_holes(mesh, plane_z, n_holes, x_extent, y_extent, radius_range=(1.5, 4.0), margin=6):
    """Subtract n randomly placed through-holes (cylinders) from a mesh."""
    holes = []
    positions = []
    attempts = 0
    while len(holes) < n_holes and attempts < n_holes * 20:
        attempts += 1
        r = random.uniform(*radius_range)
        x = random.uniform(-x_extent / 2 + margin, x_extent / 2 - margin)
        y = random.uniform(-y_extent / 2 + margin, y_extent / 2 - margin)
        if any(np.hypot(x - px, y - py) < (r + pr + 3) for (px, py, pr) in positions):
            continue
        cyl = trimesh.creation.cylinder(radius=r, height=plane_z * 4, sections=24)
        cyl.apply_translation([x, y, 0])
        holes.append(cyl)
        positions.append((x, y, r))
    if not holes:
        return mesh, 0
    cutter = trimesh.util.concatenate(holes)
    try:
        result = mesh.difference(cutter, engine="manifold")
        if result is not None and result.is_volume:
            return result, len(holes)
    except Exception:
        pass
    return mesh, 0


def make_bracket():
    L, W, H = random.uniform(60, 110), random.uniform(30, 55), random.uniform(3, 6)
    base = trimesh.creation.box(extents=[L, W, H])
    wall_h = random.uniform(20, 40)
    wall = trimesh.creation.box(extents=[H * 2, W, wall_h])
    wall.apply_translation([-L / 2 + H, 0, H / 2 + wall_h / 2])
    mesh = trimesh.boolean.union([base, wall], engine="manifold")
    mesh, n_holes = add_holes(mesh, H, random.randint(3, 6), L, W, radius_range=(2, 3.5))
    return mesh, {"num_holes": n_holes, "num_fillets": 0, "num_cylindrical": n_holes,
                  "num_planar": 6, "num_chamfers": 0}


def make_panel():
    L, W, H = random.uniform(120, 220), random.uniform(80, 160), random.uniform(2, 4)
    mesh = trimesh.creation.box(extents=[L, W, H])
    mesh, n_holes = add_holes(mesh, H, random.randint(4, 10), L, W, radius_range=(1.5, 3))
    return mesh, {"num_holes": n_holes, "num_fillets": 0, "num_cylindrical": n_holes,
                  "num_planar": 6, "num_chamfers": 0}


def make_housing():
    L, W, H = random.uniform(70, 130), random.uniform(60, 110), random.uniform(35, 70)
    outer = trimesh.creation.box(extents=[L, W, H])
    wall = 4.0
    inner = trimesh.creation.box(extents=[L - 2 * wall, W - 2 * wall, H - wall])
    inner.apply_translation([0, 0, wall / 2])
    try:
        mesh = outer.difference(inner, engine="manifold")
        if mesh is None or not mesh.is_volume:
            mesh = outer
    except Exception:
        mesh = outer
    mesh, n_holes = add_holes(mesh, H, random.randint(2, 5), L, W, radius_range=(2, 4))
    return mesh, {"num_holes": n_holes, "num_fillets": 0, "num_cylindrical": n_holes,
                  "num_planar": 10, "num_chamfers": 0}


def make_cover():
    L, W, H = random.uniform(80, 150), random.uniform(60, 120), random.uniform(3, 6)
    mesh = trimesh.creation.box(extents=[L, W, H])
    mesh, n_holes = add_holes(mesh, H, random.randint(4, 8), L, W, radius_range=(1.5, 2.5))
    return mesh, {"num_holes": n_holes, "num_fillets": 0, "num_cylindrical": n_holes,
                  "num_planar": 6, "num_chamfers": 0}


def make_gear():
    outer_r, inner_r, teeth, thickness = random.uniform(20, 40), random.uniform(6, 10), random.randint(12, 24), random.uniform(6, 14)
    disc = trimesh.creation.cylinder(radius=outer_r, height=thickness, sections=max(teeth * 2, 48))
    teeth_meshes = []
    for i in range(teeth):
        angle = 2 * np.pi * i / teeth
        tooth = trimesh.creation.box(extents=[outer_r * 0.12, outer_r * 0.12, thickness])
        tx, ty = (outer_r + outer_r * 0.06) * np.cos(angle), (outer_r + outer_r * 0.06) * np.sin(angle)
        tooth.apply_translation([tx, ty, 0])
        teeth_meshes.append(tooth)
    mesh = trimesh.boolean.union([disc] + teeth_meshes, engine="manifold")
    bore = trimesh.creation.cylinder(radius=inner_r, height=thickness * 3, sections=32)
    try:
        mesh = mesh.difference(bore, engine="manifold")
    except Exception:
        pass
    return mesh, {"num_holes": 1, "num_fillets": 0, "num_cylindrical": teeth + 2, "num_planar": 2,
                  "num_chamfers": 0, "num_teeth": teeth}


def make_shaft():
    length = random.uniform(80, 200)
    r1 = random.uniform(6, 12)
    segs = random.randint(2, 3)
    parts = []
    z = -length / 2
    for i in range(segs):
        seg_len = length / segs
        r = r1 * random.uniform(0.6, 1.0)
        c = trimesh.creation.cylinder(radius=r, height=seg_len, sections=32)
        c.apply_translation([0, 0, z + seg_len / 2])
        parts.append(c)
        z += seg_len
    mesh = trimesh.boolean.union(parts, engine="manifold")
    keyway = trimesh.creation.box(extents=[r1 * 0.4, r1 * 0.4, length * 0.3])
    keyway.apply_translation([r1 * 0.8, 0, 0])
    try:
        mesh = mesh.difference(keyway, engine="manifold")
    except Exception:
        pass
    return mesh, {"num_holes": 0, "num_fillets": 0, "num_cylindrical": segs, "num_planar": 0,
                  "num_chamfers": 0}


def make_connector():
    body_r, body_h = random.uniform(8, 16), random.uniform(20, 40)
    body = trimesh.creation.cylinder(radius=body_r, height=body_h, sections=32)
    flange = trimesh.creation.cylinder(radius=body_r * 1.6, height=body_h * 0.15, sections=32)
    flange.apply_translation([0, 0, -body_h / 2 + body_h * 0.075])
    mesh = trimesh.boolean.union([body, flange], engine="manifold")
    bore = trimesh.creation.cylinder(radius=body_r * 0.4, height=body_h * 3, sections=24)
    try:
        mesh = mesh.difference(bore, engine="manifold")
    except Exception:
        pass
    n_bolt = random.randint(3, 4)
    mesh, extra = add_holes(mesh, body_h, n_bolt, body_r * 3.2, body_r * 3.2, radius_range=(1, 1.6), margin=body_r * 1.6)
    return mesh, {"num_holes": 1 + extra, "num_fillets": 0, "num_cylindrical": 3, "num_planar": 2,
                  "num_chamfers": 0}


def make_fastener():
    head_r, head_h = random.uniform(4, 7), random.uniform(2.5, 4)
    shaft_r, shaft_len = head_r * 0.55, random.uniform(15, 40)
    head = trimesh.creation.cylinder(radius=head_r, height=head_h, sections=6)
    head.apply_translation([0, 0, shaft_len / 2 + head_h / 2])
    shaft = trimesh.creation.cylinder(radius=shaft_r, height=shaft_len, sections=24)
    mesh = trimesh.boolean.union([head, shaft], engine="manifold")
    return mesh, {"num_holes": 0, "num_fillets": 0, "num_cylindrical": 2, "num_planar": 6,
                  "num_chamfers": 0, "num_teeth": random.randint(8, 14)}


def make_support():
    L, W, H = random.uniform(40, 90), random.uniform(15, 30), random.uniform(40, 90)
    base = trimesh.creation.box(extents=[L, W, H * 0.15])
    base.apply_translation([0, 0, -H / 2 + H * 0.075])
    col = trimesh.creation.cylinder(radius=min(L, W) * 0.25, height=H, sections=24)
    mesh = trimesh.boolean.union([base, col], engine="manifold")
    mesh, n_holes = add_holes(mesh, H * 0.15, random.randint(2, 4), L, W, radius_range=(1.5, 2.5), margin=4)
    return mesh, {"num_holes": n_holes, "num_fillets": 0, "num_cylindrical": 1 + n_holes,
                  "num_planar": 3, "num_chamfers": 0}


GENERATORS = {
    "Bracket": make_bracket, "Panel": make_panel, "Housing": make_housing,
    "Cover": make_cover, "Gear": make_gear, "Shaft": make_shaft,
    "Connector": make_connector, "Fastener": make_fastener, "Support": make_support,
}


def generate(reps_per_assembly_type=2):
    """Every (assembly, component_type) pair listed in ASSEMBLIES gets
    `reps_per_assembly_type` distinct instances generated, so every one of
    the 9 component families is guaranteed to appear."""
    catalog = []
    comp_id = 0
    for assembly_name, comp_types in ASSEMBLIES.items():
        for ctype in comp_types:
            for _ in range(reps_per_assembly_type):
                comp_id += 1
                cid = f"COMP_{comp_id:03d}"
                gen_fn = GENERATORS[ctype]
                mesh, gt = gen_fn()
                mesh.apply_translation(-mesh.bounding_box.centroid)
                fname = f"{cid}_{ctype}.stl"
                fpath = os.path.join(OUT_DIR, fname)
                mesh.export(fpath)
                catalog.append({
                    "component_id": cid, "type": ctype, "assembly": assembly_name,
                    "file": fname, "ground_truth_features": gt,
                })
    with open(META_PATH, "w") as f:
        json.dump(catalog, f, indent=2)
    from collections import Counter
    print(f"Generated {len(catalog)} CAD components -> {OUT_DIR}")
    print("By type:", Counter(c["type"] for c in catalog))
    print("By assembly:", Counter(c["assembly"] for c in catalog))
    print(f"Ground truth metadata -> {META_PATH}")
    return catalog


if __name__ == "__main__":
    generate(reps_per_assembly_type=2)
