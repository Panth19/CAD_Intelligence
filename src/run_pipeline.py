"""
End-to-end engineering data pipeline:
CAD files -> ingestion -> validation -> cleaning -> simplification ->
geometry feature extraction -> 3D feature detection -> structured dataset
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import geometry_processing as gp
import feature_detection as fd

BASE = os.path.join(os.path.dirname(__file__), "..")
CAD_DIR = os.path.join(BASE, "data", "cad_models")
PROCESSED = os.path.join(BASE, "data", "processed")
CATALOG_PATH = os.path.join(PROCESSED, "ground_truth.json")
OUT_PATH = os.path.join(PROCESSED, "components_dataset.json")


def run():
    with open(CATALOG_PATH) as f:
        catalog = {c["component_id"]: c for c in json.load(f)}

    dataset = []
    t0 = time.time()
    errors = []
    for cid, meta in sorted(catalog.items()):
        fpath = os.path.join(CAD_DIR, meta["file"])
        try:
            result = gp.process(fpath, do_simplify=True, target_ratio=0.5)
            det = fd.detect_features(result["mesh_full"])
            record = {
                "component_id": cid,
                "type": meta["type"],
                "assembly": meta["assembly"],
                "file": meta["file"],
                "raw_faces": result["raw_faces"],
                "geometry_features": result["geometry_features"],
                "simplification": result["simplification"],
                "detected_features": det,
                "ground_truth_features": meta["ground_truth_features"],
            }
            dataset.append(record)
        except Exception as e:
            errors.append({"component_id": cid, "file": meta["file"], "error": str(e)})

    with open(OUT_PATH, "w") as f:
        json.dump(dataset, f, indent=2)

    elapsed = time.time() - t0
    print(f"Processed {len(dataset)}/{len(catalog)} components in {elapsed:.2f}s -> {OUT_PATH}")
    if errors:
        print(f"WARNING: {len(errors)} components failed processing:")
        for e in errors:
            print(" -", e["component_id"], e["file"], "->", e["error"])
    return dataset, errors


if __name__ == "__main__":
    run()
