import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)
BASE = os.path.join(os.path.dirname(__file__), "..")
FAILURES = []


def check(name, resp, expect=200):
    ok = resp.status_code == expect
    print(f"[{'OK' if ok else 'FAIL'}] {name} -> {resp.status_code}")
    if not ok:
        FAILURES.append((name, resp.status_code, resp.text[:300]))
    return resp


r = check("GET /", client.get("/"))
r = check("GET /stats", client.get("/stats"))
print("   ", r.json())

r = check("GET /components", client.get("/components"))
comp_id = r.json()["components"][0]["component_id"]
print("    sample component:", comp_id)

check("GET /components?type=Bracket", client.get("/components", params={"type": "Bracket"}))
check("GET /components/{id}", client.get(f"/components/{comp_id}"))
check("GET /components/BOGUS (expect 404)", client.get("/components/BOGUS_999"), expect=404)
check("GET /component/{id}/features", client.get(f"/component/{comp_id}/features"))
check("GET /assembly/Dashboard", client.get("/assembly/Dashboard"))
check("GET /assembly/Bogus (expect 404)", client.get("/assembly/NotReal"), expect=404)
check("GET /graph", client.get("/graph"))
check("GET /graph/{id}", client.get(f"/graph/{comp_id}"))

for q in ["brackets with more than 4 holes", "components in dashboard",
          "components connected to center console", "how many gears are there"]:
    r = check(f"POST /search-engineering-data '{q}'", client.post("/search-engineering-data", json={"query": q}))
    print("    ->", r.json().get("interpreted_as"), "| count:", r.json().get("count"))

sample_file = sorted(glob.glob(os.path.join(BASE, "data", "cad_models", "*.stl")))[0]
with open(sample_file, "rb") as f:
    r = check("POST /upload-cad", client.post("/upload-cad", files={"file": (os.path.basename(sample_file), f, "application/octet-stream")}))
    print("   ", r.json())

with open(sample_file, "rb") as f:
    r = check("POST /process-model", client.post("/process-model", files={"file": (os.path.basename(sample_file), f, "application/octet-stream")}))
    print("    faces:", r.json()["geometry_features"]["num_faces"], "volume:", r.json()["geometry_features"]["volume_mm3"])

with open(sample_file, "rb") as f:
    r = check("POST /recognize-component", client.post("/recognize-component", files={"file": (os.path.basename(sample_file), f, "application/octet-stream")}))
    print("    prediction:", r.json()["prediction"])

# unsupported format test
with open(sample_file, "rb") as f:
    content = f.read()
import io
r = check("POST /process-model with .step (expect 422)",
          client.post("/process-model", files={"file": ("fake.step", io.BytesIO(content), "application/octet-stream")}),
          expect=422)
print("    ->", r.json())

print("\n" + "=" * 60)
if FAILURES:
    print(f"{len(FAILURES)} FAILURES:")
    for f in FAILURES:
        print(" -", f)
    sys.exit(1)
else:
    print("ALL ENDPOINTS PASSED WITH NO ERRORS")
