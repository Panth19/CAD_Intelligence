"""
Build the self-contained dashboard HTML by injecting the latest
outputs/dashboard_data.json into dashboard_template.html.

Run after src/run_all.py (which regenerates dashboard_data.json).
"""
import json
import os

BASE = os.path.join(os.path.dirname(__file__), "..")
TEMPLATE_PATH = os.path.join(BASE, "dashboard_template.html")
DATA_PATH = os.path.join(BASE, "outputs", "dashboard_data.json")
OUT_PATH = os.path.join(BASE, "outputs", "cad-intelligence-dashboard.html")


def build():
    with open(DATA_PATH) as f:
        data = json.load(f)
    with open(TEMPLATE_PATH) as f:
        tpl = f.read()
    out = tpl.replace("__DATA_JSON__", json.dumps(data))
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        f.write(out)
    print(f"Dashboard built -> {OUT_PATH} ({os.path.getsize(OUT_PATH)/1024:.1f} KB)")
    return OUT_PATH


if __name__ == "__main__":
    build()
