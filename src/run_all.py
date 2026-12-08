"""
Run the entire CAD Intelligence Platform pipeline end to end:

  1. Generate real parametric CAD solids (STL)                -> data/cad_models/
  2. Ingest, clean, simplify, extract geometry features        -> data/processed/components_dataset.json
  3. Build assembly hierarchy + component connections          -> data/processed/assembly_structure.json
  4. Train + evaluate the AI component-recognition model       -> models/, outputs/ml_evaluation_report.json
  5. Build the engineering knowledge graph                     -> data/processed/knowledge_graph.json(.graphml)
  6. Populate the structured SQLite engineering database       -> data/processed/engineering.db
  7. Export the consolidated dashboard dataset                 -> outputs/dashboard_data.json

Run: python3 src/run_all.py
"""
import subprocess
import sys
import time
import os

STEPS = [
    ("Generating CAD components", "generate_data.py"),
    ("Running geometry + feature-detection pipeline", "run_pipeline.py"),
    ("Building assembly hierarchy", "assembly.py"),
    ("Training AI component classifier", "ml_classifier.py"),
    ("Running feature ablation", "evaluate_ablation.py"),
    ("Building knowledge graph", "knowledge_graph.py"),
    ("Populating engineering database", "database.py"),
    ("Exporting dashboard dataset", "export_dashboard_data.py"),
    ("Building dashboard HTML", "build_dashboard.py"),
]

HERE = os.path.dirname(__file__)

def main():
    t0 = time.time()
    for label, script in STEPS:
        print(f"\n[{label}] -> {script}")
        result = subprocess.run([sys.executable, os.path.join(HERE, script)], capture_output=True, text=True)
        print(result.stdout.strip())
        if result.returncode != 0:
            print(result.stderr)
            print(f"\nPIPELINE FAILED at step: {script}")
            sys.exit(1)
    print(f"\nAll steps completed successfully in {time.time()-t0:.1f}s.")
    print("Run 'uvicorn src.api:app --reload' (from the project root) to start the API.")

if __name__ == "__main__":
    main()
