# AI-Powered CAD Intelligence & Component Recognition Platform

[![CI](https://github.com/krishbakriwala8/cad-intelligence-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/krishbakriwala8/cad-intelligence-platform/actions/workflows/ci.yml)
[![Deploy Dashboard](https://github.com/krishbakriwala8/cad-intelligence-platform/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/krishbakriwala8/cad-intelligence-platform/actions/workflows/deploy-pages.yml)

A working, end-to-end system that ingests 3D CAD geometry, extracts real
engineering features, recognizes components with a trained ML model,
detects sub-part geometric features (holes, fillets, planar/cylindrical
faces), builds an engineering knowledge graph, and exposes all of it
through a FastAPI backend and an interactive dashboard.

Every number in this repo is computed, not invented: 46 real parametric
CAD solids are generated as STL files, run through an actual mesh-cleaning
and decimation pipeline, measured with real geometric algorithms, and
classified by a Random Forest trained on those measurements.

**Dashboard:** open `cad-intelligence-dashboard.html` in a browser.

## Why generated data, and what "real" means here

BMW-style CAD/PLM datasets aren't public, so this project generates its
own component library — parametrically constructed, boolean-cut solids
(brackets with mounting holes, panels, ribbed housings, gears, shafts,
etc.) — rather than using photos or fabricated numbers. The distinction
that matters: **every mesh is a real triangulated solid** with genuine
volume, surface area, topology and holes, and every downstream number
(feature counts, classifier accuracy, graph edges) is computed by running
real code against those solids. Swapping in a folder of real exported
STL/OBJ files from an actual PLM system requires no code changes — just
different files in `data/cad_models/`.

STEP/IGES ingestion is supported in the ingestion module's design but
requires `pythonocc-core` (OpenCASCADE bindings), which needs a
conda-distributed binary and isn't pip-installable in most sandboxes. The
code detects this honestly (`CADIngestionError` with a clear message)
rather than faking STEP support — see `src/geometry_processing.py`.

## Architecture

```
CAD files (.stl/.obj)
        |
        v
[1] Ingestion & Validation         src/geometry_processing.py
        |
        v
[2] Cleaning & Normalization       (merge vertices, dedupe faces, fix normals)
        |
        v
[3] Quadric-Decimation Simplification   (real ~50% face reduction, measured)
        |
        v
[4] Geometry Feature Extraction    volume, surface area, bbox, curvature,
        |                          face/edge/vertex counts, topology
        v
[5] 3D Feature Detection           src/feature_detection.py
        |                          sharp-edge face-adjacency segmentation +
        |                          normal-PCA patch classification ->
        |                          holes / planar / cylindrical / fillets
        v
[6] AI Component Recognition       src/ml_classifier.py
        |                          Random Forest on engineered features
        v
[7] Assembly Understanding         src/assembly.py
        |                          Part -> Assembly -> Vehicle-area hierarchy
        v
[8] Knowledge Graph                src/knowledge_graph.py (networkx)
        |                          Component -HAS_FEATURE-> Feature
        |                          Component -BELONGS_TO-> Assembly
        |                          Component -CONNECTED_TO-> Component
        v
[9] Structured DB                  src/database.py (SQLite)
        |
        v
[10] FastAPI Backend                src/api.py
        |
        v
[11] Engineering Assistant          src/search_assistant.py
                                     (NL query -> structured SQL, no
                                     external LLM required to run)
```

## Results from this run

- **46 CAD components** generated across all 9 requested families
  (Bracket, Panel, Housing, Cover, Gear, Shaft, Connector, Fastener,
  Support), distributed across 5 vehicle-area assemblies (Dashboard,
  Center Console, Seat Assembly, Door Module, Trunk Module).
- **Mesh simplification**: real quadric edge-collapse decimation,
  median 43% face reduction, ranging from 0% to 50% per part
  (measured per-component in `components_dataset.json`).
- **Hole detection**: the topological hole count matches the generator's
  intended count exactly on 30/46 parts and within ±1 on 40/46. The misses
  are Supports, Connectors and Gears (see limitations).
- **AI component classifier**: Random Forest (200 trees), **95.1% ± 4.7%
  accuracy** (4-fold stratified CV, 20 repeats) on 46 synthetic parts in 9
  classes. This does not show how it would perform on real CAD data.
- **Feature ablation** (`src/evaluate_ablation.py`, same protocol):

  | Features | Accuracy |
  |---|---|
  | All 15 | 95.1% ± 4.7% |
  | 5 size features only | 93.6% ± 5.8% |
  | 10 without size | 91.0% ± 8.1% |

  Size alone nearly matches the full model, so the generator's size ranges
  largely separate the classes.
- **Knowledge graph**: 193 nodes / 382 edges (components, assemblies,
  detected features, and inferred structural connections).
- **API**: 11 endpoints (plus a root route), tested end-to-end
  (`src/test_api.py`), including a live file-upload -> recognition round
  trip on a real STL.

## Deep learning experiment: geometry and visual inputs

`src/deep_learning_experiment.py` generates 540 synthetic parts (60 per
class) and compares models on identical stratified 4-fold splits (one seed,
fixed 40 epochs, no hyperparameter tuning).

| Model | Accuracy | Accuracy on randomly rotated test parts |
|---|---|---|
| Random Forest, all 15 features | 98.7% | not tested |
| Random Forest, without size features | 97.8% | not tested |
| PointNet-style, point clouds | 94.1% | 20.2% |
| CNN, 3 orthographic depth views | 90.9% | 20.7% |
| Late fusion, points + views | 91.1% | 23.9% |

What this shows:
- The Random Forest beats the neural networks on this data.
- Fusion did not improve on point clouds alone.
- The networks were trained only on axis-aligned parts and fail on rotated
  ones. Rotation augmentation or alignment is the next step.
- Text input is not included: there are no real part descriptions.
- All results are on synthetic data.

```bash
pip install -r requirements-dl.txt
python src/deep_learning_experiment.py   # about 3 min on 2 CPU cores
```

## Running it

```bash
pip install -r requirements.txt
python3 src/run_all.py          # regenerates everything from scratch, ~1 min
uvicorn src.api:app --reload    # serves http://127.0.0.1:8000
```

Open `http://127.0.0.1:8000/docs` for interactive Swagger docs, or open
`outputs/cad-intelligence-dashboard.html` directly in a browser for the
offline dashboard (no server needed - data is embedded).

Run the test suite:
```bash
python3 src/test_api.py
```

## CI/CD

Two GitHub Actions workflows live in `.github/workflows/`:

- **`ci.yml`** — on every push/PR to `main`: installs dependencies, runs the
  entire pipeline from scratch (`src/run_all.py` — regenerates the CAD
  solids, retrains the classifier, rebuilds the graph and dashboard) and
  then the full API test suite (`src/test_api.py`). This is a real
  regression check: if a code change breaks generation, feature detection,
  the model, or any endpoint, CI fails.
- **`deploy-pages.yml`** — on every push to `main`: reruns the pipeline and
  publishes the freshly-built dashboard to GitHub Pages, so the live demo
  link always reflects the current code and data (not a stale snapshot).

To enable Pages once, after the first push: repo **Settings → Pages →
Source: GitHub Actions**. The workflow handles the rest on subsequent pushes.

### API endpoints

| Endpoint | Description |
|---|---|
| `POST /upload-cad` | Validate an uploaded CAD file |
| `POST /process-model` | Full geometry pipeline on an uploaded file |
| `POST /recognize-component` | Pipeline + AI type classification |
| `GET /components` | List/filter components |
| `GET /components/{id}` | Full record for one component |
| `GET /component/{id}/features` | Geometry + detected + ground-truth features |
| `GET /assembly/{name}` | All components in an assembly |
| `GET /graph` | Full knowledge graph (node-link JSON) |
| `GET /graph/{id}` | Subgraph around one component |
| `POST /search-engineering-data` | Natural-language engineering query |
| `GET /stats` | Dataset-wide summary stats |

## How this maps to a BMW-style "AI for CAD/3D engineering" role

| Requirement | What's implemented |
|---|---|
| AI for CAD/3D geometry | Real mesh ingestion, feature extraction, ML classification |
| Prepare/simplify/structure CAD models | Cleaning + quadric decimation + structured JSON/DB output |
| Component recognition | Random Forest classifier, 95.1% CV accuracy (synthetic data) |
| Geometry/feature recognition | Hole, planar, cylindrical surface detection; fillet heuristic (unvalidated) |
| Extract 3D information | `geometry_processing.py` — volume, area, bbox, curvature, topology |
| Assemblies | Part -> Assembly -> Vehicle-area hierarchy (`assembly.py`) |
| Data pipelines | `run_all.py` — CAD -> features -> AI -> graph -> DB -> API |
| Knowledge graphs | networkx graph, exported to JSON + GraphML (Neo4j-ready) |
| Intelligent engineering tools | NL query assistant + interactive dashboard |
| Python | Entire backend |
| APIs | FastAPI, 11 endpoints with end-to-end tests |
| Research rigor | Repeated stratified CV, feature ablation, confusion matrix, feature importances |

## Honest limitations / learning-progression notes

This project is built from an AI/ML background, not a mechanical-
engineering one, and is framed that way deliberately:

- **STEP/IGES**: architecture supports it; the actual OpenCASCADE kernel
  isn't wired in here (see note above). STL/OBJ/PLY/GLB work end-to-end.
- **Feature detection** is a genuine geometric algorithm (face-adjacency
  segmentation + normal-PCA classification + topological genus for
  holes), not a CAD-kernel feature-recognition engine — it works well on
  clean, simple mechanical shapes like these but would need refinement
  (e.g. RANSAC primitive fitting) for full free-form CAD.
- **Fillets/chamfers** are not modelled in the generated parts, so the
  fillet heuristic has no ground truth and is unvalidated.
- **Known generator/detection mismatches**: Support holes are cut at the
  wrong height and miss the base plate; Connector bolt holes are placed
  inside the central bore; Gear bores are not counted (cause not yet
  investigated).
- **Classifier** is a classical ML baseline (Random Forest on engineered
  features) — the next step is
  testing on real CAD data (a PointNet-style model is compared above).
- **Engineering assistant** is a rule-based NL->SQL parser, intentionally
  self-contained (no external API key needed to run this repo); swapping
  in an LLM (e.g. via the Anthropic API with function calling over the
  same DB) is a drop-in upgrade path, not a redesign.

## Project structure

```
cad-platform/
├── data/
│   ├── cad_models/          46 generated STL solids
│   └── processed/           ground_truth.json, components_dataset.json,
│                             assembly_structure.json, knowledge_graph.json/.graphml,
│                             engineering.db
├── models/                  trained classifier + label encoder (joblib)
├── outputs/                 ml_evaluation_report.json, dashboard_data.json
├── src/
│   ├── generate_data.py     parametric CAD solid generator
│   ├── geometry_processing.py   ingest/clean/simplify/extract
│   ├── feature_detection.py     hole/planar/cylindrical/fillet detection
│   ├── assembly.py          assembly hierarchy + connections
│   ├── ml_classifier.py     Random Forest training + inference
│   ├── knowledge_graph.py   networkx graph construction
│   ├── database.py          SQLite population
│   ├── search_assistant.py  NL -> SQL engineering query engine
│   ├── api.py                FastAPI app
│   ├── run_pipeline.py       batch-process all CAD files
│   ├── run_all.py            orchestrates the entire pipeline
│   ├── export_dashboard_data.py
│   ├── deep_learning_experiment.py  point cloud / view / fusion comparison
│   ├── evaluate_ablation.py  feature ablation study
│   └── test_api.py           end-to-end endpoint tests
├── dashboard_template.html   interactive dashboard (data injected at build time)
└── requirements.txt
```
