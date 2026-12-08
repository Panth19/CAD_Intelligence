"""
Knowledge Graph Module
========================
Builds a real networkx graph over the processed component dataset:
    (Assembly) -CONTAINS-> (Component) -HAS_FEATURE-> (Feature)
    (Component) -CONNECTED_TO-> (Component)
    (Component) -BELONGS_TO-> (Assembly)

Exported as both node-link JSON (for the API/dashboard) and GraphML
(for opening in Neo4j / Gephi / yEd).
"""
import json
import os
import networkx as nx

BASE = os.path.join(os.path.dirname(__file__), "..")
PROCESSED = os.path.join(BASE, "data", "processed")
DATASET_PATH = os.path.join(PROCESSED, "components_dataset.json")
ASSEMBLY_PATH = os.path.join(PROCESSED, "assembly_structure.json")
OUT_JSON = os.path.join(PROCESSED, "knowledge_graph.json")
OUT_GRAPHML = os.path.join(PROCESSED, "knowledge_graph.graphml")


def build_graph() -> nx.MultiDiGraph:
    with open(DATASET_PATH) as f:
        components = json.load(f)
    with open(ASSEMBLY_PATH) as f:
        assembly_data = json.load(f)

    g = nx.MultiDiGraph()

    for assembly_name in assembly_data["assembly_tree"]:
        g.add_node(f"ASM::{assembly_name}", node_type="Assembly", label=assembly_name)

    for c in components:
        cid = c["component_id"]
        g.add_node(cid, node_type="Component", label=f"{c['type']} ({cid})", component_type=c["type"],
                    assembly=c["assembly"], volume_mm3=c["geometry_features"]["volume_mm3"],
                    surface_area_mm2=c["geometry_features"]["surface_area_mm2"])
        g.add_edge(cid, f"ASM::{c['assembly']}", relation="BELONGS_TO")
        g.add_edge(f"ASM::{c['assembly']}", cid, relation="CONTAINS")

        det = c["detected_features"]
        feature_specs = [
            ("Hole", det["detected_holes_topological"]),
            ("PlanarFace", det["detected_planar_faces"]),
            ("CylindricalFace", det["detected_cylindrical_faces"]),
            ("Fillet", det["detected_fillet_like_patches"]),
        ]
        for fname, count in feature_specs:
            if count and count > 0:
                fnode = f"FEAT::{cid}::{fname}"
                g.add_node(fnode, node_type="Feature", label=f"{fname} x{count}", feature_type=fname, count=count)
                g.add_edge(cid, fnode, relation="HAS_FEATURE")

    for edge in assembly_data["connections"]:
        g.add_edge(edge["source"], edge["target"], relation="CONNECTED_TO")
        g.add_edge(edge["target"], edge["source"], relation="CONNECTED_TO")

    return g


def export(g: nx.MultiDiGraph):
    data = nx.node_link_data(g, edges="edges")
    with open(OUT_JSON, "w") as f:
        json.dump(data, f, indent=2)
    try:
        nx.write_graphml(g, OUT_GRAPHML)
    except Exception as e:
        print("GraphML export skipped:", e)
    print(f"Knowledge graph: {g.number_of_nodes()} nodes, {g.number_of_edges()} edges")
    print(f"-> {OUT_JSON}")
    print(f"-> {OUT_GRAPHML}")


if __name__ == "__main__":
    g = build_graph()
    export(g)
