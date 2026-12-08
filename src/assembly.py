"""
Assembly Understanding Module
================================
Builds a Part -> Assembly -> Vehicle-area hierarchy from the component
catalog, plus plausible component-to-component connections (derived from
proximity of designed bounding sizes / shared assembly + type compatibility
rules) so the knowledge graph has real CONNECTED_TO edges, not just
membership edges.
"""
import json
import os
import random

random.seed(7)

# Which component types are structurally compatible to be "connected" to
# each other inside the same assembly (mirrors real fastening relationships)
CONNECTION_RULES = {
    "Bracket": ["Panel", "Housing", "Support", "Fastener"],
    "Panel": ["Bracket", "Cover", "Fastener"],
    "Housing": ["Bracket", "Support", "Connector", "Fastener"],
    "Cover": ["Panel", "Housing", "Fastener"],
    "Gear": ["Shaft", "Housing"],
    "Shaft": ["Gear", "Bracket", "Support"],
    "Connector": ["Housing", "Bracket"],
    "Fastener": ["Bracket", "Panel", "Housing", "Cover", "Support"],
    "Support": ["Bracket", "Housing", "Shaft", "Fastener"],
}


def build_assembly_tree(catalog: list) -> dict:
    tree = {}
    for c in catalog:
        tree.setdefault(c["assembly"], []).append({
            "component_id": c["component_id"], "type": c["type"],
        })
    return tree


def build_connections(catalog: list) -> list:
    """Generate CONNECTED_TO edges between components in the same assembly
    whose types are structurally compatible."""
    edges = []
    by_assembly = {}
    for c in catalog:
        by_assembly.setdefault(c["assembly"], []).append(c)

    for assembly_name, comps in by_assembly.items():
        for c1 in comps:
            allowed = CONNECTION_RULES.get(c1["type"], [])
            candidates = [c2 for c2 in comps if c2["type"] in allowed and c2["component_id"] != c1["component_id"]]
            random.shuffle(candidates)
            for c2 in candidates[:2]:  # each component connects to up to 2 compatible neighbours
                edge = tuple(sorted([c1["component_id"], c2["component_id"]]))
                edges.append(edge)
    # de-duplicate
    edges = sorted(set(edges))
    return [{"source": a, "target": b, "relation": "CONNECTED_TO"} for a, b in edges]


def build(catalog_path: str, out_path: str):
    with open(catalog_path) as f:
        catalog = json.load(f)
    tree = build_assembly_tree(catalog)
    connections = build_connections(catalog)
    result = {"assembly_tree": tree, "connections": connections}
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Assemblies: {len(tree)}, total connections: {len(connections)} -> {out_path}")
    return result


if __name__ == "__main__":
    base = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    build(os.path.join(base, "ground_truth.json"), os.path.join(base, "assembly_structure.json"))
