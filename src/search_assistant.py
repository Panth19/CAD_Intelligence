"""
Engineering Intelligence Assistant
=====================================
A rule-based natural-language query engine over the structured DB + graph.
No external LLM call is required for this to work end-to-end (keeping the
whole pipeline self-contained and reproducible); the parsing approach
mirrors what a RAG/agent layer would eventually dispatch as structured
queries. Recognizes:
  - "components/brackets with more than N holes/features"
  - "components in <assembly>"
  - "components connected to <component_id or assembly>"
  - "show me all <type> connected to <assembly>"
  - "how many <type> are there"
  - free text -> falls back to keyword match over type/assembly
"""
import re
import sqlite3


FEATURE_COLS = {
    "hole": "detected_holes", "holes": "detected_holes",
    "planar": "detected_planar", "plane": "detected_planar", "planes": "detected_planar",
    "cylindrical": "detected_cylindrical", "cylinder": "detected_cylindrical",
    "fillet": "detected_fillets", "fillets": "detected_fillets",
    "chamfer": "detected_chamfers", "chamfers": "detected_chamfers",
}

KNOWN_TYPES = ["bracket", "panel", "housing", "cover", "gear", "shaft", "connector", "fastener", "support"]


def _row_to_dict(row):
    return {k: row[k] for k in row.keys() if k != "raw_json"}


def query(conn: sqlite3.Connection, text: str) -> dict:
    t = text.lower().strip()
    cur = conn.cursor()

    # Pattern: "<type>s with more than N <feature>"
    m = re.search(r"(?:more than|over|at least|>)\s*(\d+)\s*(\w+)", t)
    if m:
        n = int(m.group(1))
        feat_word_raw = m.group(2)
        feat_word = feat_word_raw.rstrip("s") if feat_word_raw.rstrip("s") in FEATURE_COLS else feat_word_raw
        col = FEATURE_COLS.get(feat_word_raw) or FEATURE_COLS.get(feat_word)
        if col:
            type_filter = next((ty for ty in KNOWN_TYPES if ty in t), None)
            sql = f"SELECT component_id, type, assembly, {col} as value FROM components WHERE {col} > ?"
            params = [n]
            if type_filter:
                sql += " AND LOWER(type) = ?"
                params.append(type_filter)
            sql += " ORDER BY value DESC"
            rows = cur.execute(sql, params).fetchall()
            return {
                "interpreted_as": f"components{' of type ' + type_filter if type_filter else ''} with {col.replace('detected_', '')} > {n}",
                "sql": sql, "count": len(rows),
                "results": [dict(r) for r in rows],
            }

    # Pattern: "connected to <assembly or component>"
    m = re.search(r"connected to (the )?([\w\s]+)", t)
    if m:
        target_raw = m.group(2).strip()
        assembly_match = None
        for asm in ["dashboard", "center console", "seat assembly", "door module", "trunk module"]:
            if asm in target_raw:
                assembly_match = asm
                break
        type_filter = next((ty for ty in KNOWN_TYPES if ty in t.split("connected")[0]), None)
        if assembly_match:
            sql = """
                SELECT DISTINCT c2.component_id, c2.type, c2.assembly FROM connections co
                JOIN components c1 ON co.source = c1.component_id
                JOIN components c2 ON co.target = c2.component_id
                WHERE LOWER(c1.assembly) = ?
            """
            params = [assembly_match]
            if type_filter:
                sql += " AND LOWER(c2.type) = ?"
                params.append(type_filter)
            rows = cur.execute(sql, params).fetchall()
            return {
                "interpreted_as": f"components connected to components in the {assembly_match} assembly"
                                  + (f" (filtered to type={type_filter})" if type_filter else ""),
                "sql": sql, "count": len(rows), "results": [dict(r) for r in rows],
            }
        else:
            comp_id_match = re.search(r"(COMP_\d+)", text, re.IGNORECASE)
            if comp_id_match:
                cid = comp_id_match.group(1).upper()
                sql = """
                    SELECT c2.component_id, c2.type, c2.assembly FROM connections co
                    JOIN components c2 ON co.target = c2.component_id
                    WHERE co.source = ?
                """
                rows = cur.execute(sql, [cid]).fetchall()
                return {"interpreted_as": f"components connected to {cid}", "sql": sql,
                        "count": len(rows), "results": [dict(r) for r in rows]}

    # Pattern: "components in <assembly>" / "show me all <type>"
    m = re.search(r"in (the )?([\w\s]+?)( assembly)?$", t)
    if m and any(asm in t for asm in ["dashboard", "center console", "seat assembly", "door module", "trunk module"]):
        assembly_match = next(asm for asm in ["dashboard", "center console", "seat assembly", "door module", "trunk module"] if asm in t)
        type_filter = next((ty for ty in KNOWN_TYPES if ty in t), None)
        sql = "SELECT component_id, type, assembly FROM components WHERE LOWER(assembly) = ?"
        params = [assembly_match]
        if type_filter:
            sql += " AND LOWER(type) = ?"
            params.append(type_filter)
        rows = cur.execute(sql, params).fetchall()
        return {"interpreted_as": f"components in {assembly_match}" + (f" of type {type_filter}" if type_filter else ""),
                "sql": sql, "count": len(rows), "results": [dict(r) for r in rows]}

    # Pattern: "how many <type>"
    m = re.search(r"how many (\w+)", t)
    if m:
        type_filter = next((ty for ty in KNOWN_TYPES if ty in t), None)
        if type_filter:
            sql = "SELECT COUNT(*) as n FROM components WHERE LOWER(type) = ?"
            row = cur.execute(sql, [type_filter]).fetchone()
            return {"interpreted_as": f"count of {type_filter} components", "sql": sql,
                    "count": row["n"], "results": []}

    # Fallback: keyword match on type/assembly
    type_filter = next((ty for ty in KNOWN_TYPES if ty in t), None)
    if type_filter:
        sql = "SELECT component_id, type, assembly FROM components WHERE LOWER(type) = ?"
        rows = cur.execute(sql, [type_filter]).fetchall()
        return {"interpreted_as": f"components of type {type_filter} (fallback keyword match)",
                "sql": sql, "count": len(rows), "results": [dict(r) for r in rows]}

    return {"interpreted_as": "no confident interpretation - try: "
                               "'brackets with more than 4 holes', 'components in dashboard', "
                               "'components connected to center console', 'how many gears'",
            "sql": None, "count": 0, "results": []}
