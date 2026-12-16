"""Side-by-side projection vs. 2048-D neighborhood mismatch inspection and privacy-safe export."""
from __future__ import annotations

import csv
import io
import json
from typing import Sequence

import numpy as np

from .search import SearchIndex

DECISIONS = ("Aynı sorun", "Farklı sorun", "Etiket hatalı")


def _safe_csv_cell(value: object) -> str:
    text = str(value)
    if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n")):
        return "'" + text
    return text


def projection_neighbors(projection, row_id: str, k: int = 5) -> list[dict]:
    """Return top-k nearest neighbors by Euclidean distance in 2D/3D projection coordinates."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("Invalid k")
    row_ids = list(projection.row_ids)
    if row_id not in row_ids:
        raise ValueError("Unknown row ID")
    coords = np.asarray(projection.coordinates, dtype=np.float64)
    idx = row_ids.index(row_id)
    diffs = coords - coords[idx]
    dists = np.linalg.norm(diffs, axis=1)
    candidates = [i for i in range(len(row_ids)) if i != idx]
    candidates.sort(key=lambda i: (float(dists[i]), row_ids[i]))
    return [{"row_id": row_ids[i], "projection_distance": float(dists[i])} for i in candidates[:k]]


def embedding_neighbors(vectors, row_ids: Sequence[str], row_id: str, k: int = 5) -> list[dict]:
    """Return top-k nearest neighbors by exact cosine similarity in original 2048-D space."""
    index = SearchIndex(vectors, list(row_ids), role="sts")
    return index.neighbors(row_id, k=k, farthest=False)


def compare_neighborhoods(records: Sequence[dict], projection, vectors, row_id: str, k: int = 5) -> dict:
    """Compare top-k projection neighbors against top-k original 2048-D embedding neighbors."""
    lookup = {r["row_id"]: r["text"] for r in records}
    proj_rows = projection_neighbors(projection, row_id, k=k)
    emb_rows = embedding_neighbors(vectors, projection.row_ids, row_id, k=k)
    proj_ids = [r["row_id"] for r in proj_rows]
    emb_ids = [r["row_id"] for r in emb_rows]
    proj_set = set(proj_ids)
    emb_set = set(emb_ids)
    overlap = proj_set & emb_set
    denom = max(1, min(k, len(projection.row_ids) - 1))

    for row in proj_rows:
        row["text"] = lookup.get(row["row_id"], "")
        row["in_both"] = row["row_id"] in emb_set
    for row in emb_rows:
        row["text"] = lookup.get(row["row_id"], "")
        row["in_both"] = row["row_id"] in proj_set

    return {
        "source_id": row_id,
        "source_text": lookup.get(row_id, ""),
        "k": k,
        "projection_neighbors": proj_rows,
        "embedding_neighbors": emb_rows,
        "overlap_count": len(overlap),
        "overlap_rate": len(overlap) / denom,
        "only_in_projection": [i for i in proj_ids if i not in emb_set],
        "only_in_embedding": [i for i in emb_ids if i not in proj_set],
    }


def normalize_decision(source_id: str, target_id: str, decision: str, rationale: str = "") -> dict:
    """Validate and construct a review decision record."""
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Invalid source ID")
    if not isinstance(target_id, str) or not target_id.strip():
        raise ValueError("Invalid target ID")
    if decision not in DECISIONS:
        raise ValueError(f"Invalid decision: {decision}")
    if not isinstance(rationale, str):
        raise ValueError("Invalid rationale")
    return {
        "kayit_id": source_id,
        "hedef_id": target_id,
        "karar": decision,
        "gerekce": rationale.strip()[:500],
    }


def _build_export_rows(decisions: Sequence[dict], records: Sequence[dict] = (), include_text: bool = False) -> list[dict]:
    lookup = {r["row_id"]: r["text"] for r in records} if include_text else {}
    rows: list[dict] = []
    for item in decisions:
        clean = normalize_decision(
            item["kayit_id"],
            item["hedef_id"],
            item["karar"],
            item.get("gerekce", ""),
        )
        if include_text:
            clean["kayit_metni"] = lookup.get(clean["kayit_id"], "")
            clean["hedef_metni"] = lookup.get(clean["hedef_id"], "")
        rows.append(clean)
    return rows


def export_decisions_json(decisions: Sequence[dict], records: Sequence[dict] = (), include_text: bool = False) -> bytes:
    """Export mismatch decisions as JSON; omits record text by default for privacy."""
    rows = _build_export_rows(decisions, records=records, include_text=include_text)
    payload = {"schema": "anlamatlasi.mismatch.v1", "include_text": bool(include_text), "decisions": rows}
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")


def export_decisions_csv(decisions: Sequence[dict], records: Sequence[dict] = (), include_text: bool = False) -> bytes:
    """Export mismatch decisions as CSV with formula-injection protection; omits text by default."""
    rows = _build_export_rows(decisions, records=records, include_text=include_text)
    columns = ["kayit_id", "hedef_id", "karar", "gerekce"]
    if include_text:
        columns.extend(["kayit_metni", "hedef_metni"])
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_safe_csv_cell(row.get(col, "")) for col in columns])
    return buf.getvalue().encode("utf-8-sig")
