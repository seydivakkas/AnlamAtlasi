"""Repeatable Turkish retrieval benchmark: BM25, Bilge-embedding-1B, and Hybrid (RRF)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .config import Config
from .embedding import Engine, Settings
from .registry import ROOT
from .search import SearchIndex, turkish_fold

_TOKEN_RE = re.compile(r"[0-9a-zçğıöşü]+(?:[-_][0-9a-zçğıöşü]+)*", re.UNICODE)
SLICES = ("genel", "hata_kodu", "yazim_yanlisi", "olumsuzluk")


def tokenize(text: str) -> list[str]:
    """Turkish-aware tokenization preserving error codes (e.g., ERR-502, HTTP_403)."""
    folded = turkish_fold(text)
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(folded):
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]+", tok):
                if part and part != tok:
                    tokens.append(part)
    return tokens


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    category: str = ""


@dataclass(frozen=True)
class QueryCase:
    query_id: str
    query: str
    relevant_ids: tuple[str, ...]
    slices: tuple[str, ...] = ("genel",)


class BM25Index:
    """Zero-dependency Okapi BM25 index with Turkish folding and error-code tokens."""

    def __init__(self, documents: Sequence[Document], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("At least one document is required")
        self.ids = tuple(d.doc_id for d in documents)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate document IDs")
        self.k1 = float(k1)
        self.b = float(b)
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()
        for doc in documents:
            toks = tokenize(doc.text)
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1
        self._n = len(documents)
        self._avgdl = (sum(self._doc_lens) / self._n) if self._n else 0.0
        self._idf = {
            term: math.log(1.0 + (self._n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def rank(self, query: str, k: int = 10) -> list[dict]:
        if not isinstance(k, int) or k < 1:
            raise ValueError("Invalid k")
        q_tokens = tokenize(query)
        scores: list[tuple[float, str]] = []
        avgdl = self._avgdl or 1.0
        for doc_id, tf, dl in zip(self.ids, self._doc_tfs, self._doc_lens):
            score = 0.0
            for term in q_tokens:
                idf = self._idf.get(term)
                if idf is None:
                    continue
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                score += idf * (freq * (self.k1 + 1.0)) / denom
            scores.append((score, doc_id))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [{"doc_id": doc_id, "score": float(score)} for score, doc_id in scores[:k]]


def hybrid_rrf(
    bm25_results: Sequence[dict],
    vector_results: Sequence[dict],
    k: int = 10,
    rrf_k: int = 60,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
) -> list[dict]:
    """Combine BM25 and Bilge vector rankings via weighted Reciprocal Rank Fusion."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("Invalid k")
    fused: dict[str, float] = {}
    for rank_idx, row in enumerate((r for r in bm25_results if r.get("score", 0.0) > 0.0), start=1):
        did = row.get("doc_id", row.get("row_id"))
        fused[did] = fused.get(did, 0.0) + bm25_weight / (rrf_k + rank_idx)
    for rank_idx, row in enumerate(vector_results, start=1):
        did = row.get("doc_id", row.get("row_id"))
        fused[did] = fused.get(did, 0.0) + vector_weight / (rrf_k + rank_idx)
    ordered = sorted(fused.items(), key=lambda item: (-item[1], item[0]))
    return [{"doc_id": doc_id, "score": float(score)} for doc_id, score in ordered[:k]]


def _hit_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(did in relevant for did in ranked_ids[:k]) else 0.0


def _mrr_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int) -> float:
    for idx, did in enumerate(ranked_ids[:k], start=1):
        if did in relevant:
            return 1.0 / idx
    return 0.0


def evaluate_rankings(
    queries: Sequence[QueryCase],
    rankings_by_method: dict[str, dict[str, Sequence[str]]],
    k: int = 5,
) -> dict:
    """Compute overall and per-slice Hit@k, Hit@1, and MRR@k for each retrieval method."""
    if not queries:
        raise ValueError("At least one query is required")
    all_slices = list(dict.fromkeys([*SLICES, *(s for q in queries for s in q.slices)]))
    methods_report: dict[str, dict] = {}
    per_query_rows: list[dict] = []

    for method, per_qid in rankings_by_method.items():
        hit_k_vals: list[float] = []
        hit_1_vals: list[float] = []
        mrr_k_vals: list[float] = []
        slice_hits: dict[str, list[float]] = {s: [] for s in all_slices}
        for q in queries:
            ranked = list(per_qid.get(q.query_id, ()))
            rel = set(q.relevant_ids)
            hk = _hit_at_k(ranked, rel, k)
            h1 = _hit_at_k(ranked, rel, 1)
            mk = _mrr_at_k(ranked, rel, k)
            hit_k_vals.append(hk)
            hit_1_vals.append(h1)
            mrr_k_vals.append(mk)
            for s in q.slices:
                slice_hits[s].append(hk)
        n = len(queries)
        methods_report[method] = {
            "queries": n,
            f"hit@{k}": sum(hit_k_vals) / n,
            "hit@1": sum(hit_1_vals) / n,
            f"mrr@{k}": sum(mrr_k_vals) / n,
            "slices": {
                s: {
                    "queries": len(vals),
                    f"hit@{k}": (sum(vals) / len(vals)) if vals else None,
                }
                for s, vals in slice_hits.items()
                if vals
            },
        }

    for q in queries:
        rel = set(q.relevant_ids)
        entry = {
            "query_id": q.query_id,
            "query": q.query,
            "slices": list(q.slices),
            "relevant_ids": list(q.relevant_ids),
            "methods": {},
        }
        for method, per_qid in rankings_by_method.items():
            ranked = list(per_qid.get(q.query_id, ()))[:k]
            entry["methods"][method] = {
                "top_ids": ranked,
                f"hit@{k}": _hit_at_k(ranked, rel, k),
                "hit@1": _hit_at_k(ranked, rel, 1),
            }
        per_query_rows.append(entry)

    return {
        "k": k,
        "query_count": len(queries),
        "methods": methods_report,
        "per_query": per_query_rows,
    }


def load_corpus(path: Path, text_column: str = "Metin", id_column: str | None = None) -> list[Document]:
    """Load corpus documents from CSV, JSON, or JSONL (scales cleanly to 1,000+ rows)."""
    suffix = path.suffix.lower()
    docs: list[Document] = []
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for idx, row in enumerate(csv.DictReader(handle), start=1):
                text = (row.get(text_column) or "").strip()
                if not text:
                    continue
                did = (row.get(id_column) or f"doc-{idx:04d}") if id_column else f"doc-{idx:04d}"
                docs.append(Document(did, text, (row.get("Kategori") or row.get("category") or "").strip()))
    elif suffix == ".jsonl":
        with path.open("r", encoding="utf-8-sig") as handle:
            for idx, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                text = str(row.get(text_column, row.get("text", ""))).strip()
                if not text:
                    continue
                did = str(row.get(id_column or "doc_id", row.get("id", f"doc-{idx:04d}")))
                docs.append(Document(did, text, str(row.get("category", row.get("Kategori", "")))))
    elif suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        rows = raw["documents"] if isinstance(raw, dict) and "documents" in raw else raw
        for idx, row in enumerate(rows, start=1):
            text = str(row.get(text_column, row.get("text", ""))).strip()
            if not text:
                continue
            did = str(row.get(id_column or "doc_id", row.get("id", f"doc-{idx:04d}")))
            docs.append(Document(did, text, str(row.get("category", row.get("Kategori", "")))))
    else:
        raise ValueError(f"Unsupported corpus format: {suffix}")
    return docs


def load_queries(path: Path) -> tuple[list[QueryCase], list[Document]]:
    """Load labeled benchmark queries (JSON or JSONL) and any bundled extra documents."""
    suffix = path.suffix.lower()
    extra_docs: list[Document] = []
    if suffix == ".jsonl":
        raw_queries = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(payload, dict):
            raw_queries = payload.get("queries", [])
            for item in payload.get("extra_documents", []):
                extra_docs.append(Document(str(item["doc_id"]), str(item["text"]), str(item.get("category", ""))))
        else:
            raw_queries = payload
    else:
        raise ValueError(f"Unsupported query format: {suffix}")

    queries = [
        QueryCase(
            query_id=str(item["query_id"]),
            query=str(item["query"]),
            relevant_ids=tuple(str(r) for r in item["relevant_ids"]),
            slices=tuple(str(s) for s in item.get("slices", ["genel"])),
        )
        for item in raw_queries
    ]
    return queries, extra_docs


def run_benchmark(
    documents: Sequence[Document],
    queries: Sequence[QueryCase],
    *,
    doc_vectors=None,
    query_vectors=None,
    k: int = 5,
    rrf_k: int = 60,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
) -> dict:
    """Run BM25, and when real vectors are supplied, Bilge + Hybrid (RRF) evaluation."""
    bm25 = BM25Index(documents)
    pool_k = min(len(documents), max(k * 4, 20))
    rankings: dict[str, dict[str, list[str]]] = {"BM25": {}}
    bm25_raw: dict[str, list[dict]] = {}
    for q in queries:
        ranked = bm25.rank(q.query, k=pool_k)
        bm25_raw[q.query_id] = ranked
        rankings["BM25"][q.query_id] = [r["doc_id"] for r in ranked[:k]]

    if doc_vectors is not None and query_vectors is not None:
        doc_ids = [d.doc_id for d in documents]
        vec_index = SearchIndex(doc_vectors, doc_ids, role="document")
        rankings["Bilge"] = {}
        rankings["Hibrit (RRF)"] = {}
        for q, q_vec in zip(queries, query_vectors):
            vec_ranked = vec_index.rank(q_vec, k=pool_k, role="query")
            rankings["Bilge"][q.query_id] = [r["row_id"] for r in vec_ranked[:k]]
            fused = hybrid_rrf(
                bm25_raw[q.query_id],
                vec_ranked,
                k=k,
                rrf_k=rrf_k,
                bm25_weight=bm25_weight,
                vector_weight=vector_weight,
            )
            rankings["Hibrit (RRF)"][q.query_id] = [r["doc_id"] for r in fused[:k]]

    report = evaluate_rankings(queries, rankings, k=k)
    report["document_count"] = len(documents)
    return report


def format_markdown(report: dict, *, model_identity: str | None = None, device: str | None = None) -> str:
    """Format benchmark results as a clean Turkish Markdown report."""
    k = report["k"]
    lines = [
        "# Arama Kalitesi Değerlendirme Raporu (BM25 · Bilge · Hibrit)",
        "",
        f"- **Belge sayısı:** {report['document_count']}",
        f"- **Sorgu sayısı:** {report['query_count']}",
        f"- **Ana metrik:** `Hit@{k}` (ilk {k} sonuçta en az bir doğru eşleşme oranı)",
    ]
    if model_identity:
        lines.append(f"- **Bilge model SHA-256:** `{model_identity[:16]}…` (Cihaz: `{device}`)")
    lines.extend(["", "## Genel Karşılaştırma", "", f"| Yöntem | Sorgu | Hit@{k} | Hit@1 | MRR@{k} |", "| --- | ---: | ---: | ---: | ---: |"])
    for method, stats in report["methods"].items():
        lines.append(
            f"| {method} | {stats['queries']} | {stats[f'hit@{k}']:.1%} | {stats['hit@1']:.1%} | {stats[f'mrr@{k}']:.3f} |"
        )

    slice_labels = {
        "genel": "Genel",
        "hata_kodu": "Hata kodu",
        "yazim_yanlisi": "Yazım yanlışı",
        "olumsuzluk": "Olumsuzluk",
    }
    present_slices = list(dict.fromkeys(s for m in report["methods"].values() for s in m["slices"]))
    if present_slices:
        methods = list(report["methods"].keys())
        header = "| Kırılım | Sorgu | " + " | ".join(f"{m} Hit@{k}" for m in methods) + " |"
        sep = "| --- | ---: | " + " | ".join("---:" for _ in methods) + " |"
        lines.extend(["", f"## Alt Kırılımlar (Hit@{k})", "", header, sep])
        for s in present_slices:
            first_m = report["methods"][methods[0]]["slices"].get(s, {})
            cnt = first_m.get("queries", 0)
            vals = []
            for m in methods:
                val = report["methods"][m]["slices"].get(s, {}).get(f"hit@{k}")
                vals.append("—" if val is None else f"{val:.1%}")
            lines.append(f"| {slice_labels.get(s, s)} | {cnt} | " + " | ".join(vals) + " |")

    return "\n".join(lines) + "\n"


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AnlamAtlası BM25 / Bilge / Hibrit arama kalitesi benchmark aracı.")
    parser.add_argument("--corpus", type=Path, default=ROOT / "examples/turkce-kategoriler.csv")
    parser.add_argument("--queries", type=Path, default=ROOT / "examples/search_benchmark_queries.json")
    parser.add_argument("--text-column", default="Metin")
    parser.add_argument("--id-column", default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model-path", type=Path, default=ROOT / Config().model_path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--bm25-only", action="store_true", help="Yalnızca BM25 çalıştır (Bilge yüklemeden).")
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    docs = load_corpus(args.corpus, text_column=args.text_column, id_column=args.id_column)
    queries, extra_docs = load_queries(args.queries)
    existing_ids = {d.doc_id for d in docs}
    for extra in extra_docs:
        if extra.doc_id not in existing_ids:
            docs.append(extra)
            existing_ids.add(extra.doc_id)

    doc_vectors = query_vectors = None
    model_identity = device = None
    if not args.bm25_only:
        engine = Engine(Settings(args.model_path, device=args.device, allow_custom_code=True))
        try:
            doc_vectors = engine.encode([d.text for d in docs], prompt="document")
            query_vectors = engine.encode([q.query for q in queries], prompt="query")
            model_identity = engine.identity
            device = engine.device
        finally:
            engine.close()

    report = run_benchmark(docs, queries, doc_vectors=doc_vectors, query_vectors=query_vectors, k=args.k)
    md = format_markdown(report, model_identity=model_identity, device=device)
    print(md)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
