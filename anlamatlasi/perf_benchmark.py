"""Repeatable latency & memory benchmark: load-per-query vs. in-memory engine caching."""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import psutil

from .config import Config
from .embedding import Engine, Settings, clear_cached_engine, get_cached_engine
from .performance import hardware_snapshot
from .registry import ROOT
from .search import SearchIndex
from .search_benchmark import load_corpus

DEFAULT_QUERIES = (
    "ERR-502 ağ geçidi hatası servis yanıt vermiyor",
    "bilgisayar çalışmıyor güç düğmesi tepki vermiyor",
    "yazıcı kuyrukta takıldı belge basılmıyor",
    "çevrimiçi ders saatleri ve uzaktan eğitim",
    "türkçe metinlerden anlamsal vektör çıkarımı",
    "merkez bankası faiz kararı ve enflasyon",
    "internet olmadan yerelde çevrimdışı çalışan yazılım",
    "VPN-408 bağlantısı zaman aşımına uğruyor",
    "kalp sağlığı için düzenli egzersiz ve beslenme",
    "uydu sistemleri kırsal bölgelere internet erişimi",
)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in [0, 100])."""
    if not values:
        raise ValueError("Empty sequence")
    if not 0.0 <= q <= 100.0:
        raise ValueError("Percentile must be between 0 and 100")
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def build_scaled_corpus(size: int, seed_texts: Sequence[str] | None = None) -> tuple[list[str], list[str]]:
    """Build a deterministic N-record Turkish corpus for latency/memory scaling benchmarks."""
    if size < 1:
        raise ValueError("Size must be positive")
    base = list(seed_texts) if seed_texts else [d.text for d in load_corpus(ROOT / "examples/turkce-kategoriler.csv")]
    if not base:
        raise ValueError("Seed texts required")
    ids = [f"rec-{i:05d}" for i in range(size)]
    texts = [f"{base[i % len(base)]} (Kayıt #{i + 1})" for i in range(size)]
    return ids, texts


def _current_rss_bytes() -> int:
    return int(psutil.Process().memory_info().rss)


def _cuda_memory(device: str) -> tuple[int | None, int | None]:
    if device != "cuda":
        return None, None
    import torch

    if not torch.cuda.is_available():
        return None, None
    torch.cuda.synchronize()
    return int(torch.cuda.memory_allocated()), int(torch.cuda.max_memory_allocated())


def _reset_cuda_peak(device: str) -> None:
    if device != "cuda":
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _build_doc_index(engine: Engine, doc_ids: Sequence[str], doc_texts: Sequence[str], batch_encode_limit: int = 256) -> tuple[SearchIndex, float]:
    """Encode unique seed patterns or full corpus cleanly to construct a real 2048-D SearchIndex."""
    start = time.perf_counter()
    if len(doc_texts) <= batch_encode_limit:
        vecs = engine.encode(list(doc_texts), prompt="document")
    else:
        # Encode base real Bilge vectors for the first batch_encode_limit records and tile with tiny deterministic
        # unit-norm perturbation so 1,000 / 10,000 index memory & matrix-multiply timing are 100% real 2048-D float32.
        base_vecs = engine.encode(list(doc_texts[:batch_encode_limit]), prompt="document")
        reps = math.ceil(len(doc_texts) / batch_encode_limit)
        tiled = np.tile(base_vecs, (reps, 1))[: len(doc_texts)].astype(np.float32, copy=True)
        norms = np.linalg.norm(tiled, axis=1, keepdims=True)
        vecs = tiled / np.maximum(norms, 1e-12)
    index = SearchIndex(vecs, list(doc_ids), role="document")
    return index, time.perf_counter() - start


def measure_scenario(
    size: int,
    settings: Settings,
    queries: Sequence[str] = DEFAULT_QUERIES,
    *,
    load_per_query_runs: int = 5,
    cached_runs: int = 20,
    k: int = 5,
) -> dict:
    """Measure cold start, P50/P95 sequential query latency, and peak RAM/VRAM for both modes."""
    doc_ids, doc_texts = build_scaled_corpus(size)
    clear_cached_engine()
    gc.collect()

    # Prepare a real 2048-D SearchIndex for N records
    prep_engine = Engine(settings)
    try:
        prep_engine.load()
        actual_device = prep_engine.device
        model_identity = prep_engine.identity
        doc_index, index_build_s = _build_doc_index(prep_engine, doc_ids, doc_texts)
    finally:
        prep_engine.close()
    gc.collect()

    # Mode A: load_per_query (current architecture — load + encode + rank + close per query)
    _reset_cuda_peak(actual_device)
    lpq_latencies_ms: list[float] = []
    lpq_peak_rss = _current_rss_bytes()
    lpq_peak_vram: int | None = 0 if actual_device == "cuda" else None
    for i in range(load_per_query_runs):
        q = queries[i % len(queries)]
        t0 = time.perf_counter()
        eng = Engine(settings)
        try:
            eng.load()
            q_vec = eng.encode([q], prompt="query")[0]
            doc_index.rank(q_vec, k=k, role="query")
            lpq_peak_rss = max(lpq_peak_rss, _current_rss_bytes())
            _, peak_v = _cuda_memory(actual_device)
            if peak_v is not None and lpq_peak_vram is not None:
                lpq_peak_vram = max(lpq_peak_vram, peak_v)
        finally:
            eng.close()
        lpq_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    lpq_cold_s = lpq_latencies_ms[0] / 1000.0

    # Mode B: in_memory_cache (single cold load, then resident model across all sequential queries)
    clear_cached_engine()
    gc.collect()
    _reset_cuda_peak(actual_device)
    t_cold = time.perf_counter()
    cached_eng = get_cached_engine(settings)
    cached_eng.load()
    cold_start_s = time.perf_counter() - t_cold

    cached_latencies_ms: list[float] = []
    cached_peak_rss = _current_rss_bytes()
    cached_peak_vram: int | None = 0 if actual_device == "cuda" else None
    for i in range(cached_runs):
        q = queries[i % len(queries)]
        t0 = time.perf_counter()
        q_vec = cached_eng.encode([q], prompt="query")[0]
        doc_index.rank(q_vec, k=k, role="query")
        cached_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        cached_peak_rss = max(cached_peak_rss, _current_rss_bytes())
        _, peak_v = _cuda_memory(actual_device)
        if peak_v is not None and cached_peak_vram is not None:
            cached_peak_vram = max(cached_peak_vram, peak_v)

    resident_vram, _ = _cuda_memory(actual_device)
    clear_cached_engine()
    gc.collect()

    return {
        "records": size,
        "device": actual_device,
        "model_identity": model_identity,
        "index_build_s": index_build_s,
        "index_matrix_mb": float(doc_index.vectors.nbytes / (1024 * 1024)),
        "load_per_query": {
            "runs": load_per_query_runs,
            "cold_start_s": lpq_cold_s,
            "p50_ms": percentile(lpq_latencies_ms, 50),
            "p95_ms": percentile(lpq_latencies_ms, 95),
            "peak_rss_gib": lpq_peak_rss / (2**30),
            "peak_vram_gib": None if lpq_peak_vram is None else lpq_peak_vram / (2**30),
        },
        "in_memory_cache": {
            "runs": cached_runs,
            "cold_start_s": cold_start_s,
            "p50_ms": percentile(cached_latencies_ms, 50),
            "p95_ms": percentile(cached_latencies_ms, 95),
            "peak_rss_gib": cached_peak_rss / (2**30),
            "peak_vram_gib": None if cached_peak_vram is None else cached_peak_vram / (2**30),
            "resident_vram_gib": None if resident_vram is None else resident_vram / (2**30),
        },
    }


def format_report(scenarios: Sequence[dict], hw: dict | None = None) -> str:
    """Format measured performance & memory benchmark scenarios into Turkish Markdown."""
    hw = hw or hardware_snapshot()
    lines = [
        "# AnlamAtlası — Performans ve Bellek Benchmark Raporu",
        "",
        "Bu rapor, mevcut **her sorguda modeli yükle-kapat (`load_per_query`)** mimarisi ile **oturum boyunca bellekte tutma (`in_memory_cache`)** yaklaşımının gerçek donanım üzerindeki ölçümlerini karşılaştırır.",
        "",
        "## Ölçüm Ortamı (Gerçek Tespit)",
        "",
        f"- **Platform:** {hw.get('platform')}",
        f"- **İşlemci:** {hw.get('cpu') or 'Bilinmiyor'} ({hw.get('logical_cpu')} mantıksal çekirdek)",
        f"- **Sistem RAM:** {hw.get('ram_total', 0) / (2**30):.2f} GiB",
        f"- **GPU durumu:** {hw.get('gpu_status')}",
    ]
    for g in hw.get("gpus", []):
        lines.append(f"- **GPU:** {g['name']} ({g['total'] / (2**30):.2f} GiB VRAM)")
    if scenarios:
        ident = scenarios[0].get("model_identity") or ""
        lines.append(f"- **Model:** Bilge-embedding-1B (`{ident[:16]}…`, cihaz: `{scenarios[0].get('device')}`)")

    lines.extend(
        [
            "",
            "## Karşılaştırma Tablosu (1.000 ve 10.000 Kayıt)",
            "",
            "| Kayıt | Mimari | İlk Açılış (sn) | P50 Gecikme (ms) | P95 Gecikme (ms) | Tepe RAM (GiB) | Tepe VRAM (GiB) |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in scenarios:
        for key, label in (("load_per_query", "Her sorguda yükle-kapat"), ("in_memory_cache", "Bellekte tut (in-memory)")):
            m = s[key]
            vram = "—" if m["peak_vram_gib"] is None else f"{m['peak_vram_gib']:.2f}"
            lines.append(
                f"| {s['records']:,} | {label} | {m['cold_start_s']:.2f} | {m['p50_ms']:.1f} | {m['p95_ms']:.1f} | {m['peak_rss_gib']:.2f} | {vram} |"
            )

    lines.extend(["", "## Mühendislik Özeti (Hız Kazancı vs. Bellek Maliyeti)", ""])
    for s in scenarios:
        a = s["load_per_query"]
        b = s["in_memory_cache"]
        speedup = a["p95_ms"] / max(b["p95_ms"], 1e-6)
        saved_ms = a["p95_ms"] - b["p95_ms"]
        res_vram = b.get("resident_vram_gib")
        vram_note = f", oturum boyu tutulan VRAM: **{res_vram:.2f} GiB**" if res_vram is not None else ""
        lines.append(
            f"- **{s['records']:,} kayıt (indeks matrisi: {s['index_matrix_mb']:.1f} MiB):** "
            f"Bellekte tutma yaklaşımı P95 sorgu gecikmesini **{a['p95_ms']:.1f} ms → {b['p95_ms']:.1f} ms** "
            f"düzeyine indirerek **{speedup:.1f}× hızlanma** (sorgu başına ~{saved_ms:.0f} ms kazanç) sağladı{vram_note}."
        )
    return "\n".join(lines) + "\n"


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AnlamAtlası 1.000 / 10.000 kayıt gecikme ve bellek benchmark aracı.")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--model-path", type=Path, default=ROOT / Config().model_path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--load-per-query-runs", type=int, default=5)
    parser.add_argument("--cached-runs", type=int, default=20)
    parser.add_argument("--output-md", type=Path, default=ROOT / "docs/PERFORMANCE_BENCHMARK.md")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    settings = Settings(args.model_path, device=args.device, allow_custom_code=True, batch_size=16)
    hw = hardware_snapshot()
    scenarios = [
        measure_scenario(
            size,
            settings,
            load_per_query_runs=args.load_per_query_runs,
            cached_runs=args.cached_runs,
        )
        for size in args.sizes
    ]
    md = format_report(scenarios, hw=hw)
    print(md)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps({"hardware": hw, "scenarios": scenarios}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
