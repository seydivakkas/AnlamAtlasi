"""Unified two-period topic clustering and proportional share-shift (pp) analysis."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, replace
import numpy as np

from .clustering import ClusterConfig, cluster, label_clusters
from .projection import matrix
from .search import turkish_fold

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%d.%m.%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d-%m-%Y",
)

_DATE_NAME_PRIORITY = (
    "tarih",
    "talep_tarihi",
    "olusturma_tarihi",
    "kayit_tarihi",
    "date",
    "created_at",
    "timestamp",
)


class EmergingTopicsError(ValueError):
    """Domain validation error for period comparison."""


@dataclass(frozen=True)
class TopicComparisonRow:
    topic_id: int
    title: str
    keywords: tuple[str, ...]
    count_a: int
    count_b: int
    share_a_pct: float
    share_b_pct: float
    delta_pp: float
    is_emerging: bool
    status: str
    representative_texts: tuple[str, ...]
    samples_a: tuple[dict, ...]
    samples_b: tuple[dict, ...]
    period_b_record_ids: tuple[str, ...]


@dataclass(frozen=True)
class PeriodComparisonReport:
    total_a: int
    total_b: int
    has_overlap: bool
    threshold_pp: float
    min_count_b: int
    topics: tuple[TopicComparisonRow, ...]

    @property
    def emerging_topics(self) -> tuple[TopicComparisonRow, ...]:
        return tuple(t for t in self.topics if t.is_emerging)

    @property
    def has_growth_alert(self) -> bool:
        return len(self.emerging_topics) > 0


def parse_date_value(raw) -> dt.date | None:
    if raw is None:
        return None
    if isinstance(raw, dt.datetime):
        return raw.date()
    if isinstance(raw, dt.date):
        return raw
    text = str(raw).strip()
    if not text:
        return None
    # Strip trailing Z or timezone / time portion for ISO timestamps
    iso_match = re.match(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?$", text)
    if iso_match:
        try:
            return dt.date.fromisoformat(iso_match.group(1))
        except ValueError:
            return None
    head = text.split()[0]
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(head, fmt).date()
        except ValueError:
            continue
    return None


def detect_date_columns(records: list[dict], min_ratio: float = 0.6) -> list[str]:
    if not records:
        return []
    keys = sorted({k for r in records for k in r.get("metadata", {})})
    matched: list[str] = []
    for key in keys:
        non_empty = 0
        parsed = 0
        for row in records:
            val = row.get("metadata", {}).get(key)
            if val is None or not str(val).strip():
                continue
            non_empty += 1
            if parse_date_value(val) is not None:
                parsed += 1
        if non_empty > 0 and (parsed / non_empty) >= min_ratio:
            matched.append(key)

    def _priority(col: str) -> tuple[int, str]:
        folded = turkish_fold(col)
        for idx, candidate in enumerate(_DATE_NAME_PRIORITY):
            if folded == candidate or candidate in folded:
                return (idx, col)
        return (len(_DATE_NAME_PRIORITY), col)

    return sorted(matched, key=_priority)


def date_bounds(records: list[dict], column: str) -> tuple[dt.date, dt.date]:
    dates = [
        d
        for d in (parse_date_value(r.get("metadata", {}).get(column)) for r in records)
        if d is not None
    ]
    if not dates:
        raise EmergingTopicsError(f"'{column}' sütununda geçerli tarih değeri bulunamadı.")
    return min(dates), max(dates)


def split_periods(
    records: list[dict],
    column: str,
    period_a: tuple[dt.date, dt.date],
    period_b: tuple[dt.date, dt.date],
) -> tuple[list[dict], list[dict], list[dict], bool]:
    start_a, end_a = period_a
    start_b, end_b = period_b
    if start_a > end_a:
        raise EmergingTopicsError("Dönem A başlangıç tarihi bitiş tarihinden sonra olamaz.")
    if start_b > end_b:
        raise EmergingTopicsError("Dönem B başlangıç tarihi bitiş tarihinden sonra olamaz.")

    has_overlap = max(start_a, start_b) <= min(end_a, end_b)
    records_a: list[dict] = []
    records_b: list[dict] = []
    union_records: list[dict] = []
    seen_union: set[str] = set()

    for row in records:
        parsed = parse_date_value(row.get("metadata", {}).get(column))
        if parsed is None:
            continue
        in_a = start_a <= parsed <= end_a
        in_b = start_b <= parsed <= end_b
        if in_a:
            records_a.append(row)
        if in_b:
            records_b.append(row)
        if (in_a or in_b) and row["row_id"] not in seen_union:
            seen_union.add(row["row_id"])
            union_records.append(row)

    if not records_a:
        raise EmergingTopicsError("Dönem A aralığında hiç kayıt bulunamadı.")
    if not records_b:
        raise EmergingTopicsError("Dönem B aralığında hiç kayıt bulunamadı.")
    if len(union_records) < 2:
        raise EmergingTopicsError("Kümeleme için iki dönemde toplam en az 2 kayıt gereklidir.")
    return records_a, records_b, union_records, has_overlap


def _rank_by_centroid(vectors: np.ndarray, indices: list[int]) -> list[int]:
    if not indices:
        return []
    sub = vectors[indices]
    centroid = sub.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if norm > 1e-8:
        centroid = centroid / norm
    sims = sub @ centroid
    ranked_pairs = sorted(zip(indices, sims), key=lambda pair: (-float(pair[1]), pair[0]))
    return [idx for idx, _ in ranked_pairs]


def compare_periods(
    records_a: list[dict],
    records_b: list[dict],
    union_records: list[dict],
    union_vectors,
    cluster_config: ClusterConfig | None = None,
    threshold_pp: float = 5.0,
    min_count_b: int = 2,
    drawer_limit: int = 6,
    has_overlap: bool = False,
) -> PeriodComparisonReport:
    if not records_a or not records_b:
        raise EmergingTopicsError("Her iki dönemde de en az bir kayıt bulunmalıdır.")
    if threshold_pp < 0:
        raise EmergingTopicsError("Yüzde puan eşiği negatif olamaz.")
    if min_count_b < 1:
        raise EmergingTopicsError("Minimum Dönem B kayıt eşiği en az 1 olmalıdır.")

    vecs = matrix(union_vectors, 2)
    if len(vecs) != len(union_records):
        raise EmergingTopicsError("Birleşik kayıt sayısı ile vektör sayısı eşleşmiyor.")

    cfg = cluster_config or ClusterConfig(method="kmeans", k=min(5, len(union_records)), seed=42)
    if cfg.method == "kmeans" and cfg.k > len(union_records):
        cfg = replace(cfg, k=max(2, len(union_records)))

    labels = cluster(vecs, cfg)
    texts = [r["text"] for r in union_records]
    keyword_map = label_clusters(texts, labels, top=4)

    ids_a = {r["row_id"] for r in records_a}
    ids_b = {r["row_id"] for r in records_b}
    total_a = len(records_a)
    total_b = len(records_b)

    id_to_union_idx = {r["row_id"]: idx for idx, r in enumerate(union_records)}
    unique_topics = sorted(int(x) for x in np.unique(labels))

    rows: list[TopicComparisonRow] = []
    for topic_id in unique_topics:
        union_indices = [idx for idx, lbl in enumerate(labels) if int(lbl) == topic_id]
        ranked_union = _rank_by_centroid(vecs, union_indices)

        a_indices = [id_to_union_idx[r["row_id"]] for r in records_a if int(labels[id_to_union_idx[r["row_id"]]]) == topic_id]
        b_indices = [id_to_union_idx[r["row_id"]] for r in records_b if int(labels[id_to_union_idx[r["row_id"]]]) == topic_id]

        count_a = len(a_indices)
        count_b = len(b_indices)
        share_a = (100.0 * count_a) / total_a
        share_b = (100.0 * count_b) / total_b
        delta_pp = share_b - share_a

        keywords = tuple(keyword_map.get(topic_id, ()))
        if topic_id < 0:
            title = "Küme Dışı / Sınıflandırılmamış"
            is_emerging = False
            status = "noise"
        else:
            kw_text = ", ".join(keywords) if keywords else "genel talepler"
            title = f"Konu {topic_id + 1} · {kw_text}"
            is_emerging = (delta_pp >= threshold_pp) and (count_b >= min_count_b)
            if is_emerging:
                status = "emerging"
            elif delta_pp <= -threshold_pp:
                status = "declining"
            else:
                status = "stable"

        rep_texts = tuple(union_records[idx]["text"] for idx in ranked_union[:3])
        ranked_a = _rank_by_centroid(vecs, list(dict.fromkeys(a_indices)))
        ranked_b = _rank_by_centroid(vecs, list(dict.fromkeys(b_indices)))

        samples_a = tuple(union_records[idx] for idx in ranked_a[:drawer_limit] if union_records[idx]["row_id"] in ids_a)
        samples_b = tuple(union_records[idx] for idx in ranked_b[:drawer_limit] if union_records[idx]["row_id"] in ids_b)
        b_record_ids = tuple(union_records[idx]["row_id"] for idx in ranked_b if union_records[idx]["row_id"] in ids_b)

        rows.append(
            TopicComparisonRow(
                topic_id=topic_id,
                title=title,
                keywords=keywords,
                count_a=count_a,
                count_b=count_b,
                share_a_pct=share_a,
                share_b_pct=share_b,
                delta_pp=delta_pp,
                is_emerging=is_emerging,
                status=status,
                representative_texts=rep_texts,
                samples_a=samples_a,
                samples_b=samples_b,
                period_b_record_ids=b_record_ids,
            )
        )

    rows.sort(
        key=lambda r: (
            r.topic_id < 0,
            not r.is_emerging,
            -round(r.delta_pp, 6),
            -r.count_b,
            r.topic_id,
        )
    )

    return PeriodComparisonReport(
        total_a=total_a,
        total_b=total_b,
        has_overlap=has_overlap,
        threshold_pp=threshold_pp,
        min_count_b=min_count_b,
        topics=tuple(rows),
    )
