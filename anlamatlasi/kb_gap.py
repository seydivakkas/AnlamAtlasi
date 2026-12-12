"""Knowledge Base Coverage Gap Analysis (Aşama 2) and editorial decision export."""
from __future__ import annotations

import csv
import io
import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
import numpy as np

from .clustering import ClusterConfig, cluster, label_clusters
from .projection import matrix
from .search import turkish_fold

DECISION_ACTIONS = ("Yeni makale gerekli", "Mevcut makaleyi güncelle")

_TITLE_KEYS = ("baslik", "makale_basligi", "title", "konu", "makale_id", "id")


class KBGapError(ValueError):
    """Domain error for knowledge base gap analysis."""


@dataclass(frozen=True)
class TicketMatch:
    row_id: str
    text: str
    nearest_article_id: str
    nearest_article_title: str
    nearest_article_text: str
    similarity: float
    below_threshold: bool


@dataclass(frozen=True)
class TopicGapRow:
    topic_id: int
    title: str
    keywords: tuple[str, ...]
    ticket_count: int
    weak_count: int
    weak_ratio_pct: float
    mean_best_similarity: float
    max_best_similarity: float
    coverage_gap: float
    priority_score: float
    nearest_article_id: str
    nearest_article_title: str
    nearest_article_text: str
    nearest_article_similarity: float
    sample_tickets: tuple[TicketMatch, ...]


@dataclass(frozen=True)
class KBGapReport:
    total_tickets: int
    total_articles: int
    total_weak_tickets: int
    threshold: float
    topics: tuple[TopicGapRow, ...]
    ticket_matches: tuple[TicketMatch, ...]


@dataclass(frozen=True)
class EditorialDecision:
    target_key: str
    target_type: str
    title: str
    action: str
    nearest_article_title: str
    nearest_similarity: float
    ticket_count: int
    note: str
    updated_at: str

    def __post_init__(self):
        if self.action not in DECISION_ACTIONS:
            raise KBGapError(f"Geçersiz editör kararı: {self.action}")
        if not self.target_key.strip() or not self.title.strip():
            raise KBGapError("Karar hedefi ve başlığı boş olamaz.")


def article_title(article: dict) -> str:
    meta = article.get("metadata", {})
    folded_map = {turkish_fold(k): v for k, v in meta.items() if v is not None and str(v).strip()}
    for candidate in _TITLE_KEYS:
        if candidate in folded_map:
            return str(folded_map[candidate]).strip()
    raw = str(article.get("text", "")).strip()
    return (raw[:58] + "…") if len(raw) > 58 else (raw or article.get("row_id", "Makale"))


def analyze_kb_gaps(
    tickets: list[dict],
    articles: list[dict],
    ticket_vectors,
    article_vectors,
    threshold: float = 0.65,
    cluster_config: ClusterConfig | None = None,
    fixed_topic: dict | None = None,
    sample_limit: int = 8,
) -> KBGapReport:
    if not tickets:
        raise KBGapError("Analiz için en az bir destek talebi gereklidir.")
    if not articles:
        raise KBGapError("Analiz için en az bir yardım makalesi gereklidir.")
    if not -1.0 <= threshold <= 1.0:
        raise KBGapError("Benzerlik eşiği -1.0 ile 1.0 arasında olmalıdır.")

    t_vecs = matrix(ticket_vectors, 1)
    a_vecs = matrix(article_vectors, 1)
    if len(t_vecs) != len(tickets):
        raise KBGapError("Talep sayısı ile talep vektör sayısı eşleşmiyor.")
    if len(a_vecs) != len(articles):
        raise KBGapError("Makale sayısı ile makale vektör sayısı eşleşmiyor.")

    sim_matrix = t_vecs @ a_vecs.T  # (N_tickets, M_articles)
    best_indices = np.argmax(sim_matrix, axis=1)
    best_scores = sim_matrix[np.arange(len(tickets)), best_indices]

    art_titles = [article_title(a) for a in articles]
    ticket_matches: list[TicketMatch] = []
    for idx, rec in enumerate(tickets):
        j = int(best_indices[idx])
        score = float(best_scores[idx])
        ticket_matches.append(
            TicketMatch(
                row_id=rec["row_id"],
                text=rec["text"],
                nearest_article_id=articles[j]["row_id"],
                nearest_article_title=art_titles[j],
                nearest_article_text=articles[j]["text"],
                similarity=score,
                below_threshold=score < threshold,
            )
        )

    if fixed_topic is not None:
        fixed_id = int(fixed_topic.get("topic_id", 0))
        labels = np.full(len(tickets), fixed_id, dtype=int)
        keyword_map = {fixed_id: list(fixed_topic.get("keywords", ()))}
        fixed_title = str(fixed_topic.get("title", f"Konu {fixed_id + 1}"))
    elif len(tickets) == 1:
        labels = np.zeros(1, dtype=int)
        keyword_map = {0: []}
        fixed_title = None
    else:
        default_k = min(4, len(tickets))
        cfg = cluster_config or ClusterConfig(method="kmeans", k=max(2, default_k), seed=42)
        if cfg.method == "kmeans" and cfg.k > len(tickets):
            cfg = replace(cfg, k=max(2, len(tickets)))
        labels = cluster(t_vecs, cfg)
        keyword_map = label_clusters([r["text"] for r in tickets], labels, top=4)
        fixed_title = None

    unique_topics = sorted(int(x) for x in np.unique(labels))
    topic_rows: list[TopicGapRow] = []

    for topic_id in unique_topics:
        member_indices = [i for i, lbl in enumerate(labels) if int(lbl) == topic_id]
        members = [ticket_matches[i] for i in member_indices]
        count = len(members)
        weak_members = [m for m in members if m.below_threshold]
        weak_count = len(weak_members)
        weak_ratio_pct = (100.0 * weak_count) / count

        sims = [m.similarity for m in members]
        mean_sim = float(np.mean(sims))
        max_sim = float(np.max(sims))
        coverage_gap = max(0.0, 1.0 - mean_sim)

        # Priority emphasizes topics that are BOTH frequent in weak tickets AND have large semantic coverage gap
        priority_score = round(weak_count * coverage_gap, 6)

        art_counter = Counter(m.nearest_article_id for m in members)
        dominant_art_id = max(
            art_counter,
            key=lambda aid: (
                art_counter[aid],
                max(m.similarity for m in members if m.nearest_article_id == aid),
            ),
        )
        dom_match = max(
            (m for m in members if m.nearest_article_id == dominant_art_id),
            key=lambda m: m.similarity,
        )

        keywords = tuple(keyword_map.get(topic_id, ()))
        if fixed_topic is not None and fixed_title:
            title = fixed_title
        elif topic_id < 0:
            title = "Küme Dışı / Sınıflandırılmamış"
        else:
            kw_text = ", ".join(keywords) if keywords else "genel talepler"
            title = f"Konu {topic_id + 1} · {kw_text}"

        # Sort sample tickets weakest-covered first so editors see unanswered phrasings immediately
        ordered_samples = tuple(sorted(members, key=lambda m: (m.similarity, m.row_id))[:sample_limit])

        topic_rows.append(
            TopicGapRow(
                topic_id=topic_id,
                title=title,
                keywords=keywords,
                ticket_count=count,
                weak_count=weak_count,
                weak_ratio_pct=weak_ratio_pct,
                mean_best_similarity=mean_sim,
                max_best_similarity=max_sim,
                coverage_gap=coverage_gap,
                priority_score=priority_score,
                nearest_article_id=dom_match.nearest_article_id,
                nearest_article_title=dom_match.nearest_article_title,
                nearest_article_text=dom_match.nearest_article_text,
                nearest_article_similarity=mean_sim,
                sample_tickets=ordered_samples,
            )
        )

    topic_rows.sort(
        key=lambda r: (
            r.topic_id < 0,
            -r.priority_score,
            -r.weak_count,
            r.mean_best_similarity,
            r.topic_id,
        )
    )

    total_weak = sum(1 for m in ticket_matches if m.below_threshold)
    return KBGapReport(
        total_tickets=len(tickets),
        total_articles=len(articles),
        total_weak_tickets=total_weak,
        threshold=threshold,
        topics=tuple(topic_rows),
        ticket_matches=tuple(ticket_matches),
    )


def export_decisions_csv(decisions: dict[str, EditorialDecision]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Hedef Anahtarı",
            "Tür",
            "Konu / Kayıt Başlığı",
            "Editör Kararı",
            "En Yakın Mevcut Makale",
            "En Yakın Benzerlik Skoru",
            "Talep Sayısı",
            "Editör Notu",
            "Güncellenme Zamanı",
        ]
    )
    for item in decisions.values():
        writer.writerow(
            [
                item.target_key,
                item.target_type,
                item.title,
                item.action,
                item.nearest_article_title,
                f"{item.nearest_similarity:.4f}",
                item.ticket_count,
                item.note,
                item.updated_at,
            ]
        )
    return buf.getvalue().encode("utf-8-sig")


def export_decisions_json(decisions: dict[str, EditorialDecision]) -> bytes:
    payload = {"decisions": [asdict(item) for item in decisions.values()]}
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
