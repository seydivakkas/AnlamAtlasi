"""CheckList-style Turkish search behavior testing: Invariance & Directional shifts."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .kb_gap import article_title
from .projection import matrix

_TR_ASCII_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "C",
        "ğ": "g",
        "Ğ": "G",
        "ı": "i",
        "İ": "I",
        "ö": "o",
        "Ö": "O",
        "ş": "s",
        "Ş": "S",
        "ü": "u",
        "Ü": "U",
        "â": "a",
        "Â": "A",
        "î": "i",
        "Î": "I",
        "û": "u",
        "Û": "U",
    }
)


class SearchBehaviorError(ValueError):
    """Domain validation error for search behavior tests."""


@dataclass(frozen=True)
class RankedHit:
    rank: int
    doc_id: str
    title: str
    text: str
    similarity: float


@dataclass(frozen=True)
class BehaviorVariationRow:
    kind: str  # "invariance" | "directional"
    query: str
    base_target_rank: int
    new_target_rank: int
    rank_delta: int  # new_rank - base_rank (positive means rank worsened/dropped)
    base_target_score: float
    new_target_score: float
    score_delta: float  # new_score - base_score
    base_top1_id: str
    base_top1_title: str
    new_top1_id: str
    new_top1_title: str
    top1_changed: bool
    verdict: str  # "PASS" | "WARN" | "FAIL"
    explanation: str
    top_hits: tuple[RankedHit, ...]


@dataclass(frozen=True)
class SearchBehaviorReport:
    base_query: str
    target_doc_id: str
    target_title: str
    base_target_rank: int
    base_target_score: float
    base_top_hits: tuple[RankedHit, ...]
    invariance_rows: tuple[BehaviorVariationRow, ...]
    directional_rows: tuple[BehaviorVariationRow, ...]

    @property
    def all_rows(self) -> tuple[BehaviorVariationRow, ...]:
        return self.invariance_rows + self.directional_rows


@dataclass(frozen=True)
class BehaviorScenario:
    id: str
    name: str
    target_code: str
    base_query: str
    invariance_queries: tuple[str, ...]
    directional_queries: tuple[str, ...]


PRESET_SCENARIOS: tuple[BehaviorScenario, ...] = (
    BehaviorScenario(
        id="S01",
        name="Çift Çekim vs Çekim Yapılamadı (Ödeme)",
        target_code="CZ-01",
        base_query="Kartımdan iki kez çekildi",
        invariance_queries=(
            "kartimdan iki kere cekildi",
            "kredi kartimdan ayni tutar cift cekilmis",
            "karttan 2 defa para çekildi iade",
        ),
        directional_queries=(
            "Kartımdan hiç çekilmedi, ödeme reddedildi",
            "Kayıtlı kredi kartımı hesabımdan tamamen silmek istiyorum",
        ),
    ),
    BehaviorScenario(
        id="S02",
        name="Kargo Gecikmesi vs Sipariş İptali (Teslimat)",
        target_code="CZ-04",
        base_query="Kargom üç gündür aktarma merkezinde bekliyor",
        invariance_queries=(
            "kargom 3 gundur aktarma merkezinde bekliyor",
            "paketim transfer subesinde kaldi hareket yok",
        ),
        directional_queries=(
            "Siparişimi kargoya verilmeden tamamen iptal etmek istiyorum",
            "Teslim aldığım ürünü iade kodu ile geri göndereceğim",
        ),
    ),
    BehaviorScenario(
        id="S03",
        name="SMS Doğrulama Gelmiyor vs Numara Değişikliği (Hesap)",
        target_code="CZ-07",
        base_query="Giriş yaparken SMS doğrulama kodu telefonuma gelmiyor",
        invariance_queries=(
            "giris yaparken sms dogrulama kodu telefonuma gelmiyor",
            "iki asamali onay mesaji ulasmiyor hesaba giremiyorum",
        ),
        directional_queries=(
            "Kayıtlı cep telefonu numaramı yeni hattımla değiştirmek istiyorum",
            "Hesabımı kalıcı olarak kapatmak ve verilerimi silmek istiyorum",
        ),
    ),
)


def strip_turkish_diacritics(text: str) -> str:
    return text.translate(_TR_ASCII_MAP)


def _validate_single_vector(vec) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1:
        raise SearchBehaviorError("Sorgu vektörü 1 boyutlu (2048,) olmalıdır.")
    validated = matrix(arr[np.newaxis, :], 1)
    return validated[0]


def _rank_corpus(
    documents: list[dict],
    doc_vecs: np.ndarray,
    titles: list[str],
    query_vec: np.ndarray,
    top_k: int = 5,
) -> tuple[tuple[RankedHit, ...], dict[str, int], dict[str, float]]:
    scores = doc_vecs @ query_vec
    order = sorted(range(len(documents)), key=lambda idx: (-float(scores[idx]), idx))
    rank_map: dict[str, int] = {}
    score_map: dict[str, float] = {}
    hits: list[RankedHit] = []
    for pos, doc_idx in enumerate(order, start=1):
        doc = documents[doc_idx]
        doc_id = doc["row_id"]
        sim = float(scores[doc_idx])
        rank_map[doc_id] = pos
        score_map[doc_id] = sim
        if pos <= top_k:
            hits.append(
                RankedHit(
                    rank=pos,
                    doc_id=doc_id,
                    title=titles[doc_idx],
                    text=doc["text"],
                    similarity=sim,
                )
            )
    return tuple(hits), rank_map, score_map


def evaluate_search_behavior(
    documents: list[dict],
    doc_vectors,
    base_query: str,
    base_vector,
    target_doc_id: str,
    invariance_queries: list[str] | tuple[str, ...],
    invariance_vectors,
    directional_queries: list[str] | tuple[str, ...],
    directional_vectors,
    max_invariance_rank_drop: int = 0,
    min_directional_score_drop: float = 0.06,
    top_k: int = 5,
) -> SearchBehaviorReport:
    if not documents:
        raise SearchBehaviorError("Arama davranışı testi için en az bir hedef çözüm kaydı gereklidir.")
    if not base_query or not base_query.strip():
        raise SearchBehaviorError("Baz sorgu boş olamaz.")

    doc_vecs = matrix(doc_vectors, 1)
    if len(doc_vecs) != len(documents):
        raise SearchBehaviorError("Çözüm sayısı ile vektör sayısı eşleşmiyor.")

    id_to_idx = {d["row_id"]: i for i, d in enumerate(documents)}
    if target_doc_id not in id_to_idx:
        raise SearchBehaviorError(f"Hedef çözüm kimliği bulunamadı: {target_doc_id}")

    titles = [article_title(d) for d in documents]
    target_title = titles[id_to_idx[target_doc_id]]

    b_vec = _validate_single_vector(base_vector)
    base_hits, base_ranks, base_scores = _rank_corpus(documents, doc_vecs, titles, b_vec, top_k=top_k)
    base_target_rank = base_ranks[target_doc_id]
    base_target_score = base_scores[target_doc_id]
    base_top1 = base_hits[0]

    inv_rows: list[BehaviorVariationRow] = []
    if invariance_queries:
        if invariance_vectors is None:
            raise SearchBehaviorError("Değişmezlik sorguları için vektörler eksik.")
        inv_mat = matrix(invariance_vectors, 1)
        if len(inv_mat) != len(invariance_queries):
            raise SearchBehaviorError("Değişmezlik sorgu sayısı ile vektör sayısı eşleşmiyor.")
        for q_text, q_vec in zip(invariance_queries, inv_mat):
            hits, ranks, scores = _rank_corpus(documents, doc_vecs, titles, q_vec, top_k=top_k)
            new_rank = ranks[target_doc_id]
            new_score = scores[target_doc_id]
            rank_delta = new_rank - base_target_rank
            score_delta = new_score - base_target_score
            top1 = hits[0]

            if rank_delta <= 0:
                verdict = "PASS"
                explanation = "Hedef çözüm sırasını korudu veya iyileştirdi."
            elif rank_delta <= max_invariance_rank_drop:
                verdict = "WARN"
                explanation = f"Hedef çözüm {rank_delta} sıra geriledi (tolerans dahilinde)."
            else:
                verdict = "FAIL"
                explanation = f"Yazım/ifade değişiminde hedef çözüm {base_target_rank}. sıradan {new_rank}. sıraya düştü."

            inv_rows.append(
                BehaviorVariationRow(
                    kind="invariance",
                    query=q_text,
                    base_target_rank=base_target_rank,
                    new_target_rank=new_rank,
                    rank_delta=rank_delta,
                    base_target_score=base_target_score,
                    new_target_score=new_score,
                    score_delta=score_delta,
                    base_top1_id=base_top1.doc_id,
                    base_top1_title=base_top1.title,
                    new_top1_id=top1.doc_id,
                    new_top1_title=top1.title,
                    top1_changed=(top1.doc_id != base_top1.doc_id),
                    verdict=verdict,
                    explanation=explanation,
                    top_hits=hits,
                )
            )

    dir_rows: list[BehaviorVariationRow] = []
    if directional_queries:
        if directional_vectors is None:
            raise SearchBehaviorError("Yönlü değişim sorguları için vektörler eksik.")
        dir_mat = matrix(directional_vectors, 1)
        if len(dir_mat) != len(directional_queries):
            raise SearchBehaviorError("Yönlü sorgu sayısı ile vektör sayısı eşleşmiyor.")
        for q_text, q_vec in zip(directional_queries, dir_mat):
            hits, ranks, scores = _rank_corpus(documents, doc_vecs, titles, q_vec, top_k=top_k)
            new_rank = ranks[target_doc_id]
            new_score = scores[target_doc_id]
            rank_delta = new_rank - base_target_rank
            score_delta = new_score - base_target_score
            score_drop = base_target_score - new_score
            top1 = hits[0]
            top1_changed = top1.doc_id != base_top1.doc_id

            if top1_changed or (rank_delta > 0 and score_drop >= min_directional_score_drop):
                verdict = "PASS"
                explanation = f"Anlam değişimi yakalandı; 1. sıra '{top1.title}' çözümüne kaydı."
            elif score_drop >= min_directional_score_drop:
                verdict = "WARN"
                explanation = f"Hedef skoru {score_drop:.3f} düştü ancak 1. sıra değişmedi."
            else:
                verdict = "FAIL"
                explanation = "Olumsuzluk/anlam değişimine rağmen aynı çözüm benzer skorla üstte kaldı."

            dir_rows.append(
                BehaviorVariationRow(
                    kind="directional",
                    query=q_text,
                    base_target_rank=base_target_rank,
                    new_target_rank=new_rank,
                    rank_delta=rank_delta,
                    base_target_score=base_target_score,
                    new_target_score=new_score,
                    score_delta=score_delta,
                    base_top1_id=base_top1.doc_id,
                    base_top1_title=base_top1.title,
                    new_top1_id=top1.doc_id,
                    new_top1_title=top1.title,
                    top1_changed=top1_changed,
                    verdict=verdict,
                    explanation=explanation,
                    top_hits=hits,
                )
            )

    return SearchBehaviorReport(
        base_query=base_query.strip(),
        target_doc_id=target_doc_id,
        target_title=target_title,
        base_target_rank=base_target_rank,
        base_target_score=base_target_score,
        base_top_hits=base_hits,
        invariance_rows=tuple(inv_rows),
        directional_rows=tuple(dir_rows),
    )
