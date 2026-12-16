"""Heading-preserving document paragraph chunking (PDF/TXT/MD), contextual search & Hit@K evaluation."""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
import numpy as np

from .clustering import STOP
from .projection import matrix
from .search import turkish_fold

MAX_DOC_BYTES = 25 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf"}

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PLAIN_HEADING_RE = re.compile(
    r"^(?:(?:BÖLÜM|MADDE|KISIM|EK)\s+[0-9A-ZÇĞİÖŞÜ]+[:.\-–\s]+.+|\d+(?:\.\d+)*[.)]?\s+[A-ZÇĞİÖŞÜ][^\n]{2,78})$"
)


class DocPassageError(ValueError):
    """Domain error for document passage chunking and retrieval."""


@dataclass(frozen=True)
class PassageChunk:
    chunk_id: str
    doc_name: str
    section_title: str
    paragraph_index: int
    text: str
    prev_paragraph: str | None
    next_paragraph: str | None

    @property
    def embedding_input(self) -> str:
        return f"{self.section_title}\n{self.text}" if self.section_title else self.text


@dataclass(frozen=True)
class PassageHit:
    rank: int
    chunk: PassageChunk
    similarity: float


@dataclass(frozen=True)
class HitEvalCase:
    query: str
    expected_chunk_id: str | None = None
    expected_section: str | None = None
    expected_substring: str | None = None

    def __post_init__(self):
        if not self.query or not self.query.strip():
            raise DocPassageError("Değerlendirme sorgusu boş olamaz.")
        if not any((self.expected_chunk_id, self.expected_section, self.expected_substring)):
            raise DocPassageError("Beklenen chunk_id, bölüm başlığı veya metin parçası belirtilmelidir.")


@dataclass(frozen=True)
class HitEvalRow:
    query: str
    expected_label: str
    matched_rank: int | None
    matched_chunk_id: str | None
    matched_section: str | None
    top1_section: str
    top1_similarity: float
    is_hit: bool


@dataclass(frozen=True)
class HitEvalSummary:
    k: int
    total_cases: int
    hits_count: int
    hit_rate: float
    hit_at_1: float
    mrr_at_k: float
    rows: tuple[HitEvalRow, ...]


SAMPLE_EVAL_CASES: tuple[HitEvalCase, ...] = (
    HitEvalCase(
        query="Kredi kartından çift çekim yapıldığında ikinci provizyon kaç iş gününde iade edilir?",
        expected_section="1.2. Çift Çekim ve Mükerrer Provizyon",
    ),
    HitEvalCase(
        query="Taksitli alışveriş iadeleri banka ekstresine nasıl yansır?",
        expected_section="1.3. Taksitli İşlem İadeleri",
    ),
    HitEvalCase(
        query="Kargo paketi ezilmiş veya hasarlı geldiğinde hangi belge tutulmalıdır?",
        expected_section="2.2. Hasarlı Koli ve Tutanak Prosedürü",
    ),
    HitEvalCase(
        query="Kurumsal e-faturada vergi numarası veya şirket unvanı yanlışsa kaç gün içinde düzeltilir?",
        expected_section="3.1. Kurumsal E-Fatura İptal ve Unvan Düzeltme",
    ),
    HitEvalCase(
        query="Üst üste yanlış şifre girildiğinde hesap kaç dakika kilitlenir?",
        expected_section="4.1. Hesap Kilidi ve İki Aşamalı Doğrulama",
    ),
)


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocPassageError("PDF okuma için pypdf paketi gereklidir.") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw = (page.extract_text() or "").strip()
            if raw:
                pages.append(f"## Sayfa {idx}\n\n{raw}")
    except Exception as exc:
        raise DocPassageError(f"PDF ayrıştırılamadı: {type(exc).__name__}") from exc
    if not pages:
        raise DocPassageError("PDF belgesinde çıkarılabilir metin bulunamadı.")
    return "\n\n".join(pages)


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    out: list[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chars:
            current = f"{current} {sent}"
        else:
            out.append(current)
            current = sent
    if current:
        out.append(current)
    # Hard split if a single sentence had no punctuation and exceeded max_chars
    final: list[str] = []
    for item in out:
        if len(item) <= max_chars:
            final.append(item)
        else:
            for pos in range(0, len(item), max_chars):
                final.append(item[pos : pos + max_chars].strip())
    return [x for x in final if x]


def _is_plain_heading(line: str) -> bool:
    if len(line) > 84 or line.endswith((".", ",", ";", "?", "!")):
        return False
    if _PLAIN_HEADING_RE.match(line):
        return True
    letters = [ch for ch in line if ch.isalpha()]
    if len(letters) >= 4 and all(ch.isupper() for ch in letters):
        return True
    return False


def chunk_document(data: bytes, filename: str, max_chars: int = 900) -> tuple[PassageChunk, ...]:
    if not data or len(data) > MAX_DOC_BYTES:
        raise DocPassageError("Belge boyutu geçersiz veya 25 MB sınırını aşıyor.")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise DocPassageError(f"Desteklenmeyen belge biçimi: {suffix or filename}")

    if suffix == ".pdf":
        text = _extract_pdf_text(data)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeError as exc:
            raise DocPassageError("Belge UTF-8 metin olarak okunamadı.") from exc

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    doc_sha = hashlib.sha256(filename.encode("utf-8") + b"\0" + data).hexdigest()
    doc_name = Path(filename).name

    heading_stack: dict[int, str] = {}
    current_section = "Genel Bölüm"
    raw_entries: list[tuple[str, str]] = []
    para_lines: list[str] = []

    def _flush_paragraph() -> None:
        if not para_lines:
            return
        joined = re.sub(r"\s+", " ", " ".join(para_lines)).strip()
        para_lines.clear()
        if joined:
            for piece in _split_long_paragraph(joined, max_chars=max_chars):
                raw_entries.append((current_section, piece))

    for raw_line in text.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            _flush_paragraph()
            continue

        md_match = _MD_HEADING_RE.match(stripped)
        if md_match:
            _flush_paragraph()
            level = len(md_match.group(1))
            heading_text = md_match.group(2).strip()
            for k in list(heading_stack):
                if k >= level:
                    del heading_stack[k]
            heading_stack[level] = heading_text
            current_section = " › ".join(heading_stack[k] for k in sorted(heading_stack))
            continue

        if not para_lines and _is_plain_heading(stripped):
            _flush_paragraph()
            heading_stack = {1: stripped}
            current_section = stripped
            continue

        para_lines.append(stripped)

    _flush_paragraph()

    if not raw_entries:
        raise DocPassageError("Belgede parçalanabilir paragraf bulunamadı.")

    chunks: list[PassageChunk] = []
    total = len(raw_entries)
    for idx, (sec, body) in enumerate(raw_entries):
        prev_p = raw_entries[idx - 1][1] if idx > 0 else None
        next_p = raw_entries[idx + 1][1] if idx + 1 < total else None
        chunks.append(
            PassageChunk(
                chunk_id=f"{doc_sha[:10]}:{idx}",
                doc_name=doc_name,
                section_title=sec,
                paragraph_index=idx,
                text=body,
                prev_paragraph=prev_p,
                next_paragraph=next_p,
            )
        )
    return tuple(chunks)


def chunk_documents(files: list[tuple[bytes, str]], max_chars: int = 900) -> tuple[PassageChunk, ...]:
    all_chunks: list[PassageChunk] = []
    for raw, name in files:
        all_chunks.extend(chunk_document(raw, name, max_chars=max_chars))
    if not all_chunks:
        raise DocPassageError("Hiçbir belgeden paragraf üretilemedi.")
    return tuple(all_chunks)


def search_passages(
    chunks: tuple[PassageChunk, ...] | list[PassageChunk],
    chunk_vectors,
    query_vector,
    top_k: int = 5,
) -> tuple[PassageHit, ...]:
    if not chunks:
        raise DocPassageError("Arama yapılacak paragraf listesi boş.")
    c_vecs = matrix(chunk_vectors, 1)
    if len(c_vecs) != len(chunks):
        raise DocPassageError("Paragraf sayısı ile vektör sayısı eşleşmiyor.")

    q_arr = np.asarray(query_vector, dtype=np.float32)
    if q_arr.ndim == 2 and q_arr.shape[0] == 1:
        q_arr = q_arr[0]
    q_vec = matrix(q_arr[np.newaxis, :], 1)[0]

    scores = c_vecs @ q_vec
    limit = max(1, min(top_k, len(chunks)))
    order = sorted(range(len(chunks)), key=lambda idx: (-float(scores[idx]), idx))[:limit]
    return tuple(
        PassageHit(rank=pos, chunk=chunks[idx], similarity=float(scores[idx]))
        for pos, idx in enumerate(order, start=1)
    )


def highlight_passage_html(text: str, query: str) -> str:
    if not query or not query.strip():
        return escape(text)
    raw_tokens = [
        turkish_fold(tok)
        for tok in re.findall(r"[^\W\d_]+", query)
        if len(tok) >= 2 and turkish_fold(tok) not in STOP
    ]
    stems: list[str] = []
    for tok in raw_tokens:
        stems.append(tok)
        if len(tok) >= 5:
            stems.append(tok[:5])
        elif len(tok) == 4:
            stems.append(tok[:4])
    unique_stems = tuple(dict.fromkeys(s for s in stems if len(s) >= 2))
    if not unique_stems:
        return escape(text)

    out_parts: list[str] = []
    last_end = 0
    for match in re.finditer(r"[^\W_]+", text):
        start, end = match.span()
        if start > last_end:
            out_parts.append(escape(text[last_end:start]))
        word = match.group(0)
        folded_word = turkish_fold(word)
        if any(
            (folded_word == stem) if len(stem) < 4 else folded_word.startswith(stem)
            for stem in unique_stems
        ):
            out_parts.append(f'<mark class="aa-mark">{escape(word)}</mark>')
        else:
            out_parts.append(escape(word))
        last_end = end
    if last_end < len(text):
        out_parts.append(escape(text[last_end:]))
    return "".join(out_parts)


def _matches_eval_case(chunk: PassageChunk, case: HitEvalCase) -> bool:
    if case.expected_chunk_id and chunk.chunk_id == case.expected_chunk_id:
        return True
    if case.expected_section and turkish_fold(case.expected_section) in turkish_fold(chunk.section_title):
        return True
    if case.expected_substring and turkish_fold(case.expected_substring) in turkish_fold(chunk.text):
        return True
    return False


def evaluate_hit_at_k(
    chunks: tuple[PassageChunk, ...] | list[PassageChunk],
    chunk_vectors,
    cases: list[HitEvalCase] | tuple[HitEvalCase, ...],
    query_vectors,
    k: int = 3,
) -> HitEvalSummary:
    if not chunks:
        raise DocPassageError("Değerlendirme için en az bir paragraf gereklidir.")
    if not cases:
        raise DocPassageError("Değerlendirme için en az bir test sorusu gereklidir.")
    if k < 1:
        raise DocPassageError("k değeri en az 1 olmalıdır.")

    c_vecs = matrix(chunk_vectors, 1)
    q_vecs = matrix(query_vectors, 1)
    if len(c_vecs) != len(chunks):
        raise DocPassageError("Paragraf sayısı ile vektör sayısı eşleşmiyor.")
    if len(q_vecs) != len(cases):
        raise DocPassageError("Soru sayısı ile sorgu vektör sayısı eşleşmiyor.")

    rows: list[HitEvalRow] = []
    hits_at_k = 0
    hits_at_1 = 0
    rr_sum = 0.0

    for case, q_vec in zip(cases, q_vecs):
        scores = c_vecs @ q_vec
        order = sorted(range(len(chunks)), key=lambda idx: (-float(scores[idx]), idx))
        matched_rank: int | None = None
        matched_chunk: PassageChunk | None = None
        for pos, idx in enumerate(order, start=1):
            if _matches_eval_case(chunks[idx], case):
                matched_rank = pos
                matched_chunk = chunks[idx]
                break

        is_hit = matched_rank is not None and matched_rank <= k
        if is_hit:
            hits_at_k += 1
            rr_sum += 1.0 / matched_rank
        if matched_rank == 1:
            hits_at_1 += 1

        top1 = chunks[order[0]]
        expected_label = case.expected_section or case.expected_substring or case.expected_chunk_id or "—"
        rows.append(
            HitEvalRow(
                query=case.query,
                expected_label=expected_label,
                matched_rank=matched_rank,
                matched_chunk_id=matched_chunk.chunk_id if matched_chunk else None,
                matched_section=matched_chunk.section_title if matched_chunk else None,
                top1_section=top1.section_title,
                top1_similarity=float(scores[order[0]]),
                is_hit=is_hit,
            )
        )

    total = len(cases)
    return HitEvalSummary(
        k=k,
        total_cases=total,
        hits_count=hits_at_k,
        hit_rate=hits_at_k / total,
        hit_at_1=hits_at_1 / total,
        mrr_at_k=rr_sum / total,
        rows=tuple(rows),
    )
