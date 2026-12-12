"""Bounded local preview and reproducible sampling for external datasets."""
import csv
import hashlib
import io
import json
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import DatasetError, strict_json

FORMATS = ("csv", "txt", "json", "jsonl", "parquet")
MAX_SAMPLE = 10_000
MAX_SAMPLE_BYTES = 12 * 1024 * 1024
MAX_RECORD_CHARS = 4 * 1024 * 1024


@dataclass(frozen=True)
class Preview:
    columns: tuple
    rows: tuple


@dataclass(frozen=True)
class Prepared:
    records: list
    total: int
    blank: int
    duplicates: int


def _json_array(stream):
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0

    def next_token():
        nonlocal buffer, position
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n":
                position += 1
            if position < len(buffer):
                return buffer[position]
            buffer = stream.read(65536)
            position = 0
            if not buffer:
                return ""

    if next_token() != "[":
        raise DatasetError("JSON_ARRAY_OF_OBJECTS_REQUIRED")
    position += 1
    token = next_token()
    while token != "]":
        if token != "{":
            raise DatasetError("JSON_ARRAY_OF_OBJECTS_REQUIRED")
        while True:
            try:
                _, end = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError:
                buffer = buffer[position:]
                position = 0
                chunk = stream.read(65536)
                if not chunk or len(buffer) > MAX_RECORD_CHARS:
                    raise DatasetError("Geçersiz veya çok uzun JSON kaydı.")
                buffer += chunk
        if end - position > MAX_RECORD_CHARS:
            raise DatasetError("JSON kaydı çok uzun.")
        yield strict_json(buffer[position:end])
        position = end
        token = next_token()
        if token == ",":
            position += 1
            token = next_token()
            if token != "{":
                raise DatasetError("JSON_ARRAY_OF_OBJECTS_REQUIRED")
        elif token != "]":
            raise DatasetError("JSON dizisinde ayraç eksik.")
    position += 1
    if next_token():
        raise DatasetError("JSON dizisinden sonra ek içerik var.")


def _rows(source, filename, columns=None):
    source.seek(0)
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".parquet":
            from pyarrow.parquet import ParquetFile

            parquet = ParquetFile(source)
            fields = parquet.schema_arrow.names
            if len(fields) != len(set(fields)):
                raise DatasetError("INVALID_COLUMNS")
            selected = [name for name in fields if columns is None or name in columns]
            for batch in parquet.iter_batches(batch_size=256, columns=selected):
                yield from batch.to_pylist()
            return
        if suffix not in {".csv", ".txt", ".json", ".jsonl"}:
            raise DatasetError("UNSUPPORTED_FORMAT")

        stream = io.TextIOWrapper(source, encoding="utf-8-sig", newline="")
        try:
            if suffix == ".json":
                yield from _json_array(stream)
            elif suffix == ".csv":
                reader = csv.DictReader(stream, strict=True)
                fields = reader.fieldnames or []
                if not fields or len(fields) != len(set(fields)) or any(not field.strip() for field in fields):
                    raise DatasetError("INVALID_COLUMNS")
                for row in reader:
                    if None in row or None in row.values():
                        raise DatasetError("CSV_ROW_WIDTH_MISMATCH")
                    yield row
            else:
                while line := stream.readline(MAX_RECORD_CHARS + 1):
                    if len(line) > MAX_RECORD_CHARS:
                        raise DatasetError("Bir satır izin verilen kayıt boyutunu aşıyor.")
                    if suffix == ".txt":
                        yield {"text": line.rstrip("\r\n")}
                    elif line.strip():
                        row = strict_json(line)
                        if not isinstance(row, dict):
                            raise DatasetError("JSONL_OBJECT_REQUIRED")
                        yield row
        finally:
            stream.detach()
    except DatasetError:
        raise
    except (OSError, ValueError, UnicodeError, csv.Error, RecursionError, OverflowError) as exc:
        raise DatasetError(f"Dosya okunamadı ({type(exc).__name__}).") from exc


def inspect_source(source, filename):
    from itertools import islice

    with_rows = _rows(source, filename)
    columns = {}
    rows = []
    try:
        for index, row in enumerate(islice(with_rows, 100)):
            columns.update(dict.fromkeys(row))
            if index < 12:
                rows.append({key: str(value)[:180] for key, value in row.items()})
    finally:
        with_rows.close()
    if not columns:
        raise DatasetError("Önizlenecek sütun bulunamadı.")
    return Preview(tuple(columns), tuple(rows))


def prepare_records(source, filename, text_column, metadata, size, seed, drop_duplicates):
    if not 1 <= size <= MAX_SAMPLE:
        raise DatasetError("Geçersiz örnek büyüklüğü.")
    source.seek(0)
    digest = hashlib.file_digest(source, "sha256").hexdigest()
    wanted = set(metadata) - {text_column}
    rng = random.Random(seed)
    sample = []
    stored_bytes = total = blank = duplicates = eligible = 0
    with TemporaryDirectory(prefix="anlamatlasi-import-") as directory:
        database = sqlite3.connect(Path(directory) / "seen.sqlite")
        try:
            database.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
            for index, row in enumerate(_rows(source, filename, wanted | {text_column})):
                total += 1
                text = row.get(text_column)
                if not isinstance(text, str) or not text.strip():
                    blank += 1
                    continue
                key = hashlib.sha256(text.strip().encode("utf-8")).digest()
                duplicate = database.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount == 0
                duplicates += duplicate
                if duplicate and drop_duplicates:
                    continue
                eligible += 1
                slot = len(sample) if len(sample) < size else rng.randrange(eligible)
                if slot >= size:
                    continue
                record = {"row_id": f"{digest}:{index}", "text": text,
                          "metadata": {key: row[key] for key in wanted if key in row}}
                try:
                    encoded = json.dumps(record, ensure_ascii=False, allow_nan=False, default=str)
                except (ValueError, RecursionError) as exc:
                    raise DatasetError("Metaveri JSON olarak saklanamadı.") from exc
                length = len(encoded.encode("utf-8"))
                stored_bytes += length - (sample[slot][2] if slot < len(sample) else 0)
                if stored_bytes > MAX_SAMPLE_BYTES:
                    raise DatasetError("Analiz örneği 12 MiB sınırını aştı. Kayıt sayısını veya metadata sütunlarını azaltın.")
                entry = (index, json.loads(encoded), length)
                if slot == len(sample):
                    sample.append(entry)
                else:
                    sample[slot] = entry
        finally:
            database.close()
    if not sample:
        raise DatasetError("Seçilen sütunda geçerli metin bulunamadı.")
    return Prepared([record for _, record, _ in sorted(sample)], total, blank, duplicates)
