"""Local UTF-8 dataset ingestion with stable row identity."""
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 20 * 1024 * 1024
MAX_ROWS = 100_000

class DatasetError(ValueError):
    pass

@dataclass(frozen=True)
class Dataset:
    columns: tuple[str, ...]
    rows: tuple[dict, ...]
    source_sha256: str

    def select_text(self, column: str):
        if column not in self.columns:
            raise DatasetError("UNKNOWN_TEXT_COLUMN")
        selected = []
        for i, row in enumerate(self.rows):
            value = row.get(column)
            if isinstance(value, str) and value.strip():
                selected.append({"row_id": f"{self.source_sha256}:{i}", "text": value,
                                 "metadata": {k: v for k, v in row.items() if k != column}})
        if not selected:
            raise DatasetError("NO_VALID_TEXT")
        return selected


def strict_json(text):
    def pairs(items):
        result={}
        for k,v in items:
            if k in result:
                raise DatasetError("JSON_DUPLICATE_KEY")
            result[k]=v
        return result
    def constant(value):
        raise DatasetError("JSON_NONFINITE")
    value=json.loads(text,object_pairs_hook=pairs,parse_constant=constant)
    try:
        json.dumps(value,allow_nan=False)
    except ValueError as exc:
        raise DatasetError("JSON_NONFINITE") from exc
    return value

def parse_dataset(data: bytes, filename: str) -> Dataset:
    if not data or len(data) > MAX_BYTES:
        raise DatasetError("INVALID_FILE_SIZE")
    suffix = Path(filename).suffix.lower()
    try:
        text = data.decode("utf-8-sig")
        if suffix == ".csv":
            reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
            columns = tuple(reader.fieldnames or ())
            rows = []
            for row in reader:
                if None in row or any(v is None for v in row.values()):
                    raise DatasetError("CSV_ROW_WIDTH_MISMATCH")
                rows.append(dict(row))
                if len(rows) > MAX_ROWS:
                    raise DatasetError("ROW_LIMIT")
        elif suffix == ".txt":
            columns = ("text",)
            rows = [{"text": line} for line in text.splitlines() if line.strip()]
        elif suffix == ".json":
            raw = strict_json(text)
            if not isinstance(raw, list) or not all(isinstance(r, dict) for r in raw):
                raise DatasetError("JSON_ARRAY_OF_OBJECTS_REQUIRED")
            rows = raw
            columns = tuple(dict.fromkeys(k for row in rows for k in row))
        else:
            raise DatasetError("UNSUPPORTED_FORMAT")
    except (UnicodeError, csv.Error, json.JSONDecodeError, RecursionError) as exc:
        raise DatasetError("INVALID_FILE_CONTENT") from exc
    if not rows or len(rows) > MAX_ROWS:
        raise DatasetError("INVALID_ROW_COUNT")
    if not columns or len(set(columns)) != len(columns) or any(not c.strip() for c in columns):
        raise DatasetError("INVALID_COLUMNS")
    return Dataset(columns, tuple(rows), hashlib.sha256(data).hexdigest())
