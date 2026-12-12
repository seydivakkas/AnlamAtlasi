import io
import unittest
from dataclasses import asdict

from anlamatlasi.dataset_import import inspect_source, prepare_records
from anlamatlasi.dataset import DatasetError
from anlamatlasi.persistence import decode_session, encode_session
from anlamatlasi.visualization import VisualConfig


class DatasetImportTests(unittest.TestCase):
    def test_all_formats(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        parquet = io.BytesIO()
        pq.write_table(pa.table({"text": ["Bir", "Iki"], "label": [1, 2]}), parquet)
        for filename, source in (
            ("data.txt", io.BytesIO(b"Bir\nIki\n")),
            ("data.csv", io.BytesIO(b"text,label\nBir,1\nIki,2\n")),
            ("data.json", io.BytesIO(b'\xef\xbb\xbf[{"text":"Bir"},{"text":"Iki"}]')),
            ("data.jsonl", io.BytesIO(b'{"text":"Bir"}\n{"text":"Iki"}\n')),
            ("data.parquet", parquet),
        ):
            with self.subTest(filename=filename):
                self.assertIn("text", inspect_source(source, filename).columns)
                result = prepare_records(source, filename, "text", ["label"], 2, 42, True)
                self.assertEqual([row["text"] for row in result.records], ["Bir", "Iki"])

    def test_json_rejects_bad_tail_beyond_preview(self):
        source = io.BytesIO(b"[" + b'{"text":"Bir"},' * 100 + b'{"text":"Bir"},]')
        self.assertEqual(len(inspect_source(source, "bad.json").rows), 12)
        with self.assertRaises(DatasetError):
            prepare_records(source, "bad.json", "text", [], 4, 42, True)

    def test_source_survives_session_round_trip_and_v1_remains_readable(self):
        records = [{"row_id": "1", "text": "Örnek", "metadata": {}}]
        args = (records, [], asdict(VisualConfig()), {"neighbors": 15, "distance": .1, "metric": "cosine", "seed": 42})
        source = {"filename": "import.parquet", "revision": "1", "license": "CC0"}
        self.assertEqual(decode_session(encode_session(*args, source))["source"], source)
        self.assertEqual(decode_session(encode_session(*args))["version"], 1)

    def test_preview_and_reproducible_sample_keep_original_ids(self):
        source = io.BytesIO(b'{"text":"Bir","tag":"A"}\n{"text":""}\n{"text":"Bir"}\n{"text":"Iki"}\n')
        preview = inspect_source(source, "source.jsonl")
        self.assertEqual(preview.columns, ("text", "tag"))
        first = prepare_records(source, "source.jsonl", "text", ["tag"], 2, 17, True)
        second = prepare_records(source, "source.jsonl", "text", ["tag"], 2, 17, True)
        self.assertEqual(first, second)
        self.assertEqual((first.total, first.blank, first.duplicates), (4, 1, 1))
        self.assertEqual([row["row_id"].rsplit(":", 1)[1] for row in first.records], ["0", "3"])
        self.assertEqual(first.records[0]["metadata"], {"tag": "A"})
