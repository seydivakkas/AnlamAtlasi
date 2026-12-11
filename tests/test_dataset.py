import unittest
from anlamatlasi.dataset import parse_dataset, DatasetError

class DatasetTests(unittest.TestCase):
    def test_csv(self):
        d = parse_dataset("text,tag\nMerhaba,A\nDünya,B\n".encode(), "a.csv")
        self.assertEqual(d.select_text("text")[1]["metadata"], {"tag":"B"})

    def test_txt(self):
        d = parse_dataset("Türkçe\n\nİkinci".encode(), "a.txt")
        self.assertEqual(len(d.select_text("text")), 2)

    def test_json(self):
        d = parse_dataset('[{"text":"a","x":1},{"text":"b"}]'.encode(), "a.json")
        self.assertEqual(d.select_text("text")[0]["metadata"]["x"], 1)

    def test_stable_id(self):
        a = parse_dataset(b"text\na\na", "a.csv")
        b = parse_dataset(b"text\na\na", "b.csv")
        self.assertEqual(a.select_text("text"), b.select_text("text"))
        self.assertNotEqual(a.select_text("text")[0]["row_id"], a.select_text("text")[1]["row_id"])

    def test_blank_text(self):
        d = parse_dataset(b"text,tag\n ,x\na,y", "a.csv")
        self.assertEqual(len(d.select_text("text")), 1)

    def test_unknown_column(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b"a\nb", "a.csv").select_text("missing")

    def test_duplicate_header(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b"a,a\nb,c", "a.csv")

    def test_ragged_csv(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b"a,b\nc", "a.csv")

    def test_invalid_json(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b'{"text":"a"}', "a.json")

    def test_encoding(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b"\xff", "a.txt")

    def test_unsupported(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b"a", "a.exe")

    def test_empty(self):
        with self.assertRaises(DatasetError):
            parse_dataset(b"", "a.txt")
