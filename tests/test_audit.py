import unittest
from anlamatlasi.audit import verify_audit
class AuditTests(unittest.TestCase):
    def test_inventory(self):
        rows=verify_audit()
        self.assertEqual(len(rows),46)
        self.assertEqual(sum(len(r["gates"]) for r in rows),414)
    def test_no_false_acceptance(self):
        self.assertTrue(all(r["gates"]["G08"]!="PASS" and r["gates"]["G09"]!="PASS" for r in verify_audit()))
    def test_priority(self):
        rows={r["id"]:r for r in verify_audit()}
        for key in ("F30","F31","F32","F34","F45"):
            self.assertEqual(rows[key]["gates"]["G04"],"PARTIAL")
