import unittest
from anlamatlasi.performance import record,history,clear_history,timed,hardware_snapshot
class PerformanceTests(unittest.TestCase):
    def setUp(self):clear_history()
    def tearDown(self):clear_history()
    def test_rate(self):self.assertEqual(record("encode",2,10)["items_per_s"],5)
    def test_zero(self):self.assertIsNone(record("encode",0,10)["items_per_s"])
    def test_invalid(self):
        with self.assertRaises(ValueError):record("x",-1)
    def test_nonfinite(self):
        with self.assertRaises(ValueError):record("x",float("nan"))
    def test_bound(self):
        for i in range(510):record("x",1)
        self.assertEqual(len(history()),500)
    def test_copy(self):
        record("x",1)
        history()[0]["operation"]="y"
        self.assertEqual(history()[0]["operation"],"x")
    def test_timed(self):
        @timed("test")
        def f():return 3
        self.assertEqual(f(),3)
        self.assertEqual(history()[0]["status"],"ok")
    def test_error(self):
        @timed("test")
        def f():raise ValueError("test")
        with self.assertRaises(ValueError):f()
        self.assertEqual(history()[0]["status"],"error")
    def test_hardware(self):
        s=hardware_snapshot()
        self.assertGreater(s["ram_total"],0)
        self.assertGreater(s["process_rss"],0)
        self.assertTrue(0<=s["cpu_percent"]<=100)
    def test_clear(self):
        record("x",1)
        clear_history()
        self.assertEqual(history(),[])
