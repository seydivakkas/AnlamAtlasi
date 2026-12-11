import unittest
from anlamatlasi.filtering import Predicate, filter_records, categories, distribution, chart_selection, numeric
class FilteringTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{"row_id":"a","text":"abc","metadata":{"tag":"X","n":1}},
                   {"row_id":"b","text":"abcd","metadata":{"tag":"Y","n":"2"}},
                   {"row_id":"c","text":"ab","metadata":{"tag":"X","n":None}}]
    def test_categories(self):
        self.assertEqual(categories(self.rows,"tag"),['"X"','"Y"'])
    def test_category(self):
        self.assertEqual([r["row_id"] for r in filter_records(self.rows,[Predicate("tag",categories=('"X"',))])],["a","c"])
    def test_numeric(self):
        self.assertEqual(len(filter_records(self.rows,[Predicate("n",bounds=(1,2))])),2)
    def test_intersection(self):
        self.assertEqual([r["row_id"] for r in filter_records(self.rows,[Predicate("tag",categories=('"X"',))],[("a","b")])],["a"])
    def test_empty_selection(self):
        self.assertEqual(filter_records(self.rows,selections=((),)),[])
    def test_inactive(self):
        self.assertEqual(filter_records(self.rows,selections=(None,)),self.rows)
    def test_duplicate(self):
        with self.assertRaises(ValueError): filter_records(self.rows+[self.rows[0]])
    def test_bar(self):
        g=distribution(self.rows,"tag")
        self.assertEqual(g[0],('"X"',2,("a","c")))
    def test_histogram(self):
        g=distribution(self.rows,"n","histogram",2)
        self.assertEqual(sum(x[1] for x in g),2)
    def test_constant(self):
        self.assertEqual(distribution(self.rows[:1],"n","histogram")[0][1],1)
    def test_chart_selection(self):
        g=distribution(self.rows,"tag")
        self.assertEqual(chart_selection({"selection":{"points":[{"customdata":[0]},{"customdata":[99]}]}},g),("a","c"))
    def test_empty_chart(self):
        self.assertEqual(chart_selection({},[]),())
    def test_nonfinite(self):
        self.assertIsNone(numeric("NaN"))
        self.assertIsNone(numeric(True))
    def test_invalid_bounds(self):
        with self.assertRaises(ValueError): Predicate("n",bounds=(3,1))
    def test_length(self):
        self.assertEqual([r["row_id"] for r in filter_records(self.rows,[Predicate(None,bounds=(4,4))])],["b"])
