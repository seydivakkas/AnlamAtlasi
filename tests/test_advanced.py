import unittest
import numpy as np
from anlamatlasi.advanced import gpu_payload,renderer_html,media_type,media_matches
from anlamatlasi.mcp_server import compare_vectors,vector_statistics
class AdvancedTests(unittest.TestCase):
    def test_payload(self):
        p=gpu_payload([[0,0],[1,1]],["a","b"])
        self.assertEqual(len(p["points"]),2)
        self.assertEqual(len(p["points"][0]),5)
    def test_empty(self):
        self.assertEqual(gpu_payload(np.empty((0,2)),[])["points"],[])
    def test_bad_coordinates(self):
        with self.assertRaises(ValueError):gpu_payload([[float("nan"),0]],["a"])
    def test_duplicate(self):
        with self.assertRaises(ValueError):gpu_payload([[0,0],[1,1]],["a","a"])
    def test_colors(self):
        with self.assertRaises(ValueError):gpu_payload([[0,0]],["a"],colors=[[2,0,0]])
    def test_shader_source(self):
        h=renderer_html(gpu_payload([[0,0]],["a"]))
        for s in ("navigator.gpu","createRenderPipeline","rgba16float","textureLoad","one-minus-src"):
            self.assertIn(s,h)
        self.assertNotIn("__ATLAS_PAYLOAD__",h)
    def test_media(self):
        self.assertEqual(media_type("a.M4A"),"audio/mp4")
        self.assertEqual(media_type("a.png"),"image/png")
    def test_bad_media(self):
        with self.assertRaises(ValueError):media_type("a.html")
    def test_metadata(self):
        r={"row_id":"a","metadata":{"media":"folder/a.png"}}
        self.assertEqual(media_matches([r],"media","a.png"),[r])
    def test_mcp_tools(self):
        v=np.zeros(2048);v[0]=1
        self.assertAlmostEqual(compare_vectors(v.tolist(),v.tolist()),1)
        self.assertEqual(vector_statistics(v.tolist())["dimension"],2048)
    def test_mcp_invalid(self):
        with self.assertRaises(ValueError):compare_vectors([1],[1])
