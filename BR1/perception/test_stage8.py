import unittest,tempfile
from pathlib import Path
from stage8 import run
from stage3 import receive
class Integration(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'out.npz'; r=run(3,p); s,t,h=receive(p)
            self.assertEqual(r['frames'],3); self.assertGreater(r['occupied'],0); self.assertFalse(s['valid']); self.assertTrue(h['simulation']); self.assertEqual(s['sequence'],t['sequence'])
