import unittest
import numpy as np
from run_perception import Pipeline,PoseBuffer
class TestBridge(unittest.TestCase):
 def test_interp(self):
  b=PoseBuffer(); b.add(0,[0,0,3.13,0,0]); b.add(40_000_000,[1,0,-3.13,0,0]); self.assertAlmostEqual(b.at(20_000_000)[0],.5); self.assertAlmostEqual(b.at(20_000_000)[2],np.pi)
 def test_stale(self):
  b=PoseBuffer(); b.add(0,[0]*5); b.add(100_000_000,[0]*5)
  with self.assertRaises(ValueError): b.at(50_000_000)
 def test_scan_and_snapshot(self):
  p=Pipeline(); p.poses.add(0,[0]*5); p.poses.add(40_000_000,[0]*5); lp=p.scan([1],np.pi/2,0,20_000_000,0,[0,0,.265]); self.assertAlmostEqual(lp[0,0],1); s,t,h=p.update(20_000_000,lp,np.empty((0,3)),20_000_000); self.assertEqual((s['occupancy']==100).sum(),1); self.assertFalse(s['valid']); self.assertFalse(h['depth_valid'])
