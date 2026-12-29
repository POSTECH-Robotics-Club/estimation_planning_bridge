import unittest
import numpy as np
from fusion_demo import *
class Tests(unittest.TestCase):
 def test_depth(self):
  np.testing.assert_allclose(depth_points(np.array([[1.]]),1,1,0,0),[[1,0,0]])
 def test_low_box(self):
  l,d,_=simulate((0,0,0,0,0),[(np.array([.7,-.15,0]),np.array([.95,.15,.1]))]); self.assertFalse(((l[:,2]>=.04)&(l[:,2]<=.4)).any()); self.assertTrue(((d[:,2]>=.04)&(d[:,2]<=.1)).any())
 def test_roll(self):
  g=Grid(); g.move(0,0); g.add(np.array([[.51,.31,.1]]),2,1000000); g.move(.2,0); s=g.snapshot(2000000,2); i,j=np.floor((np.array([.51,.31])-g.origin*RES)/RES).astype(int); self.assertEqual(s['occupancy'][j,i],100); self.assertEqual(s['age_ms'][j,i],1); self.assertEqual(s['observation_mask'][j,i],10)
 def test_unknown(self):
  g=Grid(); g.move(0,0); self.assertTrue((g.occ==-1).all())
if __name__=='__main__':unittest.main()
