import unittest,tempfile
from pathlib import Path
import numpy as np
from stage3 import *
class Stage3(unittest.TestCase):
 def test_roundtrip(self):
  g=EvidenceGrid(); tr=Tracker()
  for k in range(8): s,t,h,_=step(g,tr,k,1000000000)
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'x.npz'; publish(p,s,t,h); a,b,c=receive(p); np.testing.assert_array_equal(a['occupancy'],s['occupancy']); self.assertFalse(a['valid'])
 def test_static_protected(self):
  g=EvidenceGrid(); g.move(0,0); g.occ[100,100]=100; g.seen[100,100]=1
  t=[dict(id=1,x=.01,y=.01,vx=.2,vy=0,radius=.2,velocity_valid=True,tracking_state='confirmed')]
  self.assertEqual(dynamic_labels(g,t,None,[(np.array([0,0,0]),np.array([.1,.1,.4]))],1)[100,100],-1)
  self.assertEqual(dynamic_labels(g,t,None,[],1)[100,100],1)
 def test_stale(self):
  s,t,h,_=step(EvidenceGrid(),Tracker(),0,1000000000)
  with self.assertRaises(AssertionError): validate(s,t,h,1400000000)
