import unittest
import numpy as np
from stage6 import ObservedGrid,ObservationPipeline,moving_candidates
from fusion_demo import N
class TestStage6(unittest.TestCase):
 def test_missing_depth_retains(self):
  g=ObservedGrid(); g.move(0,0); p=np.array([[.5,0,.1]]); g.observe([(p,1)],None,np.empty((0,3)),1); g.observe([],None,np.empty((0,3)),1000000000); self.assertEqual((g.occ==100).sum(),1)
 def test_no_free_from_single_ray(self):
  g=ObservedGrid(); g.move(0,0); p=np.array([[1.,0,.3]]); c,_=g.observe([(p,2)],np.array([0.,0.,.1]),p,1); self.assertFalse(c.any()); self.assertFalse((g.occ==0).any())
 def test_repeat_and_hit_priority(self):
  g=ObservedGrid(); g.move(0,0); p=np.array([[.5,0,.1]]); g.add(p,1,1); g.ray_evidence=lambda *a: g.occ==100; g.observe([],np.zeros(3),p,2); _,c=g.observe([(p,2)],np.zeros(3),p,3); self.assertEqual(c.sum(),1); self.assertEqual((g.occ==100).sum(),1)
 def test_epoch_reset(self):
  p=ObservationPipeline(); empty=np.empty((0,3)); p.update(1,[0,0,0,0,0],np.array([[.5,0,.1]]),empty); s,*_=p.update(2,[0,0,0,0,0],empty,empty,epoch=1); self.assertTrue((s['occupancy']==-1).all()); self.assertFalse(s['valid'])
