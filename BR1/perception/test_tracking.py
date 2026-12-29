import unittest
import numpy as np
from tracking_demo import EvidenceGrid,Tracker,cluster,N
class Tests(unittest.TestCase):
 def test_free_expiry(self):
  g=EvidenceGrid();g.move(0,0);f=np.zeros((N,N),bool);f[10,10]=True;g.update([],f,1);self.assertEqual(g.occ[10,10],0);g.update([],~np.ones_like(f),600000001);self.assertEqual(g.occ[10,10],-1)
 def test_occupied_priority(self):
  g=EvidenceGrid();g.move(0,0);g.update([(np.array([[.001,.001,.1]]),2)],np.ones((N,N),bool),1);self.assertEqual(g.occ[100,100],100)
 def test_track(self):
  t=Tracker()
  for i in range(12): r=t.update([(i*.02,0,.1)],i*100000000)
  self.assertEqual(r[0]['id'],0);self.assertTrue(r[0]['velocity_valid']);self.assertAlmostEqual(r[0]['vx'],.2,delta=.06);self.assertEqual(t.update([],1200000000)[0]['tracking_state'],'coasting');self.assertEqual(t.update([],2000000000),[])
 def test_cluster(self):
  p=np.array([[.01,.01,.1],[.02,.01,.1],[.03,.01,.1],[1,1,.1],[1.01,1,.1],[1.02,1,.1]]);self.assertEqual(len(cluster(p)),2)
if __name__=='__main__': unittest.main()
