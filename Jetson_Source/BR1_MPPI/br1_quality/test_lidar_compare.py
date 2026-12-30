import unittest
import numpy as np
from test_depth_hold import HoldTest
from costmap_dashboard_hold import packet
from global_mapping import History
from costmap import build_costmap

class Compare(unittest.TestCase):
    def test_independent_layers(self):
        t=HoldTest(); t.setUp()
        s,_,_=t.tick(100,depth=t.pt,lp=np.array([[.41,.01,.2]]))
        a=s['lidar_occupancy']; self.assertEqual(a[100,140],-1)
        self.assertEqual(s['occupancy'][100,140],100)
        self.assertEqual(a[100,120],100)
        h,l=History(),History()
        packet(h,s,True); packet(l,dict(s,occupancy=a),True)
        self.assertGreater(h.hits.sum(),l.hits.sum())
        self.assertGreater(build_costmap(s['occupancy'])['obstacle_cost'].sum(),build_costmap(a)['obstacle_cost'].sum())
        s,_,_=t.tick(200,epoch=2)
        self.assertFalse((s['lidar_occupancy']==100).any())
