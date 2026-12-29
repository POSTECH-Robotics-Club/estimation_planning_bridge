import unittest
import numpy as np
from costmap import build_costmap, COLLISION_RADIUS, INFLATION_RADIUS
from costmap_dashboard import packet
from global_mapping import History
from run_perception import Pipeline


class Integration(unittest.TestCase):
    def test_unknown_preserved(self):
        a=np.full((200,200),-1,dtype=np.int8)
        a[100,100]=100
        d=build_costmap(a)
        self.assertGreater(INFLATION_RADIUS,COLLISION_RADIUS)
        self.assertEqual(d['planning_cost'][100,100],254)
        self.assertEqual(d['obstacle_cost'][100,101],253)
        self.assertEqual(d['planning_cost'][100,101],255)

    def test_pipeline(self):
        p=Pipeline()
        for stamp in (0,40_000_000):
            p.poses.add(stamp,[0]*5)
        lp=p.scan([1],np.pi/2,0,20_000_000,0,[0,0,.265])
        s,_,_=p.update(20_000_000,lp,np.empty((0,3)),20_000_000)
        state=History()
        msg=packet(state,s,True)
        self.assertEqual(msg['robot'],[0,0,0])
        self.assertTrue(state.hits[200,220])
        self.assertFalse(s['valid'])

    def test_invalid_grid(self):
        with self.assertRaises(ValueError):
            build_costmap([[255]])
