import unittest
import numpy as np
from run_perception_hold import Pipeline,Camera
from costmap_dashboard_hold import packet
from global_mapping import History

class HoldTest(unittest.TestCase):
    def setUp(self):
        self.p=Pipeline()
        self.pt=np.array([[.81,.01,.2]])
        self.empty=np.empty((0,3))

    def tick(self,ms,x=0,epoch=1,depth=None,lp=None):
        n=ms*1000000
        for k in (n-10000000,n):
            self.p.poses.add(k,[x,0,0,0,0],epoch)
        return self.p.update(n,self.empty if lp is None else lp,
                             self.empty if depth is None else depth,n,n if depth is not None else None)

    def test_move_hold_resume(self):
        self.assertEqual(self.tick(100)[0]['depth_mode'],'WAIT')
        s,_,_=self.tick(200,depth=self.pt)
        self.assertEqual(s['depth_mode'],'LIVE')
        s,t,h=self.tick(50200,.4)
        self.assertFalse(h['depth_valid'])
        self.assertEqual(h['depth_last_measurement_ns'],200000000)
        self.assertEqual(s['age_ms'][100,120],50000)
        self.assertTrue(s['depth_held_mask'][100,120])
        self.assertFalse(t['obstacles'])
        self.assertEqual(packet(History(),s,True)['depth'],'HOLD')
        self.assertFalse(self.tick(50300,4)[0]['depth_mask'].any())
        self.assertTrue(self.tick(50400)[0]['depth_held_mask'][100,140])
        s,_,_=self.tick(50500,depth=self.pt+[.2,0,0])
        self.assertEqual(s['occupancy'][100,140],-1)
        self.assertEqual(s['occupancy'][100,150],100)
        self.assertEqual(self.tick(50600,epoch=2)[0]['depth_mode'],'WAIT')

    def test_overlap(self):
        self.tick(100,depth=self.pt)
        s,_,h=self.tick(200,depth=self.empty,lp=self.pt)
        self.assertFalse(h['depth_valid'])
        self.assertFalse(s['depth_held_mask'].any())
        self.assertEqual(s['age_ms'][100,140],0)

    def test_buffer(self):
        cam=Camera()
        self.tick(100)
        for ms in (91,99,105):
            cam.frames.append((ms*1000000,np.array([[1 if ms!=99 else 0]]),(1,1,0,0)))
        self.assertEqual(cam.match(self.p,100000000)[0],91000000)
        self.assertIsNone(cam.match(self.p,200000000)[0])
