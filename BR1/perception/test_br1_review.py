import unittest
import numpy as np
from br1_map_review import History,local

class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.h=History()
        self.a=np.full((200,200),-1,np.int8)
        self.a[100,150]=100
        self.s=dict(frame_id='odom',frame_epoch=1,stamp_ns=5,sequence=1,
                    robot_x=0,robot_y=0,robot_yaw=1,origin_x=-2,origin_y=-2,
                    origin_yaw=0,resolution=.02,occupancy=self.a)

    def test_epoch(self):
        self.h.update(self.s)
        self.assertTrue(self.h.hits[200,220])
        self.a.fill(-1)
        self.h.update(dict(self.s,stamp_ns=6,frame_epoch=2))
        self.assertEqual(self.h.hits.sum(),0)
        self.assertEqual(len(self.h.path),1)

    def test_rolling(self):
        self.h.update(self.s)
        self.a[100,150]=-1
        self.a[100,100]=100
        self.h.update(dict(self.s,origin_x=-1,sequence=2,stamp_ns=6))
        self.assertEqual(self.h.hits.sum(),1)

    def test_stale(self):
        with self.assertRaises(ValueError):
            self.h.update(self.s,400000000)
        self.h.update(self.s)
        with self.assertRaises(ValueError):
            self.h.update(self.s)
        self.assertEqual(len(self.h.path),1)

    def test_radius(self):
        from costmap import COLLISION_RADIUS, INFLATION_RADIUS
        line=local(self.a)[100,:151][::-1]
        for i, value in enumerate(line):
            d=max(0, i*.02-.02/np.sqrt(2))
            expected=4 if i==0 else 3 if d<=COLLISION_RADIUS else 2 if d<=INFLATION_RADIUS else 0
            self.assertEqual(value,expected)
