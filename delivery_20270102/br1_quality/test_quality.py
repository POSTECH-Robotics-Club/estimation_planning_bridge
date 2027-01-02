import json
import unittest
import time
import tempfile
from pathlib import Path
import numpy as np
from run_perception_hold import Pipeline
from quality import inspect_map, Report, output_row
from stage3 import publish
from run_costmap import process,load
from costmap_dashboard_hold import packet
from global_mapping import History

class Quality(unittest.TestCase):
    def setUp(self):
        self.n=n=time.time_ns()-10_000_000
        p=Pipeline()
        for k in (n-20_000_000,n):
            p.poses.add(k,[0]*5,4)
        pt=np.array([[1.,.2,.18],[1.02,.2,.18],[1.04,.2,.18]])
        self.s,self.t,self.h=p.update(n,pt,pt,n-100_000_000,n-5_000_000)
        self.p=p

    def test_valid_schema_not_drive(self):
        self.assertEqual(inspect_map(self.s,self.t,self.h,self.n),[])
        self.assertFalse(self.h['valid'])
        self.assertEqual(self.h['error_code'],0)
        self.assertFalse((self.s['occupancy']==0).any())

    def test_bad_grid(self):
        for k,v in [('origin_x',np.nan),('occupancy',np.zeros((200,200),float)),
                    ('frame_id','map'),('valid',True),('robot_yaw',np.inf),
                    ('occupancy',np.full((200,200),22,np.int8)),
                    ('occupancy',np.zeros((10,10),np.int8))]:
            with self.subTest(k=k):
                self.assertTrue(inspect_map(dict(self.s,**{k:v}),self.t,self.h,self.n))

    def test_times(self):
        for offset in (-1,300000001):
            self.assertTrue(inspect_map(self.s,self.t,self.h,self.n+offset))
        self.assertTrue(inspect_map(self.s,self.t,self.h,self.n,(4,1,self.n-1)))
        self.assertTrue(inspect_map(self.s,dict(self.t,frame_epoch=9),self.h,self.n))

    def test_invalid_track(self):
        self.s['dynamic_id'][0,0]=505
        self.assertTrue(inspect_map(self.s,self.t,self.h,self.n))
        self.s['dynamic_id'][0,0]=-1
        self.t['obstacles'][0]['radius']=0
        self.assertTrue(inspect_map(self.s,self.t,self.h,self.n))

    def test_generation(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            src,dst=root/'a.npz',root/'b.npz'
            r=Report(root,'costmap')
            f=Report(root,'fusion')
            last=None
            for step in range(2):
                if step:
                    n=time.time_ns()
                    for k in (n-1,n): self.p.poses.add(k,[0]*5,4)
                    self.s,self.t,self.h=self.p.update(n,np.array([[.5,0,.2]]),np.empty((0,3)),n)
                    self.assertEqual(self.h['error_code'],8)
                start=time.perf_counter_ns()
                publish(src,self.s,self.t,self.h)
                output_row(f,self.s,self.h,start,start,scan_count=step,camera_count=step)
                last=process(src,dst,r,last)
                s,t,h=load(dst)
                self.assertEqual(packet(History(),s)['seq'],step+1)
                self.assertFalse(s['valid'])
            self.assertEqual(last,process(src,dst,r,last))
            f.close()
            r.close()
            status=json.loads((root/'fusion_status.json').read_text())
            self.assertEqual(status['live_pct'],50)
            self.assertIn('p95',status['compute_ms'])
            self.assertEqual(r.reject,1)
