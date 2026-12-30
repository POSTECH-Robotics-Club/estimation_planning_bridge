import unittest
import numpy as np
from run_perception_hold import Pipeline
from fusion_demo import transform,LIDAR
from depth_evidence import free_height_bands,ALL_BANDS
from quality import inspect_map
from costmap import build_costmap
from dynamic_costmap import build_dynamic

EMPTY=np.empty((0,3))
class InterfaceCompletion(unittest.TestCase):
    def setUp(self): self.p=Pipeline()
    def tick(self,k,lp=EMPTY,dp=EMPTY,depth=False,epoch=1,pose=(0,0,0,0,0),image=None):
        stamp=(k+1)*100_000_000
        for n in (stamp-10_000_000,stamp): self.p.poses.add(n,pose,epoch)
        s,t,h=self.p.update(stamp,lp,dp,stamp,stamp if depth else None,image,(400,400,319.5,239.5) if image is not None else None)
        self.assertEqual(inspect_map(s,t,h,stamp),[])
        return s,t,h
    @staticmethod
    def obstacle(x,y=0,z=.2):
        return np.array([[x,y+a,z] for a in np.arange(-.06,.07,.02)])

    def test_moving_and_fixed_and_coast(self):
        fixed=self.obstacle(1.4,.5)
        ids=[]
        for k in range(9):
            lp=np.vstack([self.obstacle(.5+.04*k),fixed])
            s,t,h=self.tick(k,lp)
            moving=[q for q in t['obstacles'] if q['motion_candidate']]
            if k>=3:
                self.assertEqual(len(moving),1)
                ids.append(moving[0]['id'])
                self.assertGreater(moving[0]['vx'],.25)
                self.assertTrue((s['dynamic_id']==moving[0]['id']).any())
        self.assertEqual(len(set(ids)),1)
        s,t,h=self.tick(9,fixed)
        self.assertEqual([q['tracking_state'] for q in t['obstacles'] if q['id']==ids[0]],['coasting'])
        self.assertFalse((s['dynamic_id']>=0).any())
        s,t,h=self.tick(17,fixed)
        self.assertNotIn(ids[0],[q['id'] for q in t['obstacles']])
        s,t,h=self.tick(18,epoch=2)
        self.assertFalse(t['obstacles'])
        self.assertFalse((s['occupancy']==100).any())

    def test_held_never_reobserved(self):
        for k in range(5):
            s,t,h=self.tick(k,dp=self.obstacle(.7+.04*k),depth=True)
        q=t['obstacles'][0]
        self.assertTrue(q['motion_candidate'])
        s,t,h=self.tick(5)
        self.assertEqual(t['obstacles'][0]['last_observed_ns'],q['last_observed_ns'])
        self.assertEqual(t['obstacles'][0]['observation_count'],q['observation_count'])
        self.assertFalse((s['dynamic_id']>=0).any())
        self.assertTrue(s['depth_held_mask'].any())
        self.assertFalse(h['depth_valid'])

    def test_ego_motion_static(self):
        world=self.obstacle(1.,.1)
        from fusion_demo import rot,WHEEL
        for k in range(8):
            pose=np.array([.025*k,0,.09*k,.01*k,.02*k])
            R=rot(pose[3],pose[4],pose[2])
            local=(world-[pose[0],pose[1],WHEEL])@R-LIDAR
            corrected=transform(local,LIDAR,pose)
            np.testing.assert_allclose(corrected,world,atol=1e-10)
            s,t,h=self.tick(k,corrected,pose=pose)
        self.assertFalse(any(q['motion_candidate'] for q in t['obstacles']))
        self.assertFalse((s['dynamic_id']>=0).any())

    def test_depth_free_and_occlusion(self):
        image=np.full((480,640),2.5,np.float32)
        low=self.obstacle(.8,0,.06)
        s,t,h=self.tick(0,dp=low,depth=True,image=image)
        self.assertTrue((s['occupancy']==0).any())
        self.assertEqual(s['occupancy'][100,140],100)
        self.assertEqual(s['lidar_occupancy'][100,140],-1)
        self.assertFalse((s['observation_mask'][s['occupancy']==100]&4).any())
        # Invalid near image or a closer wall cannot certify space behind it.
        b=free_height_bands(np.full_like(image,np.nan),(400,400,319.5,239.5),[0]*5,[.0255,.0175,.0205],[-100,-100])
        self.assertFalse(b.any())
        b=free_height_bands(np.full_like(image,.70),(400,400,319.5,239.5),[0]*5,[.0255,.0175,.0205],[-100,-100])
        self.assertNotEqual(b[100,150],ALL_BANDS)
        s,t,h=self.tick(7)
        self.assertFalse((s['occupancy']==0).any())
        self.assertEqual(s['occupancy'][100,140],100)
        self.assertFalse(s['free_height_mask'].any())

    def test_ambiguous_cross_sensor_and_prediction(self):
        for k in range(7):
            p=self.obstacle(.5+.04*k)
            s,t,h=self.tick(k,p,p,True)
        self.assertTrue(any(q['motion_candidate'] for q in t['obstacles']))
        self.assertFalse((s['dynamic_id']>=0).any()) # two competing owners
        raw=s['occupancy'].copy()
        s.update(build_costmap(raw)); v=build_dynamic(s,t['obstacles'])
        self.assertEqual(v['dynamic_cost_volume'].shape,(80,200,200))
        self.assertEqual(v['dynamic_cost_volume'].dtype,np.uint8)
        self.assertTrue((v['dynamic_cost_volume'][0]==254).any())
        self.assertTrue((v['dynamic_cost_volume'][20]!=v['dynamic_cost_volume'][0]).any())
        np.testing.assert_array_equal(s['occupancy'],raw)
        self.assertTrue((v['dynamic_total_cost']>=s['obstacle_cost']).all())

if __name__=='__main__': unittest.main()
