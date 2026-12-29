import unittest
import numpy as np
from br1_mapping import demo_scan, load_replay, calibration_scan, Display
from dataclasses import replace
import tempfile, json
from pathlib import Path
from br1_mapping_core import *

class MappingTests(unittest.TestCase):
    def test_pitch_sign_and_mount_offset(self):
        c=Config();s=Scan(1_000_000_000,0.,1.,0.,.1,12.,np.array([1.]))
        f=process(s,FixedAttitude(10,0),c)
        p=np.deg2rad(10); x=1+c.lidar_xyz[0]; z=c.lidar_xyz[2]
        self.assertAlmostEqual(f['corrected_xyz'][0,0],np.cos(p)*x+np.sin(p)*z)
        self.assertAlmostEqual(f['corrected_xyz'][0,2],-np.sin(p)*x+np.cos(p)*z+c.wheel_radius_m)
    def test_no_free_claims_and_inflation(self):
        c=Config();s=Scan(1_000_000_000,0.,1.,0.,.1,12.,np.array([1.]))
        f=process(s,FixedAttitude(0,0),c)
        self.assertTrue(f['valid']);self.assertEqual(f['occupied_count'],1)
        self.assertEqual(set(np.unique(f['occupancy'])),{-1,100})
        self.assertTrue(np.all(f['costmap'][f['occupancy']==-1]==255))
        self.assertGreater(np.sum(f['obstacle_cost']>0),1)
        self.assertTrue(np.all(f['observation_mask'][f['occupancy']==100]==1))
    def test_missing_imu(self):
        c=Config();s=Scan(1_000_000_000,0.,.1,.02,.1,12.,np.array([1.,1.]))
        a=Attitudes([900_000_000,1_001_000_000],[0,0],[0,0])
        f=process(s,a,c);self.assertFalse(f['valid'])
        self.assertTrue(np.all(f['occupancy']==-1))
        self.assertFalse(f['obstacle_cost'].any())
    def test_excess_tilt(self):
        s=Scan(1,0.,.1,0.,.1,12.,np.array([1.]))
        self.assertFalse(process(s,FixedAttitude(30,0))['valid'])
    def test_ground_filter(self):
        s=Scan(1,0.,.1,0.,.1,12.,np.array([3.]))
        f=process(s,FixedAttitude(10,0))
        self.assertTrue(f['valid']);self.assertEqual(f['obstacle_count'],0)
    def test_demo(self):
        for i in range(0,100,10):
            s,a=demo_scan(i,Config());f=process(s,a)
            self.assertTrue(f['valid']);self.assertGreater(f['occupied_count'],0)
    def test_rotation_moves_actual_obstacle_and_grid(self):
        c=Config()
        s,a=calibration_scan()
        uncorrected=process(s,a,c)
        rotated=process(s,a,replace(c,yaw_deg=-90))
        np.testing.assert_array_equal(uncorrected['sensor_xy'],rotated['sensor_xy'])
        self.assertAlmostEqual(uncorrected['nearest_bearing_deg'],90,delta=1)
        self.assertAlmostEqual(rotated['nearest_bearing_deg'],0,delta=1)
        self.assertGreater(rotated['nearest_xy'][0],.79)
        self.assertLess(abs(rotated['nearest_xy'][1]),.01)
        x,y=rotated['nearest_xy']
        i,j=np.floor((np.array([x,y])-[rotated['origin_x'],rotated['origin_y']])/c.resolution).astype(int)
        self.assertEqual(rotated['occupancy'][j,i],100)
        self.assertEqual(rotated['obstacle_cost'][j,i],254)
    def test_demo_measurements_independent_of_correction(self):
        a=Config(yaw_deg=0)
        b=replace(a,yaw_deg=-90)
        s1,_=demo_scan(20,a)
        s2,_=demo_scan(20,b)
        np.testing.assert_array_equal(s1.ranges,s2.ranges)
    def test_export_matches_dashboard(self):
        c=Config(yaw_deg=-90)
        s,a=calibration_scan()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'map.npz'
            d=Display('demo',c,out,'test');d.publish(process(s,a,c))
            js=json.loads(d.payload)
            with np.load(out) as f:
                self.assertEqual(js['yaw_deg'],f['yaw_deg'])
                self.assertAlmostEqual(js['nearest_bearing_deg'],f['nearest_bearing_deg'])
                self.assertAlmostEqual(js['collision_radius'],f['collision_radius'])
                self.assertFalse(bool(f['valid_for_navigation']))
                self.assertAlmostEqual(float(f['collision_radius']),.262132,places=5)
    def test_time_interpolation(self):
        a=Attitudes([1_000_000_000,1_040_000_000],[0,1],[0,2])
        p,r,v=a.at([1_020_000_000],.08)
        self.assertTrue(v[0]);self.assertAlmostEqual(p[0],.5);self.assertAlmostEqual(r[0],1)
if __name__=='__main__': unittest.main()
