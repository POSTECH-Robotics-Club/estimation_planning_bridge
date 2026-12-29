"""Offline tests; run python -m unittest discover -s tests -p test_costmap.py -v."""
import sys
from pathlib import Path
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from br1_costmap import (GridConfig, CostConfig, RollingGrid, xy_to_ij, build_costmap,
                         save_snapshot, load_snapshot, COST_UNKNOWN, COLLISION, HISTORICAL)
from br1_costmap_demo import Simulation


def full_free(g):
    y,x = np.indices(g.occupancy.shape)
    return np.column_stack((g.origin_x+(x.ravel()+.5)*g.config.resolution,
                             g.origin_y+(y.ravel()+.5)*g.config.resolution))


class TestCostmap(unittest.TestCase):
    def test_spec_index_and_row_major(self):
        i,j = xy_to_ij([.45,-.69],-.8,-1.2,.02)
        self.assertEqual((int(i),int(j)),(62,25))
        self.assertEqual(int(j)*200+int(i),5062)

    def test_grid_header_and_inflation(self):
        g=RollingGrid()
        g.observe_xy(0,free_xy=full_free(g),occupied_xy=[[.01,.01]],full_height_free=True)
        s=g.snapshot(0)
        self.assertTrue(s.valid)
        self.assertEqual(s.occupancy.shape,(200,200))
        self.assertEqual(s.occupancy.dtype,np.int8)
        self.assertEqual(s.header()["frame_id"],"odom")
        c=build_costmap(s)
        self.assertEqual(int(c.lookup([.01,.01])),254)
        self.assertEqual(int(c.lookup([.19,.01])),254)
        self.assertTrue(0<int(c.lookup([.35,.01]))<254)
        self.assertEqual(int(c.lookup([.55,.01])),0)
        self.assertAlmostEqual(float(c.distance_m[100,110]),.2,places=6)
        self.assertEqual(np.count_nonzero(s.occupancy==100),1)
        self.assertFalse(s.occupancy.flags.writeable)

    def test_unknown_and_outside(self):
        g=RollingGrid()
        g.observe_xy(0,free_xy=[[.01,.01]],full_height_free=True)
        c=build_costmap(g.snapshot(0))
        self.assertEqual(int(c.lookup([.01,.01])),254)  # unknown around footprint
        self.assertEqual(int(c.lookup([.01,.01],block_unknown_footprint=False)),0)
        self.assertEqual(int(c.lookup([.41,.41])),255)
        self.assertEqual(int(c.lookup([2.01,0.])),255)
        self.assertTrue(np.isinf(c.distance_m).all())

    def test_rolling_age_and_reset(self):
        g=RollingGrid()
        p=[.31,.21]
        g.observe_xy(0,occupied_xy=[p],occupied_source=2)
        old=g.snapshot(0)
        g.move_center(.41,-.31)
        g.observe_xy(50_000_000,free_xy=[[.01,.01]],full_height_free=True)
        new=g.snapshot(50_000_000)
        i,j=xy_to_ij(p,new.origin_x,new.origin_y,new.resolution)
        self.assertEqual(new.occupancy[j,i],100)
        self.assertEqual(new.age_ms[j,i],50)
        self.assertEqual(new.observation_mask[j,i],2|HISTORICAL)
        self.assertTrue(np.all(new.occupancy[:, -10:]==-1))
        self.assertEqual(np.count_nonzero(old.occupancy==100),1)
        g.move_center(20,20)
        self.assertTrue(np.all(g.occupancy==-1))
        g.reset(2)
        s=g.snapshot(0)
        self.assertEqual(s.frame_epoch,2)
        self.assertFalse(s.valid)
        self.assertEqual(s.sequence,0)

    def test_no_unsafe_clearing_and_age(self):
        g=RollingGrid()
        hit=[.31,.21]
        free=[.01,.01]
        g.observe_xy(0,occupied_xy=[hit],free_xy=[free],occupied_source=2,
                     free_source=2,full_height_free=True)
        g.observe_xy(100_000_000,free_xy=[hit],free_source=1)
        s=g.snapshot(100_000_000)
        i,j=xy_to_ij(hit,s.origin_x,s.origin_y,s.resolution)
        self.assertEqual(s.occupancy[j,i],100)
        self.assertEqual(s.age_ms[j,i],100)
        g.observe_xy(1_100_000_000)
        s=g.snapshot(1_100_000_000)
        self.assertEqual(s.occupancy[j,i],100)
        self.assertEqual(s.occupancy[100,100],-1)
        self.assertEqual(s.age_ms[100,100],65535)
        g.observe_xy(1_200_000_000,free_xy=[hit],free_source=2,full_height_free=True)
        self.assertEqual(g.snapshot(1_200_000_000).occupancy[j,i],0)

    def test_same_stamp_occupied_wins(self):
        g=RollingGrid()
        p=[[.01,.01]]
        g.observe_xy(0,occupied_xy=p,occupied_source=1,free_xy=p,full_height_free=True)
        g.observe_xy(0,free_xy=p,full_height_free=True)
        self.assertEqual(g.snapshot(0).occupancy[100,100],100)

    def test_stale_and_wrong_epoch_clock(self):
        g=RollingGrid(clock="test")
        g.observe_xy(0)
        s=g.snapshot(301_000_000)
        self.assertFalse(s.valid)
        self.assertTrue((build_costmap(s).cost == 255).all())
        for kwargs in (dict(frame_epoch=1),dict(clock="other")):
            with self.assertRaises(ValueError):
                g.observe_xy(400_000_000,**kwargs)
        with self.assertRaises(ValueError):
            g.observe_xy(10)

    def test_no_obstacle_and_boundary(self):
        g=RollingGrid()
        g.observe_xy(0,free_xy=full_free(g),full_height_free=True)
        c=build_costmap(g.snapshot(0))
        self.assertTrue((c.cost==0).all())
        self.assertEqual(int(c.lookup([1.99,0])),COLLISION)
        self.assertEqual(int(c.lookup([0,0])),0)

    def test_snapshot_roundtrip(self):
        g=RollingGrid()
        g.observe_xy(42,occupied_xy=[[.01,.01]],occupied_source=1)
        c=build_costmap(g.snapshot(42))
        with tempfile.TemporaryDirectory() as d:
            p=save_snapshot(Path(d)/"map.npz",c,metadata={"source":"test"})
            got=load_snapshot(p)
            self.assertEqual(got.header(),c.grid.header())
            for name in ("occupancy","age_ms","observation_mask"):
                np.testing.assert_array_equal(getattr(got,name),getattr(c.grid,name))
            with np.load(p,allow_pickle=False) as f:
                self.assertNotIn("dynamic_id",f.files)
                np.testing.assert_array_equal(f["costmap"],c.cost)

    def test_demo_blocked_motion_and_rolling(self):
        sim=Simulation(GridConfig(),CostConfig(),dict(update_hz=10,scan_rays=720,
                        scan_range_m=2.8,linear_speed_m_s=.25,angular_speed_rad_s=.45))
        sim.command="W"
        for _ in range(60): sim.step()
        self.assertEqual(sim.command,"STOP")
        self.assertGreater(sim.x,.4)
        self.assertLess(sim.x,.8)
        self.assertGreater(sim.snapshot.origin_x,-2.)
        self.assertTrue(sim.snapshot.valid)
        self.assertGreater(np.count_nonzero(sim.snapshot.occupancy==-1),0)
        self.assertGreater(np.count_nonzero(sim.snapshot.occupancy==100),0)
        sim.reset()
        self.assertEqual(sim.epoch,1)
        sim.command="A"
        sim.step()
        self.assertGreater(sim.yaw,0)

if __name__=="__main__":
    unittest.main()
