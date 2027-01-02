import unittest
from common import Common
class Test(unittest.TestCase):
    def setUp(self):
        self.c=Common(); self.t=10_000_000_000
        for t in (10.,10.02): self.c.add(dict(pose_valid=1,frame_epoch=1,host_time_s=t,roll_rad=.1,corrected_pitch_deg=2))
        self.d=dict(stamp_ns=self.t+10_000_000,candidate_valid=True,candidate_mppi_state=[1,2,.1,.2,.3],frame_epoch=2,frame_id='team_shadow_odom')
    def test_valid_diagnostic(self):
        x=self.c.convert(self.d,self.t+30_000_000); self.assertTrue(x['diagnostic_pose_valid']); self.assertFalse(x['valid']); self.assertFalse(x['control_ready']); self.assertEqual(x['frame_id'],'team_shadow_odom'); self.assertIsNone(x['mppi_state'])
    def test_stale(self): self.assertFalse(self.c.convert(self.d,self.t+400_000_000)['diagnostic_pose_valid'])
    def test_no_extrapolation(self): self.assertFalse(self.c.convert(dict(self.d,stamp_ns=self.t+30_000_000),self.t+40_000_000)['diagnostic_pose_valid'])
    def test_reset(self):
        self.c.add(dict(pose_valid=0)); self.assertFalse(self.c.convert(self.d,self.t+30_000_000)['diagnostic_pose_valid'])
if __name__=='__main__': unittest.main()
