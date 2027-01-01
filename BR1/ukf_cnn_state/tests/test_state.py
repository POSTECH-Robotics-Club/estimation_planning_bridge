import json,tempfile,time,unittest
from pathlib import Path
import numpy as np
from ukf_cnn_state.bridge import load_config
from ukf_cnn_state.estimator import FastUKF
from ukf_cnn_state.residual import demo_model,conv_forward,load_model,DT,HISTORY
from ukf_cnn_state.legacy_helpers import synthetic
from ukf_cnn_state.run import StateProvider
from ukf_cnn_state.train import init,forward,gradients,train

class Tests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_config()
        self.rows=list(synthetic(120))

    def test_short_gap(self):
        b=FastUKF(self.cfg,demo_model())
        b.step(self.rows[0]); p=b.step(self.rows[1]); segment=p["filter_segment"]
        p=b.step(self.rows[3])
        self.assertEqual(p["filter_segment"],segment)
        self.assertTrue(p["candidate_valid"])
        self.assertEqual(p["short_gap_samples"],1)
        self.assertIsNone(p["cnn_residual"])
        self.assertFalse(b.step(self.rows[20])["candidate_valid"])

    def test_causal_integration(self):
        b=FastUKF(self.cfg,demo_model())
        base=FastUKF(self.cfg)
        for r in self.rows[:45]: p=b.step(r); q=base.step(r)
        self.assertEqual(p["cnn_status"],"CNN_APPLIED_DEMO")
        self.assertIsNotNone(p["cnn_residual"])
        self.assertNotEqual(p["v"],q["v"])
        self.assertFalse(p["control_ready"])
        self.assertFalse(b.step(dict(self.rows[45],imu_data_valid=0))["candidate_valid"])

    def test_state_interface(self):
        p=StateProvider(self.cfg,demo_model(),require_cnn=True)
        q=p.step(self.rows[0])
        self.assertIsNone(q["mppi_state"])
        for r in self.rows[1:20]: q=p.step(r)
        self.assertTrue(q["candidate_valid"])
        self.assertFalse(q["ready_for_analysis"])
        self.assertEqual(q["reason"],"CNN_NOT_READY")
        self.assertIsNone(q["mppi_state"])
        for r in self.rows[20:45]: q=p.step(r)
        self.assertTrue(q["ready_for_analysis"])
        self.assertEqual(q["estimator_mode"],"UKF_CNN")
        self.assertEqual(len(q["mppi_state"]),5)
        self.assertTrue(q["test_weights"])
        self.assertFalse(q["checkpoint_loaded"])
        for k in ("valid","control_ready","pose_transform_valid","map_alignment_verified"):
            self.assertFalse(q[k])
        self.assertNotIn("v_cmd",q)
        self.assertNotIn("omega_cmd",q)
        q=p.invalid("TIMEOUT",False)
        self.assertIsNone(q["mppi_state"])
        self.assertFalse(q["ready_for_analysis"])
        self.assertFalse(q["candidate_valid"])

    def test_ukf_only(self):
        p=StateProvider(self.cfg)
        for r in self.rows[:20]: q=p.step(r)
        self.assertTrue(q["ready_for_analysis"])
        self.assertEqual(q["estimator_mode"],"UKF_ONLY")
        self.assertEqual(q["cnn_status"],"NO_CHECKPOINT")
        self.assertFalse(q["cnn_applied"])
        self.assertFalse(q["control_ready"])

    def test_stale_and_gap(self):
        p=StateProvider(self.cfg,demo_model(),require_cnn=True)
        for r in self.rows[:45]: q=p.step(r)
        self.assertTrue(q["ready_for_analysis"])
        q=p.step(self.rows[46])
        self.assertEqual(q["estimator_mode"],"UKF_ONLY")
        self.assertFalse(q["ready_for_analysis"])
        self.assertIsNone(q["mppi_state"])
        old=p.step(self.rows[47],replay=False,now_ns=10**12)
        self.assertFalse(old["candidate_valid"])
        self.assertIsNone(old["mppi_state"])
        self.assertEqual(old["reason"],"INPUT_STALE")

    def test_conv_gradient(self):
        rng=np.random.default_rng(5)
        w=init(rng)
        x=rng.normal(size=(3,HISTORY,8)).astype(np.float32)
        c=rng.normal(size=(3,1)).astype(np.float32)
        y=rng.normal(size=(3,2)).astype(np.float32)
        g=gradients(w,x,c,y)
        for name in ("conv1_w","conv2_w","head1_w","head2_w"):
            idx=np.unravel_index(np.argmax(np.abs(g[name])),g[name].shape)
            v=w[name][idx]; eps=.001
            w[name][idx]=v+eps; a=np.mean((forward(w,x,c)[0]-y)**2)
            w[name][idx]=v-eps; b=np.mean((forward(w,x,c)[0]-y)**2)
            w[name][idx]=v
            self.assertAlmostEqual(float(g[name][idx]),float((a-b)/(2*eps)),delta=.002)

    def test_train_checkpoint_inference(self):
        # Artificial labels are used only in unit test; no deployable weights shipped.
        rng=np.random.default_rng(8)
        groups={}
        for ep in range(4):
            groups[ep]=[]
            for _ in range(64):
                h=rng.normal(0,.2,(HISTORY,8)).astype(np.float32)
                ctx=np.array([rng.uniform(-.1,.1)],np.float32)
                target=np.array([.003+.001*ctx[0],.02-.002*ctx[0]])
                groups[ep].append((h,ctx,target))
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"trained.npz"
            meta=train(groups,self.cfg,path,epochs=4)
            self.assertTrue(meta["heldout_improves_both"])
            cnn=load_model(path,self.cfg)
            h,c,y=groups[0][0]
            w=cnn.w
            z=(h-w["sensor_mean"])/w["sensor_std"]
            ctx=(c-w["torque_mean"])/w["torque_std"]
            ref=forward(w,z[None],ctx[None])[0][0]*w["target_std"]+w["target_mean"]
            np.testing.assert_allclose(conv_forward(h,c[0],w,meta),ref,atol=1e-6)
            with self.assertRaises(ValueError):
                bad=json.loads(json.dumps(self.cfg)); bad["robot_params"]["wheel_radius"]*=.9
                load_model(path,bad)

if __name__=="__main__": unittest.main()
