"""Portable FP32 evaluator of the supplied H16 model, no training or substitute weights."""
import time
import numpy as np
from bootstrap import CNN, LIVE

class NumpyModel:
    def __init__(self):
        self.history = 16
        self.calls = 0
        with np.load(CNN/"cnn_h16_weights.npz", allow_pickle=False) as f:
            self.w = {k: f[k].astype(np.float32) for k in f.files}
        with np.load(LIVE/"code"/"cnn_norm.npz", allow_pickle=False) as f:
            assert int(f["history"]) == self.history
            self.norm = {k: f[k].astype(np.float32) for k in f.files if k != "history"}
        for k in ("seq", "ctx", "y"):
            if not np.isfinite(self.norm[k+"_std"]).all() or np.any(self.norm[k+"_std"] <= 0):
                raise ValueError("invalid normalization")
        self.layers = []
        for i in range(3):
            p, b = f"temporal.{4*i}.", f"temporal.{4*i+2}."
            w = self.w[p+"weight"].reshape(self.w[p+"weight"].shape[0], -1).T.copy()
            scale = self.w[b+"weight"] / np.sqrt(self.w[b+"running_var"] + np.float32(1e-5))
            shift = self.w[b+"bias"] - scale*self.w[b+"running_mean"]
            self.layers.append((w, self.w[p+"bias"], scale, shift))
    def normalized(self, seq, ctx):
        x = np.asarray(seq, np.float32)
        for w,b,scale,shift in self.layers:
            # cross correlation, SAME pad, Conv -> ReLU -> BatchNorm
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0,0),(0,0),(2,2))), 5, axis=2)
            cols = windows.transpose(0,2,1,3).reshape(len(x)*16,-1)
            x = (cols @ w + b).reshape(len(x),16,-1).transpose(0,2,1)
            x = np.maximum(x,0)*scale[None,:,None]+shift[None,:,None]
        x = np.concatenate([x.mean(axis=2), np.asarray(ctx,np.float32)], axis=1)
        x = np.maximum(x@self.w["head.0.weight"].T+self.w["head.0.bias"],0)
        return x@self.w["head.3.weight"].T+self.w["head.3.bias"]
    def predict(self, seq, ctx):
        n = self.norm
        y = self.normalized((seq-n["seq_mean"][None,:,None])/n["seq_std"][None,:,None], (ctx-n["ctx_mean"])/n["ctx_std"])
        self.calls += len(y)
        return np.clip(y,-4,4).astype(float)*n["y_std"]+n["y_mean"]

def create_model(backend):
    if backend == "numpy":
        return NumpyModel()
    if backend == "tensorrt":
        from trt_model import TrtModel
        return TrtModel(str(CNN))
    raise ValueError(backend)

def check_parity(model):
    # parity vectors in the supplied archive contain normalized network inputs
    with np.load(CNN/"cnn_h16_parity.npz",allow_pickle=False) as p:
        s,c,y = p["seq"],p["ctx"],p["y"]
        n=model.norm
        if isinstance(model,NumpyModel):
            actual=model.normalized(s,c)
            expected=y
        else:
            actual=model.predict(s*n["seq_std"][None,:,None]+n["seq_mean"][None,:,None], c*n["ctx_std"]+n["ctx_mean"])
            expected=np.clip(y,-4,4)*n["y_std"]+n["y_mean"]
        err=float(np.max(np.abs(actual-expected)))
        if not np.isfinite(err) or not np.allclose(actual,expected,rtol=2e-4,atol=2e-4):
            raise RuntimeError(f"H16 parity failed: {err:.6g}")
    model.calls=0
    return err
if __name__ == "__main__":
    import argparse
    a=argparse.ArgumentParser(); a.add_argument("--backend",choices=["numpy","tensorrt"],default="numpy")
    m=create_model(a.parse_args().backend)
    print("H16 PARITY PASS", check_parity(m))
