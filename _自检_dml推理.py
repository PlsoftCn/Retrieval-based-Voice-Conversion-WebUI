import os, sys, time
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("rmvpe_root", "assets/rmvpe")
os.environ.setdefault("weight_root", "assets/weights")
sys.path.insert(0, os.getcwd())

import torch
import torch_directml

dev = torch_directml.device(0)
print("device:", dev, "| name:", torch_directml.device_name(0))

# 造一段 2 秒、带谐波结构的准人声（220Hz 基频 + 谐波）
sr = 16000
t = np.arange(int(sr * 2.0)) / sr
f0 = 220.0
sig = np.zeros_like(t)
for k in range(1, 12):
    sig += (1.0 / k) * np.sin(2 * np.pi * f0 * k * t)
env = 0.5 * (1 - np.cos(2 * np.pi * np.minimum(t, 1.0) / 1.0))
sig = (0.3 * sig * env).astype(np.float32)

# 1) HuBERT on DirectML
t0 = time.time()
from infer.hubert import load_hubert_model
hm = load_hubert_model(dev, False)
print("hubert loaded: %.1fs" % (time.time() - t0))

import torch
feat_in = torch.from_numpy(sig).float().unsqueeze(0).to(dev)
t0 = time.time()
with torch.no_grad():
    out = hm(feat_in)
feat = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
print("hubert forward: %s | %.2fs" % (tuple(feat.shape), time.time() - t0))

# 2) RMVPE on DirectML
t0 = time.time()
from infer.rmvpe import RMVPE
rm = RMVPE("assets/rmvpe/rmvpe.pt", is_half=False, device=dev)
print("rmvpe loaded: %.1fs" % (time.time() - t0))
t0 = time.time()
f0_out = rm.infer_from_audio(sig, thred=0.03)
print("rmvpe f0: %.2fs | median=%.1fHz | frames=%d" % (time.time() - t0, float(np.median(f0_out[f0_out > 0])), len(f0_out)))
print("SELFTEST_OK")