import os, sys, time
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
os.environ.setdefault("weight_root", "assets/weights")
os.environ.setdefault("index_root", "logs")
os.environ.setdefault("rmvpe_root", "assets/rmvpe")
os.environ.setdefault("outside_index_root", "assets/indices")

import dml_patch  # noqa: F401  先打 DirectML 兼容补丁

from configs.config import Config
from infer.vc.modules import VC

cfg = Config()
vc = VC(cfg)

pth = "maobailing_rvc.pth"   # get_vc 内部会自动拼上 weight_root
idx = "logs/maobailing_rvc.index"

t0 = time.time()
vc.get_vc(pth)
print("[1] 模型加载完成 %.1fs | f0=%s version=%s tgt_sr=%s" % (time.time() - t0, vc.if_f0, vc.version, vc.tgt_sr))

t0 = time.time()
status, result = vc.vc_single(
    0,            # speaker id
    "测试素材/test_in.mp3",
    0,            # 变调
    "rmvpe",      # 音高算法
    idx,
    0.75,         # 检索特征占比
    0,            # 重采样
    1,            # rms 混合
    0.33,         # 保护
)
print("[2] 转换 %.1fs" % (time.time() - t0))
print("状态:", status[1] if isinstance(status, (tuple, list)) else status)

if result is None:
    print("FAIL: 无输出")
    raise SystemExit(1)

sr, out = result
import soundfile as sf
os.makedirs("输出", exist_ok=True)
sf.write("输出/转换结果_猫白灵.wav", out, sr)
print("[3] 输出: 输出/转换结果_猫白灵.wav | sr=%s | %.2fs | shape=%s" % (sr, len(out) / sr, out.shape))
print("CONVERT_OK")