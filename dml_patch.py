"""DirectML 兼容启动器

为什么需要这个文件
------------------
RVC 上游在 infer/module/models.py 的 SineGen._f02sine 里写了：

    rad += F.pad(rad_acc, (0, 0, 1, -1))

这条 pad 的 (1, -1) 落在 **batch 维**上：补 1 行、再删 1 行。RVC 推理时
batch 恒为 1，所以结果是"补一行 0、再把这唯一的行删掉"，剩下的仍是一行全 0，
这段加法对整个正弦激励**没有任何数值影响**（已用 torch 实测核对）。

但 torch-directml 见到"正负 padding 混用"就直接抛：
    RuntimeError: torch-dml currently doesn't support a mix of positive
    and negative padding values, must be all positive or all negative.

所以这里在运行时把这个方法换成不带该 pad 的等价实现，**不改上游任何一行代码**，
git 工作区保持干净，ff-only 同步不受影响。

怎么用
------
由 启动RVC.bat 调用：python dml_patch.py  →  打完补丁再跑 webui.py。
也可以单独执行 python dml_patch.py 启动同样的界面。
"""

import os
import sys
import runpy

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

# webui.py 依赖的这些环境变量，在这里先设好，和上游取值一致
os.environ.setdefault("weight_root", "assets/weights")
os.environ.setdefault("weight_pymss_root", "assets/pymss_weights")
os.environ.setdefault("index_root", "logs")
os.environ.setdefault("outside_index_root", "assets/indices")
os.environ.setdefault("rmvpe_root", "assets/rmvpe")

import torch  # noqa: E402
import numpy as np  # noqa: E402
from infer.module import models as _models  # noqa: E402


def _f02sine_directml(self, f0, upp):
    """与上游等价，只是去掉了 batch 维上的 F.pad(..., (0, 0, 1, -1))。"""
    rad = f0 / self.sampling_rate * torch.arange(1, upp + 1, device=f0.device)
    rad2 = torch.fmod(rad[..., -1:].float() + 0.5, 1.0) - 0.5
    rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
    # 上游：rad += F.pad(rad_acc, (0, 0, 1, -1))  ← 批大小为 1 时恒加 0，跳过
    rad = rad.reshape(f0.shape[0], -1, 1)
    rad = torch.multiply(
        rad,
        torch.arange(1, self.dim + 1, device=f0.device).reshape(1, 1, -1),
    )
    rand_ini = torch.rand(1, 1, self.dim, device=f0.device)
    rand_ini[..., 0] = 0
    rad += rand_ini
    return torch.sin(2 * np.pi * rad)


_models.SineGen._f02sine = _f02sine_directml

if __name__ == "__main__":
    if os.environ.get("RVC_DML_PATCH_QUIET") != "1":
        print("[补丁] 已应用 DirectML 兼容补丁：SineGen._f02sine（等价改写，不改上游文件）")
    runpy.run_path(os.path.join(ROOT, "webui.py"), run_name="__main__")