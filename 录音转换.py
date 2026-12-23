"""录音 / 拖拽 → 选音色 → 点转换（极简页）

跟完整 WebUI 的区别
--------------------
只有三个东西：录一段或拖一个音频、选个音色、点转换。没有训练、没有设置项、没有参数表。
默认端口 7866，和完整界面（7865）互不打扰，两个可以同时开。

启动方式
--------
双击 启动RVC.bat 时选 2，或者直接跑：.venv\\Scripts\\python.exe 录音转换.py
"""

import os
import sys
import time
import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import dml_patch  # noqa: E402  必须最先导入：应用 DirectML 补丁 + 设好各路径环境变量

import gradio as gr  # noqa: E402
import soundfile as sf  # noqa: E402
import numpy as np  # noqa: E402

from configs.config import Config  # noqa: E402
from infer.vc.modules import VC  # noqa: E402
from infer.vc.utils import get_index_path_from_model  # noqa: E402

OUT_DIR = os.path.join(ROOT, "输出")
os.makedirs(OUT_DIR, exist_ok=True)

config = Config()
vc = VC(config)
_loaded = {"name": None}


def list_models():
    root = os.getenv("weight_root", "assets/weights")
    if not os.path.isdir(root):
        return []
    return sorted(
        f for f in os.listdir(root) if f.lower().endswith(".pth")
    )


def refresh_models(current=None):
    names = list_models()
    value = current if current in names else (names[0] if names else None)
    return gr.update(choices=names, value=value)


def open_output_folder():
    """在资源管理器里打开输出目录。"""
    try:
        os.startfile(OUT_DIR)  # 仅 Windows
        n = len([f for f in os.listdir(OUT_DIR) if f.lower().endswith(".wav")])
        return f"已打开：{OUT_DIR}\n目录里现在有 {n} 个 wav。"
    except Exception as e:
        return f"打不开文件夹：{type(e).__name__}: {e}\n路径：{OUT_DIR}"


def convert(model, transpose, index_rate, rec, up):
    path = rec or up
    if not path:
        return None, "还没有音频。\n左边点一下开始录，说完再点一下；或者直接把文件拖进右边的框。"
    if not model:
        return None, "还没有音色模型。把 .pth 放进 assets\\weights 再点「刷新模型列表」。"

    try:
        if _loaded["name"] != model:
            vc.get_vc(model)
            _loaded["name"] = model

        idx = get_index_path_from_model(model) or ""
        t0 = time.time()
        info, (sr, audio) = vc.vc_single(
            0,            # 说话人编号
            path,
            int(transpose),
            "rmvpe",
            idx,
            float(index_rate),
            0,            # 不重采样
            1,            # rms 混合
            0.33,         # 保护
        )
        cost = time.time() - t0

        if audio is None:
            return None, "转换失败：\n" + str(info)

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = os.path.splitext(model)[0]
        out_path = os.path.join(OUT_DIR, f"{stamp}_{stem}.wav")
        sf.write(out_path, audio, sr)

        msg = (
            f"完成，用了 {cost:.1f} 秒\n"
            f"输出：{out_path}\n"
            f"采样率 {sr} Hz，时长 {len(audio) / sr:.1f} 秒\n"
            f"索引：{'已使用' if idx else '未使用'}"
        )
        return out_path, msg
    except Exception as e:
        return None, f"出错了：{type(e).__name__}: {e}"


with gr.Blocks(title="RVC 录音转换") as demo:
    gr.Markdown("## 录一段 → 换音色 → 出结果")

    with gr.Row():
        model = gr.Dropdown(
            choices=list_models(),
            value=(list_models() or [None])[0],
            label="音色模型",
        )
        refresh = gr.Button("刷新模型列表")

    with gr.Row():
        transpose = gr.Slider(
            -24, 24, value=12, step=1,
            label="变调（默认 +12：男声转这些女声模型；女声说就用 0；女转男 -12）",
        )
        index_rate = gr.Slider(
            0, 1, value=0.75, step=0.05,
            label="检索特征占比（越高越像，太高可能发闷）",
        )

    with gr.Row():
        rec = gr.Audio(
            source="microphone",
            type="filepath",
            label="① 直接录：点一下开始，说完再点一下",
        )
        up = gr.Audio(
            source="upload",
            type="filepath",
            label="② 或者把音频文件拖到这里（mp3 / wav / m4a 都行）",
        )

    btn = gr.Button("开始转换", variant="primary")
    out = gr.Audio(type="filepath", label="结果（点右边的下载）")

    with gr.Row():
        open_dir = gr.Button("打开输出文件夹")
        info = gr.Textbox(label="状态", lines=4, value="准备就绪。")

    refresh.click(refresh_models, model, model)
    btn.click(convert, [model, transpose, index_rate, rec, up], [out, info])
    open_dir.click(open_output_folder, None, info)


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7866,
        inbrowser=True,
        show_error=True,
    )