@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"
title RVC 录音转换（端口 7866）

echo ============================================================
echo   RVC WebUI 启动器   （CPU + DirectML 路线）
echo   目录: %CD%
echo ============================================================
echo.

rem ---------- 1. 找 Python 3.12 ----------
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 (
    echo [错误] 没有找到 Python 3.12
    echo.
    echo 请先安装，命令如下（普通用户权限即可）：
    echo   winget install --id Python.Python.3.12 -e --scope user
    echo.
    pause
    exit /b 1
)
echo [OK] Python 3.12 已就绪

rem ---------- 2. 虚拟环境 ----------
if not exist ".venv\Scripts\python.exe" (
    echo [1/2] 首次运行：创建虚拟环境 .venv ...
    py -3.12 -m venv .venv
    if errorlevel 1 (
        echo [错误] 虚拟环境创建失败
        pause
        exit /b 1
    )
    echo [2/2] 安装依赖，下载约 1.2 GB，安装后占盘约 2.1 GB，首次大概 10-30 分钟 ...
    echo       用的是 requirments_cpu_py312.txt，会自动装 torch-directml 走核显
    ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
    ".venv\Scripts\python.exe" -m pip install -r requirments_cpu_py312.txt
    if errorlevel 1 (
        echo.
        echo [错误] 依赖安装失败。常见原因：网络中断、杀软拦截、磁盘不足。
        echo 重跑本脚本会继续安装，不会重复下载已完成的包。
        pause
        exit /b 1
    )
    echo [OK] 依赖安装完成
) else (
    echo [OK] 虚拟环境已存在
)

rem ---------- 3. 底模检查（只提示，不自动下载） ----------
set MODEL_MISS=0
if not exist "assets\hubert_base\config.json" set MODEL_MISS=1
if not exist "assets\rmvpe\rmvpe.onnx" set MODEL_MISS=1
if "%MODEL_MISS%"=="1" (
    echo.
    echo [提示] 底模不完整，转换会失败：
    echo        需要 assets\hubert_base\config.json + pytorch_model.bin
    echo        需要 assets\rmvpe\rmvpe.onnx（DirectML 走这个）和 rmvpe.pt
    echo        下载命令见《部署与备份手册.md》第 3.1 节
    echo.
) else (
    echo [OK] 底模已就绪
)

rem ---------- 3b. 音色模型检查 ----------
set PTH_COUNT=0
for %%f in (assets\weights\*.pth) do set /a PTH_COUNT+=1
if "%PTH_COUNT%"=="0" (
    echo [提示] assets\weights 里还没有音色 .pth，界面能开但没模型可选
    echo        下好后放进 D:\GtHbProj\RVC\assets\weights，再点界面里的「刷新音色列表」
)

rem ---------- 4. 直接打开录音转换页 ----------
set HF_ENDPOINT=https://hf-mirror.com
echo.
echo 正在打开「录音转换」页（端口 7866），约 20-30 秒后浏览器会自动打开
echo   需要参数齐全的完整界面，请双击 启动完整界面.bat
echo 关闭本窗口即退出服务。
echo.
rem 浏览器由 录音转换.py 里的 launch(inbrowser=True) 负责打开，这里不要再开一次，否则会弹出两个页面
".venv\Scripts\python.exe" "录音转换.py"

echo.
echo 服务已退出。
pause