# SAM 3 LAN Studio

在 Linux GPU 服务器上运行 SAM 3，用局域网浏览器选图、拖放、文字分割、正负点选和框选，导出原尺寸透明 PNG。非 Meta 官方项目。它按提示分割目标，不会自动列出图中所有类别。

![用 red button 分割按钮帽](examples/button-preview.png)

[实拍原图](examples/tray.jpg) 中有两个红色物体。输入 `red plastic tray` 可选中左侧托盘；输入 `red button` 选中右侧按钮帽。要保留底座，请把整个组件框进去。

| 文字：`red button` | 框选：包含底座 |
|---|---|
| ![按钮帽](examples/button-detail.png) | ![完整组件](examples/box-detail.png) |

[内置示例](frontend/public/sample.png) · [多目标分割](examples/result.png) · [透明 PNG](examples/cutout.png)

## 快速启动

从项目根目录执行。需要 Linux、支持 BF16 的 NVIDIA GPU、兼容驱动、Python 3.12、Node.js 22.12+ 和 npm。浏览器端无需安装依赖。实测环境为单张 RTX 4090、驱动 570.133.20、PyTorch 2.10.0+cu128、torchvision 0.25.0，基于已有 SAM 3 环境；以下全新环境安装路径未独立复现。

**已有 SAM 3 环境**：激活后创建项目专用环境，不改原有包。确保原环境能导入官方 `sam3`。

```bash
conda activate sam3
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install fastapi==0.136.0 uvicorn==0.45.0 httpx==0.28.1
```

**没有 SAM 3 环境**：按 [Meta 官方说明](https://github.com/facebookresearch/sam3) 核对兼容性。以下使用 CUDA 12.8 对应的 PyTorch 包，驱动不匹配时请先处理环境问题。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt 'sam3 @ git+https://github.com/facebookresearch/sam3.git@5dd401d1c5c1d5c3eedff06d41b77af824517619'
```

**权重**：按 [SAM 3 模型卡](https://huggingface.co/facebook/sam3) 申请权限、阅读许可并下载可信的 `sam3.pt`。已有 ModelScope 的 `facebook/sam3` 快照可直接使用其中的 `sam3.pt`，仅有 `model.safetensors` 不适用。代码及权重遵循上游各自许可，本仓库不包含权重，不授予其再分发权。

**构建和配置**：

```bash
npm --prefix frontend ci
npm --prefix frontend run build
cp -n .env.example .env
```

编辑 `.env`（由 Bash 读取，只使用可信内容）：

```dotenv
HOST=127.0.0.1
PORT=8000
GPU_ID=0
SAM3_MODEL_DIR=/path/to/sam3
```

`SAM3_MODEL_DIR` 填包含 `sam3.pt` 的目录。`HOST` 默认仅本机，局域网共享时改为服务器内网 IP；只允许受信任网段访问。`GPU_ID` 对应物理卡编号。执行：

```bash
bash start.sh
```

等待 `Application startup complete`，打开 `http://服务器内网IP:端口/`。`/api/health` 应返回 `ready: true`。Ctrl+C 停止。端口被占用时换一个未使用的 `PORT` 再启动，无需重建前端。前端可在另一台有合适 Node 的机器构建，把 `frontend/dist` 同步到服务器相同位置即可。

## 使用和验证

1. 点击“试用示例图片”，保留 `circle`，点击“开始分割”。可切换两个实例，调整遮罩强度或导出全部目标。`elephant` 用于试验未匹配提示。
2. 选择或拖入自己的静态 JPEG、PNG、WebP。限制 12 MiB、1200 万像素、长边 8192 像素。文字建议用英语，如 `car`。最多返回得分最高的 20 个实例。
3. 点选模式在目标内加正点、背景加负点，或拖框圈住目标后分割。点和框可组合，切回文字会清空图形提示。导出保留原图尺寸，不包含标记和预览色。
4. 构建前端后，用 `python -m unittest backend.test_api` 检查接口边界。再从另一台电脑访问并实测 GPU 推理。

## 运行边界

FastAPI 单进程提供静态资源和 API。图片发送到当前服务器，按随机令牌隔离，仅在内存缓存，最多 12 张；上传或最后一次分割后约 10 分钟过期，移除可提前释放。推理串行执行，含执行中最多 4 个请求。不要开多个 worker。显存不足时用 `nvidia-smi` 检查空闲卡，切换 `GPU_ID` 或缩小图片重试。

无登录和 HTTPS，不要暴露到公网。局域网访问失败时先检查 HOST、端口、网络隔离和防火墙规则。找不到静态目录时先完成前端构建；找不到 `sam3` 时检查 `.venv` 继承的 Python 环境。