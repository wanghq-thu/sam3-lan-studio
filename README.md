# SAM 3 LAN Studio

在 Linux GPU 服务器上运行 SAM 3，用局域网浏览器选图、拖放、文字分割、正负点选和框选，导出原尺寸透明 PNG。非 Meta 官方项目。它按提示分割目标，不会自动列出图中所有类别。

![用文字分别选中托盘和按钮帽，再框选完整组件并导出透明 PNG](examples/demo.gif)

动图末尾的棋盘格展示了导出 PNG 的局部透明效果。[查看静态截图](examples/button-preview.png)

[实拍原图](examples/tray.jpg) 中有两个红色物体。输入 `red plastic tray` 可选中左侧托盘；输入 `red button` 选中右侧按钮帽。要保留底座，请把整个组件框进去。

| 文字：`red button` | 框选：包含底座 |
|---|---|
| ![按钮帽](examples/button-detail.png) | ![完整组件](examples/box-detail.png) |

[内置示例](frontend/public/sample.png) · [多目标分割](examples/result.png) · [透明 PNG](examples/cutout.png)

## 安装：一个 Conda 环境

服务端使用 Hugging Face Transformers，文字走 `Sam3Model`，点选和框选走 `Sam3TrackerModel`。两个模型从同一个本地快照加载，常驻单卡。无需安装 Meta 源码包，也无需额外创建 venv。安装环境和 PyTorch 的步骤参考 [Meta SAM 3 官方 GitHub](https://github.com/facebookresearch/sam3#installation)，模型调用参考 [SAM 3](https://huggingface.co/docs/transformers/model_doc/sam3) 和 [SAM 3 Tracker](https://huggingface.co/docs/transformers/model_doc/sam3_tracker)。

### 1. 环境和依赖

需要 Linux、支持 BF16 的 NVIDIA GPU 和兼容驱动，构建前端需要 Node.js 22.12+ 与 npm。浏览器端无需安装依赖。实测 RTX 4090、驱动 570.133.20、Python 3.12、PyTorch 2.10.0+cu128、torchvision 0.25.0、Transformers 5.23.0。

**已有官方 `sam3` 环境**：只需 `conda activate sam3`，跳过下面的环境创建和 PyTorch 安装。原来安装的 `sam3` 源码包可以保留。启动脚本只使用当前激活的 `python`，不再查找项目的 `.venv`。

**首次安装**：下面是官方 CUDA 12.8 示例，其他驱动环境请按官方兼容性说明选择 PyTorch。

```bash
conda create -n sam3 python=3.12 -y
conda activate sam3
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

两种情况接下来相同。还没有工作台源码时，先克隆并进入仓库：

```bash
git clone https://github.com/wanghq-thu/sam3-lan-studio.git
cd sam3-lan-studio
```

在工作台根目录安装补充依赖，包括 Transformers、safetensors、Pillow、NumPy、FastAPI、Uvicorn 和接口测试使用的 httpx：

```bash
python -m pip install -r requirements.txt
python -c 'import sys, torch, transformers; print(sys.executable, transformers.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
```

后两项应为 `True`。已在现有 Conda 环境验证，未在全新机器上重新安装。

### 2. 模型下载（二选一）

先按模型页面要求申请访问并接受许可。已经有完整快照就直接使用，不必下载第二份。需要 `model.safetensors`、`config.json`、`processor_config.json` 和分词器文件（如 `tokenizer.json`、`tokenizer_config.json`、`merges.txt`、`vocab.json`）。**只放 `sam3.pt` 不能启动**。服务只读取本地文件，不自动从网络获取模型。

**[Hugging Face · facebook/sam3](https://huggingface.co/facebook/sam3)**：获批后登录，按提示输入有读取权限的令牌。`hf` 随本版本 Transformers 的依赖安装。

```bash
hf auth login
hf download facebook/sam3 --exclude 'sam3.pt' --local-dir "$HOME/models/facebook/sam3"
```

**[ModelScope · facebook/sam3](https://www.modelscope.cn/models/facebook/sam3)**：在同一个 Conda 环境中安装可选下载工具，也可以从模型页面下载对应文件。

```bash
python -m pip install modelscope
python -c 'from pathlib import Path; from modelscope.hub.snapshot_download import snapshot_download; snapshot_download("facebook/sam3", local_dir=str(Path.home()/"models/facebook/sam3"), ignore_file_pattern=["sam3.pt"])'
```

权重和代码遵循各自上游许可。本仓库不含模型权重。不要将访问令牌或模型文件提交到 Git。

### 3. 构建和启动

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
SAM3_MODEL_DIR="$HOME/models/facebook/sam3"
```

`SAM3_MODEL_DIR` 填包含 `config.json` 和 `model.safetensors` 的目录。`HOST` 默认仅本机，局域网共享时改为服务器内网 IP；只允许受信任网段访问。`GPU_ID` 对应物理卡编号。执行：

```bash
bash start.sh
```

启动时使用内置示例依次预热文字、点选、框选，三次都成功后才接受请求。等待 `Application startup complete`，打开 `http://服务器内网IP:端口/`。`/api/health` 应返回 `ready: true`。Ctrl+C 停止。端口被占用时换一个未使用的 `PORT` 再启动，无需重建前端。前端可在另一台有合适 Node 的机器构建，把 `frontend/dist` 同步到服务器相同位置即可。

## 使用和验证

1. 点击“试用示例图片”，保留 `circle`，点击“开始分割”。可切换两个实例，调整遮罩强度或导出全部目标。`elephant` 用于试验未匹配提示。
2. 选择或拖入自己的静态 JPEG、PNG、WebP。限制 12 MiB、1200 万像素、长边 8192 像素。文字建议用英语，如 `car`。最多返回得分最高的 20 个实例。
3. 点选模式在目标内加正点、背景加负点，或拖框圈住目标后分割。点和框可组合，切回文字会清空图形提示。导出保留原图尺寸，不包含标记和预览色。
4. 构建前端后，用 `python -m unittest backend.test_api` 检查接口边界。再从另一台电脑访问并实测 GPU 推理。

## 性能复测

同一张 2000 × 1500 的托盘照片，在一张 RTX 4090 上启动 6 个独立进程，逐个运行，轮换先测的目标。每轮记录首次推理，随后额外预热 4 次，再连续和交替各测 20 次。共 270 次，稳定统计只取其中 240 次。这里刻意绕过服务启动预热，以测量冷启动影响。

| 文字提示 | 前景像素 | 首次均值（各 3 次） | 稳定均值（各 120 次） | 中位数 | P95 |
|---|---:|---:|---:|---:|---:|
| red plastic tray | 1,067,489 | 493 ms | 104.77 ms | 105 ms | 107 ms |
| red button | 16,344 | 503.67 ms | 104.42 ms | 104 ms | 107 ms |

前景面积相差约 65 倍，稳定均值只差 0.35 ms。首次推理额外耗时与谁先执行有关，不能据此推断不同输入分辨率的性能。计时含预处理、推理、掩膜恢复和回传 CPU，不含加载权重、PNG 编码或网络。PyTorch 峰值已分配显存为 6997 MiB，并非显卡总占用或最低配置。旧版 Meta 原生接口的约 86 ms 中位数不适用于当前后端。

[原始数据](benchmarks/transformers.csv)：T 为托盘，B 为按钮，`ms` 为推理耗时，`with_encoding_ms` 另含掩膜编码。可在已配置 `.env` 的项目根目录复测，注意另启进程需要额外显存：

```bash
(
  set -ea
  source .env
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  for i in {1..6}; do python -m backend.benchmark "$i"; done
) > outputs-local.csv
```

## 运行边界

FastAPI 单进程提供静态资源和 API。图片发送到当前服务器，按随机令牌隔离，仅在内存缓存，最多 12 张；上传或最后一次分割后约 10 分钟过期，移除可提前释放。推理串行执行，含执行中最多 4 个请求。不要开多个 worker。显存不足时用 `nvidia-smi` 检查空闲卡，切换 `GPU_ID` 或缩小图片重试。

无登录和 HTTPS，不要暴露到公网。局域网访问失败时先检查 HOST、端口、网络隔离和防火墙规则。找不到静态目录时先完成前端构建；无法导入 `Sam3TrackerModel` 时检查 `which python` 和 `python -m pip show transformers`，确认项目依赖安装在已激活的 `sam3` 环境中。