# SAM 3 LAN Studio

[English](README.md) | **简体中文**

**SAM 3 LAN Studio** 是一款网页工作台，使用 Meta 推出的 SAM 3（Segment Anything Model 3）进行图片分割和视频跟踪。

**LAN** 是 Local Area Network（局域网）的缩写。只需在一台配有 NVIDIA 显卡的服务器上部署模型，同一局域网内的其他电脑就能通过浏览器打开工作台，无需安装 Python、CUDA 或下载模型权重。

**推荐 GeForce RTX 30 系列及以上显卡，显存 8 GB 起。** 服务自动选择 BF16 或 FP32。使用 FP32 跟踪视频时，建议预留至少 12 GB 显存。

用浏览器拖入图片，按文字、正负点或框选分割，导出原尺寸透明 PNG；也可以拖入短视频，用文字指定目标，导出带遮罩、检测框和编号的 MP4。非 Meta 官方项目，不会自动列出所有类别。

## 工作台概览

工作台默认打开**图片分割**。点击顶部的**视频跟踪**即可切换模式，无需另开页面。

![SAM 3 LAN Studio 初始界面：模型在线，左侧为图片上传画布，右侧为分割提示和导出面板](examples/workspace.png)

### 图片分割 · 文字和框选

![用文字分别选中托盘和按钮帽，再框选完整组件并导出透明 PNG](examples/demo.gif)

动图末尾的棋盘格展示了导出 PNG 的局部透明效果。[查看静态截图](examples/button-preview.png)

[实拍原图](examples/tray.jpg) 中有两个红色物体。输入 `red plastic tray` 可选中左侧托盘；输入 `red button` 选中右侧按钮帽。要保留底座，请把整个组件框进去。

| 文字：`red button` | 框选：包含底座 |
|---|---|
| ![按钮帽](examples/button-detail.png) | ![完整组件](examples/box-detail.png) |

[内置示例](frontend/public/sample.png) · [多目标分割](examples/result.png) · [透明 PNG](examples/cutout.png)

### 示例一：双圆目标跟踪

这段[双圆运动视频](frontend/public/circles.mp4)由程序生成。输入 `circle`，SAM 3 会检测并持续跟踪两个圆。观察它们移动时各自的编号如何保持不变。

![两个圆移动时，SAM 3 分别用不同颜色的遮罩、检测框和编号标记它们](examples/video-tracking.gif)

左侧为原始视频，右侧为 SAM 3 实际跟踪结果。

### 示例二：真实场景目标跟踪

这段视频用手机手持拍摄。输入 `bottle`，SAM 3 会检测并持续跟踪两个瓶子。随着拍摄角度和距离变化，遮罩和检测框随之调整，两个瓶子各自的编号保持不变。

![镜头移动时，两个瓶子的遮罩和检测框跟随瓶身移动并改变大小](examples/bottle-tracking.gif)

左侧为原始视频，右侧为 SAM 3 实际跟踪结果。

## 显卡要求与自动精度选择

在 `.env` 中设置 `SAM3_DTYPE`，重启生效。图片和视频使用同一配置，启动日志会显示实际精度 `torch.bfloat16` 或 `torch.float32`。

- `auto`（默认，省略时也生效）：所选 CUDA 显卡原生支持 BF16 时加载 BF16 权重并启用 BF16 混合精度，否则使用 FP32 并关闭混合精度。
- `bf16`：强制使用 BF16，不支持时停止启动并给出提示。
- `fp32`：即使支持 BF16 也使用 FP32。显存需求更大，不代表支持 CPU 推理。

### 显存与视频跟踪测试

双圆视频长 3 秒，处理了 18 帧。实拍竖屏 MOV 长 13.2 秒，处理了 79 帧。实拍动图仅展示从第 6.5 秒开始的 4 秒片段，左右两侧同步裁取相同区域，不含音频和原片元数据。

| 推理精度 | 仅图片 | 再跟踪双圆 | 再跟踪实拍视频 |
|---|---:|---:|---:|
| BF16 | 3.70 GiB | 5.27 GiB | 5.92 GiB |
| FP32 | 6.37 GiB | 9.69 GiB | 10.43 GiB |

每组在单张 RTX 4090 上独立启动进程，依次测试托盘照片、双圆视频（18 帧）和实拍视频（79 帧），保留已加载的模型。各列是每阶段结束时 `nvidia-smi` 读取的进程总显存，不是增量、峰值或最低配置。BF16 在 PyTorch 显存分配上限设为 7 GiB 时通过测试，未在实体 8 GB 显卡上验证。大图或更多目标可能需要更多显存。

两种精度在两段视频的每一帧都返回两个编号。实拍视频中，两种精度的合并掩膜逐帧平均交并比（IoU）为 99.51%。这是两组结果的一致性，不是对照人工标注的准确率。

## 安装：一个 Conda 环境

服务端使用 Hugging Face Transformers，文字走 `Sam3Model`，点选和框选走 `Sam3TrackerModel`。视频使用 `Sam3VideoModel` 和 `Sam3VideoProcessor`，在同一个视频会话中持续更新目标状态，不是逐帧独立跑图片分割。三条路径读取同一个本地快照，共用 `GPU_ID` 指定的单卡和推理队列。图片模型启动时预热，视频模型首次跟踪时才加载，之后常驻，会额外占用显存。无需安装 Meta 源码包，也无需额外创建 venv。安装环境和 PyTorch 的步骤参考 [Meta SAM 3 官方 GitHub](https://github.com/facebookresearch/sam3#installation)，模型调用参考 [SAM 3](https://huggingface.co/docs/transformers/model_doc/sam3) 和 [SAM 3 Tracker](https://huggingface.co/docs/transformers/model_doc/sam3_tracker)。

### 1. 环境和依赖

需要 Linux、支持 CUDA 的 NVIDIA GPU，以及兼容该显卡架构的驱动和 PyTorch 版本，构建前端需要 Node.js 22.12+ 与 npm。浏览器端无需安装依赖。实测 RTX 4090、驱动 570.133.20、Python 3.12、PyTorch 2.10.0+cu128、torchvision 0.25.0、Transformers 5.23.0。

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
python -c 'import sys, torch, transformers; print(sys.executable, transformers.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported(including_emulation=False))'
```

后两项检查当前 CUDA 设备。CUDA 可用性应为 `True`；原生 BF16 支持为 `False` 时，`auto` 选择 FP32。尚未在老显卡上实测。已在现有 Conda 环境验证，未在全新机器上重新安装。

视频功能还需要服务器的 `ffmpeg` 命令支持 `libx264` 编码。Ubuntu / Debian 可用以下命令安装和检查，已有可用版本则只需检查。仅使用图片时可跳过。

```bash
sudo apt install ffmpeg
ffmpeg -hide_banner -encoders | grep libx264
```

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
HOST=0.0.0.0
PORT=8000
GPU_ID=0
SAM3_DTYPE=auto
SAM3_MODEL_DIR="$HOME/models/facebook/sam3"
```

`SAM3_MODEL_DIR` 填包含 `config.json` 和 `model.safetensors` 的目录。`GPU_ID` 对应物理卡编号。

**仅限可信内网**：默认 `HOST=0.0.0.0` 监听所有 IPv4 网络接口，不是浏览器访问地址。服务没有登录和 HTTPS，请限制访问来源。仅本机使用时设为 `HOST=127.0.0.1`。`cp -n` 不会覆盖已有 `.env`，旧部署需手动修改后重启才能改变监听地址。

启动服务：

```bash
bash start.sh
```

启动时使用内置示例依次预热文字、点选、框选，三次都成功后才接受请求。看到 `Application startup complete` 后，按以下配置打开浏览器：

- **本机访问**：保留默认配置，在服务器上打开 `http://127.0.0.1:8000/`。
- **局域网访问示例**：保留默认配置，假设 GPU 服务器的内网 IP 是 `192.168.1.100`，在同一局域网的另一台电脑上打开 `http://192.168.1.100:8000/`。请将示例 IP 换成服务器的实际内网 IP。

要确认服务是否就绪，打开 `http://192.168.1.100:8000/api/health`，返回结果应包含 `"ready": true`。

按 Ctrl+C 停止服务。端口被占用时换一个未使用的 `PORT` 再启动，无需重建前端。前端可在另一台有合适 Node 的机器构建，把 `frontend/dist` 同步到服务器相同位置即可。

## 使用和验证

1. 点击“试用示例图片”，保留 `circle`，点击“开始分割”。可切换两个实例，调整遮罩强度或导出全部目标。`elephant` 用于试验未匹配提示。
2. 选择或拖入自己的静态 JPEG、PNG、WebP。限制 12 MiB、1200 万像素、长边 8192 像素。文字建议用英语，如 `car`。最多返回得分最高的 20 个实例。
3. 点选模式在目标内加正点、背景加负点，或拖框圈住目标后分割。点和框可组合，切回文字会清空图形提示。导出保留原图尺寸，不包含标记和预览色。
4. 构建前端后，用 `python -m unittest backend.test_api` 检查接口边界。再从另一台电脑访问并实测 GPU 推理。

### 视频跟踪

1. 切换到“视频跟踪”，点击“试用双目标示例”，保留 `circle` 并点击“开始跟踪”。也可以拖入 MP4 或 MOV（建议 0.5–20 秒，最大 50 MiB），用英文描述目标，例如 `car`。视频目前只支持文字提示，点选和框选仅用于图片。
2. 查看进度和已出现的编号。最多同时跟踪 6 个目标；遮挡或重新入画可能改变编号，累计编号数不等于同屏目标数。可取消任务，正在处理的帧可能需要先完成。
3. 切换“原片”和“跟踪结果”，点击“导出跟踪 MP4”。导出为无声 H.264 视频，每秒 6 帧，最多 120 帧，长边不超过 960 像素。部分浏览器无法预览 MOV，但只要服务器能解码，仍可提交跟踪。

视频在点击开始后才上传到当前服务器。原片和中间帧保存在临时目录，任务结束后清理。浏览器取回结果后请求删除服务器副本；未取回的结果约 10 分钟后过期。长任务会让后续图片请求排队。

## 历史图片性能复测

下表和 CSV 使用的是自动选精度之前的 FP32 权重与 BF16 混合精度。现在运行同一复测流程会使用 `.env` 中的 `SAM3_DTYPE`，耗时和显存占用可能不同。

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