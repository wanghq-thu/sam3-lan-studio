# SAM 3 LAN Studio

**English** | [简体中文](README.zh-CN.md)

**SAM 3 LAN Studio** is a browser-based workspace for image segmentation and video tracking powered by Meta’s Segment Anything Model 3 (SAM 3).

**LAN** stands for **Local Area Network**. Run the model on one server with an NVIDIA GPU. Other computers on the same network only need a browser. Python, CUDA, and the model weights stay on the server.

**Recommended: GeForce RTX 30 series or newer with at least 8 GB of VRAM.** The server selects BF16 or FP32 automatically. For FP32 video tracking, plan for at least 12 GB.

In a browser, drop in an image and use text, positive and negative points, or a box to export a full-resolution transparent PNG. For short videos, describe what to track and export an MP4 with masks, bounding boxes, and object IDs.

This is an unofficial project, not affiliated with Meta. SAM 3 responds to prompts rather than listing every object category automatically.

## Workspace overview

The workspace opens in **图片分割** (Image segmentation). Select **视频跟踪** (Video tracking) at the top to switch modes without leaving the page.

![SAM 3 LAN Studio with the model online, an empty image canvas on the left, and prompt and export controls on the right](examples/workspace.png)

### Image segmentation · Text vs. box prompts

![Select the tray and button cap with text, then draw a box around the entire assembly and export a transparent PNG](examples/demo.gif)

The checkerboard at the end highlights transparency in a cropped view of the exported PNG. [View a still image](examples/button-preview.png).

The [original photo](examples/tray.jpg) contains two red objects. Use `red plastic tray` for the tray on the left or `red button` for the cap on the right. To include the base, draw a box around the entire assembly.

| Text: `red button` | Box: include the base |
|---|---|
| ![Button cap](examples/button-detail.png) | ![Complete assembly](examples/box-detail.png) |

[Built-in sample](frontend/public/sample.png) · [Multiple instances](examples/result.png) · [Transparent PNG](examples/cutout.png)

### Example 1: Tracking two moving circles

We used a script to create the [two-circle video](frontend/public/circles.mp4). Enter `circle` to have SAM 3 detect and track both circles. Watch how each circle keeps its ID as it moves.

![SAM 3 marks each moving circle with a distinct mask color, bounding box, and ID](examples/video-tracking.gif)

Left: original video. Right: actual SAM 3 tracking output.

### Example 2: Tracking two bottles in handheld footage

We filmed this clip with a phone. With the prompt `bottle`, SAM 3 detects and tracks both bottles. As the camera angle and distance change, the masks and boxes adjust while each bottle keeps its ID.

![Masks and bounding boxes follow the bottles and change size as the camera moves](examples/bottle-tracking.gif)

Left: original video. Right: actual SAM 3 tracking output.

## GPU requirements and automatic precision

Set `SAM3_DTYPE` in `.env` and restart. Images and video share the same setting. Check the startup log for `torch.bfloat16` or `torch.float32`.

- `auto` (default, including when omitted): load BF16 weights and use BF16 autocast if the selected CUDA GPU supports BF16 natively. Otherwise use FP32 without autocast.
- `bf16`: require native BF16. Startup stops with an explanation if unavailable.
- `fp32`: use FP32 even on BF16-capable GPUs. This needs more VRAM and does not enable CPU inference.

### VRAM and video tracking tests

SAM 3 processed 18 frames from the 3-second two-circle video and 79 frames from the 13.2-second portrait MOV. The handheld GIF shows a 4-second excerpt starting at 6.5 seconds, with the same crop on both sides and no audio or source metadata.

| Precision | Images only | + Two circles | + Handheld video |
|---|---:|---:|---:|
| BF16 | 3.70 GiB | 5.27 GiB | 5.92 GiB |
| FP32 | 6.37 GiB | 9.69 GiB | 10.43 GiB |

Each row used a fresh process on one RTX 4090. We tested the tray photo, then two circles (18 frames), then the handheld clip (79 frames), keeping the models loaded. The columns show total process VRAM from `nvidia-smi` after each stage, not incremental costs, peaks, or minimum requirements. The BF16 run passed with a 7 GiB PyTorch allocator limit, not on a physical 8 GB card. Larger inputs or more objects may need more VRAM.

Both modes returned two IDs in every frame of both videos. On the handheld clip, the mean per-frame intersection over union (IoU) of the combined masks between modes was 99.51%. This measures agreement, not accuracy against ground truth.

## Installation with one Conda environment

The server uses Hugging Face Transformers. `Sam3Model` handles text prompts for images, and `Sam3TrackerModel` handles points and boxes. For video, `Sam3VideoModel` and `Sam3VideoProcessor` update object state in a single session across frames rather than segmenting each frame independently.

All three paths use the same local checkpoint, the GPU selected by `GPU_ID`, and one inference queue. The image models warm up at startup. The video model loads on the first tracking request and stays in GPU memory, increasing VRAM usage.

You don't need to install Meta's source package or create a separate virtual environment. See [Meta's installation guide](https://github.com/facebookresearch/sam3#installation) for the environment and PyTorch setup, and the Transformers documentation for [SAM 3](https://huggingface.co/docs/transformers/model_doc/sam3) and [SAM 3 Tracker](https://huggingface.co/docs/transformers/model_doc/sam3_tracker).

### 1. Environment and dependencies

The server needs Linux, a CUDA-capable NVIDIA GPU, and a driver and PyTorch build that support its architecture. Building the frontend requires Node.js 22.12+ and npm. Client machines only need a browser.

Tested with an RTX 4090, driver 570.133.20, Python 3.12, PyTorch 2.10.0+cu128, torchvision 0.25.0, and Transformers 5.23.0.

**Already have a working `sam3` Conda environment?** Run `conda activate sam3` and skip the environment creation and PyTorch installation below. You can keep Meta's `sam3` package installed. The startup script uses the active `python`, not a project-local `.venv`.

**New installation:** This example targets CUDA 12.8. Choose a compatible PyTorch build if your driver requires a different version.

```bash
conda create -n sam3 python=3.12 -y
conda activate sam3
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
```

For either setup, clone the repository if you don't already have it:

```bash
git clone https://github.com/wanghq-thu/sam3-lan-studio.git
cd sam3-lan-studio
```

From the repository root, install Transformers, safetensors, Pillow, NumPy, FastAPI, Uvicorn, and httpx for API tests:

```bash
python -m pip install -r requirements.txt
python -c 'import sys, torch, transformers; print(sys.executable, transformers.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported(including_emulation=False))'
```

The last two values refer to the current CUDA device. CUDA availability must be `True`. If native BF16 support is `False`, `auto` uses FP32. Older GPUs were not tested directly. These steps were verified in an existing Conda environment, not on a clean machine.

Video tracking also requires `ffmpeg` with the `libx264` encoder on the server. On Ubuntu or Debian, install and check it as follows. If FFmpeg is already installed, just run the check. Skip this step for image-only use.

```bash
sudo apt install ffmpeg
ffmpeg -hide_banner -encoders | grep libx264
```

### 2. Download the model from one source

Request access and accept the license as required by the model provider. If you have a complete snapshot, reuse it. You need `model.safetensors`, `config.json`, `processor_config.json`, and tokenizer files such as `tokenizer.json`, `tokenizer_config.json`, `merges.txt`, and `vocab.json`. **The server cannot start with `sam3.pt` alone.** It loads local files only and does not download missing weights at runtime.

**[Hugging Face · facebook/sam3](https://huggingface.co/facebook/sam3)** — Once approved, sign in with a read token when prompted. The dependencies for this version of Transformers include the `hf` CLI.

```bash
hf auth login
hf download facebook/sam3 --exclude 'sam3.pt' --local-dir "$HOME/models/facebook/sam3"
```

**[ModelScope · facebook/sam3](https://www.modelscope.cn/models/facebook/sam3)** — Install the optional downloader in the same Conda environment, or download the files manually from the model page.

```bash
python -m pip install modelscope
python -c 'from pathlib import Path; from modelscope.hub.snapshot_download import snapshot_download; snapshot_download("facebook/sam3", local_dir=str(Path.home()/"models/facebook/sam3"), ignore_file_pattern=["sam3.pt"])'
```

The upstream code and weights are subject to their respective licenses. This repository does not include model weights. Keep tokens and model files out of Git.

### 3. Build and start the server

```bash
npm --prefix frontend ci
npm --prefix frontend run build
cp -n .env.example .env
```

Edit `.env`. Bash sources this file, so use only trusted content.

```dotenv
HOST=0.0.0.0
PORT=8000
GPU_ID=0
SAM3_DTYPE=auto
SAM3_MODEL_DIR="$HOME/models/facebook/sam3"
```

Set `SAM3_MODEL_DIR` to the directory containing `config.json` and `model.safetensors`. `GPU_ID` selects the physical GPU.

**Trusted LAN only:** `HOST=0.0.0.0` listens on all IPv4 interfaces. It is not a browser address. There is no login or HTTPS. Restrict access to trusted networks or set `HOST=127.0.0.1` for local use only. `cp -n` preserves existing `.env` files; edit yours and restart to change the binding.

Start the server:

```bash
bash start.sh
```

The server runs text, point, and box prompts on the built-in sample before accepting requests. Once you see `Application startup complete`, open the address that matches your configuration:

- **Local access:** With the default settings, open `http://127.0.0.1:8000/` on the server itself.
- **LAN example:** With the default settings, if the GPU server's private IP is `192.168.1.100`, open `http://192.168.1.100:8000/` on another computer on the same LAN. Replace the example IP with your server's actual private IP.

To check readiness in the LAN example, open `http://192.168.1.100:8000/api/health`. The response should include `"ready": true`.

Press Ctrl+C to stop the server.

If the port is busy, change `PORT` and restart without rebuilding. You can also build the frontend on another machine with a suitable Node.js version and copy `frontend/dist` to the same location on the server.

## Usage and verification

The web interface is in Simplified Chinese. The instructions below include the on-screen button labels.

### Image segmentation

1. Click **试用示例图片** (Try sample image), keep `circle`, and click **开始分割** (Segment). Switch between the two instances, adjust mask opacity, or export both. Try `elephant` to check the no-match message.
2. Select or drop a static JPEG, PNG, or WebP image. Limits: 12 MiB, 12 million pixels, and 8,192 pixels on the longest side. English prompts such as `car` are recommended. The server returns up to 20 top-scoring instances.
3. In **点选** (Points), add positive points on the object and negative points on the background. In **框选** (Box), drag around the object. You can combine points and a box. Switching back to **文字** (Text) clears visual prompts. The PNG preserves the original dimensions without prompt markers or preview colors.
4. After building the frontend, run `python -m unittest backend.test_api` to check API limits. Then test GPU inference from another computer on the LAN.

### Video tracking

1. Select **视频跟踪** (Video tracking), click **试用双目标示例** (Try two-object sample), keep `circle`, and click **开始跟踪** (Start tracking). Alternatively, drop an MP4 or MOV file (0.5–20 seconds recommended, 50 MiB maximum) and describe the target in English, for example `car`. Video currently accepts text prompts only. Points and boxes are available for images.
2. Watch the frame counter and the IDs seen so far. The model tracks up to six objects at a time. Occlusion or re-entry can change IDs, so the cumulative count may exceed the number of visible objects. If you cancel, the current frame may finish first.
3. Switch between **原片** (Original) and **跟踪结果** (Tracking result), then click **导出跟踪 MP4** (Export tracked MP4). The output is silent H.264 video at 6 fps, up to 120 frames and 960 pixels on the longest side. If your browser cannot preview a MOV file, you can still submit it as long as the server can decode it.

The browser sends the video to the current server only when you start tracking. The server removes the temporary input and intermediate frames when the job ends. After downloading the result, the browser requests deletion of the server copy. Unclaimed results expire after about 10 minutes. Long video jobs can delay image requests.

## Historical image benchmarks

The table and CSV below used FP32 weights with BF16 autocast before automatic precision selection. Running the same procedure now uses `SAM3_DTYPE` from `.env`, so timings and memory use may differ.

We ran six independent processes one at a time on a single RTX 4090, using the same 2000 × 1500 tray photo and alternating which target went first. Each run recorded one cold inference, four additional warm-ups, 20 grouped calls, and 20 alternating calls. Of 270 calls, 240 contributed to steady-state statistics. The benchmark bypasses server warm-up to isolate the cold-start cost.

| Text prompt | Foreground pixels | Cold mean (3 each) | Steady mean (120 each) | Median | P95 |
|---|---:|---:|---:|---:|---:|
| red plastic tray | 1,067,489 | 493 ms | 104.77 ms | 105 ms | 107 ms |
| red button | 16,344 | 503.67 ms | 104.42 ms | 104 ms | 107 ms |

The tray covered about 65 times as many pixels as the button, yet their steady-state means differed by only 0.35 ms. Whichever prompt ran first incurred the cold-start cost. This comparison does not predict performance at different input resolutions.

Timings include preprocessing, inference, mask restoration, and transfer to the CPU. They exclude weight loading, PNG encoding, and network time. Peak memory allocated by PyTorch was 6,997 MiB for this image benchmark, not total GPU usage or a minimum VRAM requirement. The roughly 86 ms median from the previous native Meta implementation does not apply to this backend.

In the [raw data](benchmarks/transformers.csv), T denotes the tray and B the button. `ms` measures inference, while `with_encoding_ms` also includes mask encoding. To reproduce the benchmark, configure `.env` and run the following from the repository root. A separate process needs additional GPU memory.

```bash
(
  set -ea
  source .env
  export CUDA_VISIBLE_DEVICES="$GPU_ID"
  for i in {1..6}; do python -m backend.benchmark "$i"; done
) > outputs-local.csv
```

## Operating limits and troubleshooting

A single FastAPI process serves the frontend and API. Images go to the current server and are isolated by random tokens. The server caches up to 12 images in memory, expiring them about 10 minutes after upload or the last segmentation request. Remove an image to release it sooner.

Inference runs serially, with up to four requests including the active one. **Do not start multiple workers.** If GPU memory runs low, check `nvidia-smi`, select a free GPU with `GPU_ID`, or try a smaller image.

**Use only on a trusted LAN.** The app has no authentication or HTTPS. Do not expose it to the public internet. For connection failures, check `HOST`, the port, network isolation, and firewall rules. If the static directory is missing, build the frontend first. If `Sam3TrackerModel` fails to import, run `which python` and `python -m pip show transformers` to verify that the dependencies are installed in the active `sam3` environment.
