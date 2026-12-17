import os
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Event

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import Sam3VideoModel, Sam3VideoProcessor

from .sam3 import inference_dtype

FPS = 6
MAX_FRAMES = 120
MAX_BYTES = 50 * 1024**2
COLORS = ('#2266ff', '#e63977', '#009c76', '#ef7919', '#8939eb', '#008ca9')


@dataclass
class Job:
    progress: dict = field(default_factory=lambda: {'stage': '排队中'})
    cancel: Event = field(default_factory=Event)
    result: bytes | None = None
    expires: float = float('inf')


@lru_cache(maxsize=1)
def load():
    path = Path(os.environ['SAM3_MODEL_DIR']).expanduser()
    processor = Sam3VideoProcessor.from_pretrained(path, local_files_only=True)
    model = Sam3VideoModel.from_pretrained(
        path, dtype=inference_dtype(), local_files_only=True, use_safetensors=True
    ).eval().cuda()
    model.max_num_objects = len(COLORS)
    return model, processor


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-xerror', *args], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)


def overlay(image, result):
    draw = ImageDraw.Draw(image, 'RGBA')
    font = ImageFont.load_default(size=16)
    ids = []
    for obj, mask, box in zip(result['object_ids'].tolist(), result['masks'].cpu().numpy(), result['boxes'].tolist()):
        if not mask.any():
            continue
        ids.append(obj)
        color = COLORS[obj % len(COLORS)]
        image.paste(color, mask=Image.fromarray(mask.astype(np.uint8) * 110))
        x, y = map(int, box[:2])
        draw.rectangle(box, outline=color, width=2)
        y = max(0, y - 22)
        draw.rectangle((x, y, x + 46, y + 22), fill=color)
        draw.text((x + 4, y + 2), f'#{obj + 1}', font=font, fill='white')
    return ids


@torch.inference_mode()
def render(folder, prompt, job):
    job.progress = {'stage': '解码视频'}
    # Force MP4 demuxing and block external media references.
    ffmpeg('-protocol_whitelist', 'file', '-f', 'mov', '-threads', '2', '-i', str(folder / 'input.mp4'),
           '-map', '0:v:0', '-an', '-vf', f'fps={FPS},scale=min(960\\,iw):min(960\\,ih):force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2',
           '-frames:v', str(MAX_FRAMES + 1), '-threads', '2', str(folder / '%04d.png'))
    frames = sorted(folder.glob('*.png'))
    if len(frames) > MAX_FRAMES:
        raise ValueError('视频超过 20 秒，请先裁剪')
    if len(frames) < 2:
        raise ValueError('视频太短，请至少提供 0.5 秒')
    if job.cancel.is_set():
        return
    job.progress = {'stage': '准备视频模型', 'total': len(frames)}
    model, processor = load()
    session = processor.init_video_session(inference_device='cuda', video_storage_device='cpu', dtype=model.dtype)
    processor.add_text_prompt(session, prompt)
    seen = set()
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=model.dtype == torch.bfloat16):
        for i, path in enumerate(frames):
            if job.cancel.is_set():
                return
            with Image.open(path) as frame:
                image = frame.convert('RGB')
            if not i:
                size = image.size
            if image.size != size:
                raise ValueError('请使用固定分辨率的视频')
            inputs = processor(images=image, return_tensors='pt')
            outputs = model(inference_session=session, frame=inputs.pixel_values[0])
            result = processor.postprocess_outputs(session, outputs, original_sizes=inputs.original_sizes)
            # The streaming tracker uses dictionary length for frame numbering, not the pixel history.
            session.processed_frames[i] = None
            seen.update(overlay(image, result))
            image.save(path, compress_level=1)
            job.progress = {'stage': '跟踪中', 'frame': i + 1, 'total': len(frames), 'ids': sorted(seen)}
    if not seen:
        raise ValueError('未匹配目标，请更换描述后重试')
    job.progress = {**job.progress, 'stage': '生成 MP4'}
    out = folder / 'tracked.mp4'
    ffmpeg('-framerate', str(FPS), '-start_number', '1', '-i', str(folder / '%04d.png'), '-an',
           '-c:v', 'libx264', '-threads', '2', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out))
    job.result = out.read_bytes()
    job.progress = {**job.progress, 'stage': '完成', 'done': True}
