import base64
import io
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor, Sam3TrackerModel, Sam3TrackerProcessor


@dataclass
class Models:
    detector: Sam3Model
    detector_processor: Sam3Processor
    tracker: Sam3TrackerModel
    tracker_processor: Sam3TrackerProcessor


def inference_dtype():
    mode = os.getenv('SAM3_DTYPE', 'auto').strip().lower()
    if mode not in ('auto', 'bf16', 'fp32'):
        raise ValueError('SAM3_DTYPE 仅支持 auto、bf16 或 fp32')
    if not torch.cuda.is_available():
        raise RuntimeError('未找到可用的 NVIDIA GPU，请检查 GPU_ID、CUDA 和驱动')
    if mode == 'fp32':
        return torch.float32
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    if mode == 'bf16':
        raise RuntimeError('当前 GPU 不原生支持 BF16，请设置 SAM3_DTYPE=auto 或 fp32')
    return torch.float32


def load():
    path = Path(os.environ['SAM3_MODEL_DIR']).expanduser()
    if not (path / 'config.json').is_file():
        raise FileNotFoundError('SAM3_MODEL_DIR 应指向完整的 Transformers 模型目录，不能只放 sam3.pt')
    dtype = inference_dtype()
    print(f'SAM 3 推理精度：{dtype}', file=sys.stderr, flush=True)
    return Models(
        Sam3Model.from_pretrained(path, dtype=dtype, local_files_only=True, use_safetensors=True).eval().cuda(),
        Sam3Processor.from_pretrained(path, local_files_only=True),
        Sam3TrackerModel.from_pretrained(path, dtype=dtype, local_files_only=True, use_safetensors=True).eval().cuda(),
        Sam3TrackerProcessor.from_pretrained(path, local_files_only=True),
    )


def detect(models, image, text):
    processor = models.detector_processor
    inputs = processor(images=image, text=text, return_tensors='pt').to('cuda')
    output = models.detector(**inputs)
    result = processor.post_process_instance_segmentation(
        output, threshold=0.5, mask_threshold=0.5, target_sizes=[image.size[::-1]]
    )[0]
    return result['masks'], result['scores']


def track(models, image, query):
    processor = models.tracker_processor
    prompts = {}
    if query.points:
        prompts['input_points'] = [[[[x, y] for x, y, _ in query.points]]]
        prompts['input_labels'] = [[[label for _, _, label in query.points]]]
    if query.box:
        prompts['input_boxes'] = [[list(query.box)]]
    inputs = processor(images=image, **prompts, return_tensors='pt').to('cuda')
    output = models.tracker(**inputs, multimask_output=False)
    masks = processor.post_process_masks(output.pred_masks.float(), [image.size[::-1]])[0]
    return masks[0], output.iou_scores[0, 0]


def segment(models, image, query):
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
        'cuda', dtype=torch.bfloat16, enabled=models.detector.dtype == torch.bfloat16
    ):
        if query.text:
            masks, scores = detect(models, image, query.text)
        else:
            masks, scores = track(models, image, query)
        scores = scores.float().cpu().numpy()
        masks = masks.bool().cpu().numpy()
    torch.cuda.synchronize()
    elapsed = round((time.perf_counter() - start) * 1000)
    items = []
    for i in np.argsort(-scores)[:20]:
        if not masks[i].any():
            continue
        buf = io.BytesIO()
        mask = Image.fromarray(masks[i].astype(np.uint8) * 255)
        mask.putalpha(mask.copy())
        mask.save(buf, 'PNG')
        items.append(dict(score=round(float(scores[i]), 3), png=base64.b64encode(buf.getvalue()).decode()))
    return dict(items=items, ms=elapsed, peakMiB=round(torch.cuda.max_memory_allocated()/2**20))
