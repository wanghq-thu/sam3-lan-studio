import base64
import io
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image


def load():
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    checkpoint = Path(os.environ['SAM3_MODEL_DIR']) / 'sam3.pt'
    return Sam3Processor(build_sam3_image_model(
        checkpoint_path=str(checkpoint), load_from_HF=False, enable_inst_interactivity=True
    ))


def segment(processor, image, query):
    import torch

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        state = processor.set_image(image)
        if query.text:
            result = processor.set_text_prompt(prompt=query.text, state=state)
            scores = result['scores'].flatten().float().cpu().numpy()
            masks = result['masks'][:, 0].cpu().numpy()
        else:
            points = np.asarray(query.points, dtype=np.float32) if query.points else None
            masks, scores, _ = processor.model.predict_inst(
                state, point_coords=points[:, :2] if points is not None else None,
                point_labels=points[:, 2].astype(np.int32) if points is not None else None,
                box=np.asarray(query.box, dtype=np.float32) if query.box else None,
                multimask_output=False)
    torch.cuda.synchronize()
    elapsed = round((time.perf_counter() - start) * 1000)
    items = []
    for i in np.argsort(-scores)[:20]:
        if not masks[i].any():
            continue
        buf = io.BytesIO()
        mask = Image.fromarray((masks[i] > 0).astype(np.uint8) * 255)
        mask.putalpha(mask.copy())
        mask.save(buf, 'PNG')
        items.append(dict(score=round(float(scores[i]), 3), png=base64.b64encode(buf.getvalue()).decode()))
    return dict(items=items, ms=elapsed, peakMiB=round(torch.cuda.max_memory_allocated()/2**20))
