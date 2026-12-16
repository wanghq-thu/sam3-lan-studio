import base64
import csv
import io
import sys
import time
from pathlib import Path

from PIL import Image

from .app import sam3
from .app.main import Prompt


def benchmark(round_id):
    image = Image.open(Path('examples/tray.jpg')).convert('RGB')
    models = sam3.load()
    order = 'BT' if round_id % 2 else 'TB'
    writer = csv.writer(sys.stdout)
    if round_id == 1:
        writer.writerow(['round', 'phase', 'iteration', 'target', 'ms', 'with_encoding_ms', 'peak_MiB', 'score', 'pixels'])
    phases = [('first', order[0]), ('warmup', order * 2),
              ('block', order[0] * 10 + order[1] * 10), ('alternate', order * 10)]
    for phase, sequence in phases:
        for i, target in enumerate(sequence, 1):
            prompt = Prompt(text='red button' if target == 'B' else 'red plastic tray')
            start = time.perf_counter()
            result = sam3.segment(models, image, prompt)
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            item, = result['items']
            mask = Image.open(io.BytesIO(base64.b64decode(item['png'])))
            writer.writerow([round_id, phase, i, target, result['ms'], elapsed,
                             result['peakMiB'], item['score'], mask.getchannel('A').histogram()[255]])


if __name__ == '__main__':
    benchmark(int(sys.argv[1]))
