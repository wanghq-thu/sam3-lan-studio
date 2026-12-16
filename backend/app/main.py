import asyncio
import io
import secrets
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import sam3

images = {}
slots = asyncio.Semaphore(1)
pending = 0
TTL = 600
MAX_BYTES = 12 * 1024**2


def expire():
    for key, (_, deadline) in list(images.items()):
        if time.monotonic() >= deadline:
            images.pop(key)


async def cleanup():
    while True:
        await asyncio.sleep(15)
        expire()


def load_and_warm_up():
    models = sam3.load()
    with Image.open(Path(__file__).resolve().parents[2] / 'frontend/dist/sample.png') as sample:
        image = sample.convert('RGB')
    prompts = [Prompt(text='circle'), Prompt(points=[(160, 230, 1)]), Prompt(box=(360, 120, 580, 350))]
    for i, prompt in enumerate(prompts, 1):
        result = sam3.segment(models, image, prompt)
        print(f"SAM 3 Transformers 预热 {i}/3：{result['ms']} ms", flush=True)
    return models


@asynccontextmanager
async def lifespan(app):
    app.state.model = await asyncio.to_thread(load_and_warm_up)
    task = asyncio.create_task(cleanup())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        images.clear()


app = FastAPI(lifespan=lifespan)


class Prompt(BaseModel):
    text: str = Field('', max_length=100, pattern=r'^(?:\S.*)?$')
    points: list[tuple[int, int, Literal[0, 1]]] = Field(default_factory=list, max_length=32)
    box: tuple[int, int, int, int] | None = None


@app.get('/api/health')
async def health():
    return {'ready': getattr(app.state, 'model', None) is not None, 'pending': pending}


def decode(data):
    try:
        with Image.open(io.BytesIO(data), formats=['PNG', 'JPEG', 'WEBP']) as src:
            if src.width * src.height > 12_000_000 or max(src.size) > 8192 or getattr(src, "is_animated", False):
                raise HTTPException(413, '仅支持 1200 万像素以内、长边不超过 8192 的静态图片')
            return ImageOps.exif_transpose(src).convert('RGB')
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, '请上传有效的 JPEG、PNG 或 WebP 图片')


@app.post('/api/image')
async def upload(request: Request):
    if request.headers.get('content-type') != 'application/octet-stream':
        raise HTTPException(415, '请通过工作台上传')
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, '文件不能超过 12 MB')
        data.extend(chunk)
    expire()
    if len(images) >= 12:
        raise HTTPException(429, '图片缓存已满，请稍后重试')
    image = decode(data)
    token = secrets.token_urlsafe(32)
    images[token] = image, time.monotonic() + TTL
    return {'token': token, 'size': image.size}


@app.delete('/api/image')
async def clear(x_image: str = Header()):
    images.pop(x_image, None)
    return {'ok': True}


@app.post('/api/segment')
async def predict(q: Prompt, x_image: str = Header()):
    global pending
    expire()
    if x_image not in images:
        raise HTTPException(410, '图片已失效，请重新上传')
    image, _ = images[x_image]
    w, h = image.size
    if bool(q.text) == bool(q.points or q.box) or any(not (0 <= x < w and 0 <= y < h) for x, y, _ in q.points):
        raise HTTPException(400, '请提供文字或有效的图像提示')
    if q.box:
        a, b, c, d = q.box
        if not (0 <= a < c <= w and 0 <= b < d <= h):
            raise HTTPException(400, '请在图内拖动框选')
    if pending >= 4:
        raise HTTPException(429, '队列已满，请稍后重试')
    if getattr(app.state, 'model', None) is None:
        raise HTTPException(503, '模型尚未就绪')
    images[x_image] = image, time.monotonic() + TTL
    pending += 1
    try:
        async with slots:
            return await asyncio.to_thread(sam3.segment, app.state.model, image, q)
    finally:
        pending -= 1


app.mount('/', StaticFiles(directory=Path(__file__).resolve().parents[2] / 'frontend/dist', html=True))
