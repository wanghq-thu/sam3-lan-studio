import { useState, type PointerEvent } from "react";
export type Point = [number, number, number];
export type Box = [number, number, number, number];
export type Photo = {
  url: string;
  size: [number, number];
  token: string;
  name: string;
};
export type Item = { png: string; score: number };
export const colors = ["#2166ff", "#fe6244", "#13b982", "#965bff", "#ffb600"];

export async function cutout(photo: Photo, items: Item[]) {
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = photo.size;
  const ctx = canvas.getContext("2d")!;
  for (const item of items) {
    const mask = new Image();
    mask.src = "data:image/png;base64," + item.png;
    await mask.decode();
    ctx.drawImage(mask, 0, 0);
  }
  ctx.globalCompositeOperation = "source-in";
  const original = new Image();
  original.src = photo.url;
  await original.decode();
  ctx.drawImage(original, 0, 0);
  const link = document.createElement("a");
  link.download = "segment.png";
  link.href = canvas.toDataURL();
  link.click();
}

export function ImageCanvas({
  photo,
  mode,
  points,
  box,
  add,
  select,
  zoom,
  items,
  index,
  opacity,
}: {
  photo: Photo;
  mode: number;
  points: Point[];
  box?: Box;
  add: (p: Point) => void;
  select: (b: Box) => void;
  zoom: number;
  items: Item[];
  index: number;
  opacity: number;
}) {
  const [drag, setDrag] = useState<Box>();
  const [w, h] = photo.size;
  const pos = (e: PointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect();
    return [
      Math.max(
        0,
        Math.min(w - 1, Math.floor(((e.clientX - r.left) * w) / r.width)),
      ),
      Math.max(
        0,
        Math.min(h - 1, Math.floor(((e.clientY - r.top) * h) / r.height)),
      ),
    ];
  };
  const area = drag || box;
  return (
    <div
      className="photo"
      style={{
        width: `min(${zoom * 100}cqw,${(zoom * 100 * w) / h}cqh)`,
        aspectRatio: `${w}/${h}`,
        cursor: mode ? "crosshair" : "default",
        touchAction: mode ? "none" : "auto",
      }}
      onPointerDown={(e) => {
        if (!mode) return;
        const [x, y] = pos(e);
        if (mode === 3) {
          e.currentTarget.setPointerCapture(e.pointerId);
          setDrag([x, y, x, y]);
        } else add([x, y, mode === 1 ? 1 : 0]);
      }}
      onPointerMove={(e) => {
        if (drag) {
          const [x, y] = pos(e);
          setDrag([drag[0], drag[1], x, y]);
        }
      }}
      onPointerCancel={() => setDrag(undefined)}
      onPointerUp={(e) => {
        if (!drag) return;
        const [a, b] = drag,
          [x, y] = pos(e);
        setDrag(undefined);
        if (a !== x && b !== y)
          select([
            Math.min(a, x),
            Math.min(b, y),
            Math.max(a, x),
            Math.max(b, y),
          ]);
      }}
    >
      <img draggable={false} src={photo.url} alt="待分割图片" />
      {items.map(
        ({ png }, i) =>
          (index < 0 || index === i) && (
            <div
              key={i}
              className="mask"
              style={{
                background: colors[i % 5],
                opacity,
                maskImage: `url(data:image/png;base64,${png})`,
              }}
            />
          ),
      )}
      {points.map(([x, y, label], i) => (
        <b
          className="point"
          key={i}
          style={{
            left: (x / w) * 100 + "%",
            top: (y / h) * 100 + "%",
            background: label ? "#1266ff" : "#e94439",
          }}
        >
          {label ? "+" : "−"}
        </b>
      ))}
      {area && (
        <div
          className="box"
          style={{
            left: (Math.min(area[0], area[2]) / w) * 100 + "%",
            top: (Math.min(area[1], area[3]) / h) * 100 + "%",
            width: (Math.abs(area[0] - area[2]) / w) * 100 + "%",
            height: (Math.abs(area[1] - area[3]) / h) * 100 + "%",
          }}
        />
      )}
    </div>
  );
}
