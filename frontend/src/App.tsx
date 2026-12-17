import { useState, useRef, useEffect } from "react";
import { createRoot } from "react-dom/client";
import {
  Scan,
  Upload,
  Download,
  Plus,
  Minus,
  BoxSelect,
  MousePointer2,
  Type,
  ScanLine,
  Trash2,
  Layers,
  Undo2,
  ShieldCheck,
  ImagePlus,
} from "lucide-react";
import {
  ImageCanvas,
  cutout,
  colors,
  type Photo,
  type Point,
  type Item,
  type Box,
} from "./ImageCanvas";
import { VideoStudio } from "./VideoStudio";
import "./style.css";

async function request(path: string, options?: RequestInit) {
  const response = await fetch("/api/" + path, options);
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail;
    throw Error(
      typeof detail === "string" ? detail : "请求失败，请检查服务或缩小图片",
    );
  }
  return response.json();
}
function App() {
  const [video, setVideo] = useState(false);
  const [photo, show] = useState<Photo>(),
    [mode, switchMode] = useState(0),
    [text, type] = useState(""),
    [points, mark] = useState<Point[]>([]),
    [box, frame] = useState<Box>();
  const [items, result] = useState<Item[]>([]),
    [index, focus] = useState(-1),
    [opacity, fade] = useState(0.55),
    [zoom, scale] = useState(1);
  const [message, say] = useState(""),
    [busy, wait] = useState(""),
    [ready, online] = useState(false),
    [drag, over] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const check = () =>
      request("health")
        .then((r) => online(r.ready))
        .catch(() => online(false));
    check();
    const id = setInterval(check, 15000);
    return () => clearInterval(id);
  }, []);
  function invalidate() {
    result([]);
    focus(-1);
    say("");
  }
  function reset() {
    invalidate();
    frame(undefined);
    mark([]);
    type("");
  }
  function remove() {
    if (photo) {
      URL.revokeObjectURL(photo.url);
      void request("image", {
        method: "DELETE",
        headers: { "x-image": photo.token },
      }).catch(() => {});
    }
    show(undefined);
    reset();
    scale(1);
    switchMode(0);
  }
  async function upload(file: File, sample = false) {
    if (busy) return;
    if (file.size > 12 * 1024 ** 2) return say("文件不能超过 12 MB");
    wait("正在上传…");
    say("");
    try {
      const data = await request("image", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
      remove();
      show({ ...data, name: file.name, url: URL.createObjectURL(file) });
      if (sample) type("circle");
    } catch (e) {
      say((e as Error).message);
    } finally {
      wait("");
    }
  }
  async function run() {
    if (!photo || busy) return;
    invalidate();
    wait("排队 / 分割中…");
    try {
      const data = await request("segment", {
        method: "POST",
        headers: { "x-image": photo.token, "Content-Type": "application/json" },
        body: JSON.stringify(mode ? { points, box } : { text: text.trim() }),
      });
      result(data.items);
      say(
        data.items.length
          ? `显示 ${data.items.length} 个目标 · 推理 ${data.ms} ms`
          : "未匹配目标，请换个提示",
      );
    } catch (e) {
      say((e as Error).message);
    } finally {
      wait("");
    }
  }
  const pick = () => input.current?.click();
  return (
    <>
      <header>
        <Scan size={30} color="#275ef2" />
        <strong>SAM 3</strong> LAN Studio{" "}
        <div className="tabs media-picker">
          <button aria-pressed={!video} onClick={() => setVideo(false)}>
            图片分割
          </button>
          <button aria-pressed={video} onClick={() => setVideo(true)}>
            视频跟踪
          </button>
        </div>
        <span className="status">
          <i className={ready ? "on" : ""} />
          {ready ? "模型在线" : "连接中或离线"}
        </span>
      </header>
      <main hidden={video}>
        <section>
          <nav>
            <b>{photo?.name || "图像画布"}</b>
            {photo && (
              <>
                <small>{photo.size.join(" × ")}</small>
                <button disabled={!!busy} onClick={pick}>
                  <ImagePlus />
                  换图
                </button>
                <button title="移除图片" disabled={!!busy} onClick={remove}>
                  <Trash2 />
                </button>
              </>
            )}
          </nav>
          <input
            hidden
            ref={input}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) upload(f);
              e.target.value = "";
            }}
          />
          <div
            className={"stage " + (drag ? "drag" : "")}
            onDragOver={(e) => {
              e.preventDefault();
              over(true);
            }}
            onDragLeave={(e) => {
              if (!e.currentTarget.contains(e.relatedTarget as Node))
                over(false);
            }}
            onDrop={(e) => {
              e.preventDefault();
              over(false);
              const f = e.dataTransfer.files[0];
              if (f) upload(f);
            }}
          >
            {photo ? (
              <ImageCanvas
                {...{
                  photo,
                  mode: busy ? 0 : mode,
                  points,
                  box,
                  items,
                  index,
                  zoom,
                  opacity,
                }}
                add={(p) => {
                  if (points.length >= 32) return say("最多 32 个点");
                  invalidate();
                  mark([...points, p]);
                }}
                select={(b) => {
                  invalidate();
                  frame(b);
                }}
              />
            ) : (
              <div className="empty">
                <svg
                  width="184"
                  height="138"
                  viewBox="0 0 184 138"
                  aria-hidden="true"
                >
                  <rect
                    x="21"
                    y="25"
                    width="125"
                    height="91"
                    rx="12"
                    transform="rotate(-12 83 70)"
                    fill="#b8d1ff"
                  />
                  <g transform="rotate(7 102 70)">
                    <rect
                      x="39"
                      y="20"
                      width="126"
                      height="95"
                      rx="12"
                      fill="#fff"
                    />
                    <clipPath id="crop">
                      <rect x="45" y="26" width="114" height="83" rx="7" />
                    </clipPath>
                    <g clipPath="url(#crop)">
                      <path fill="#deeaff" d="M40 20H166V113H40z" />
                      <circle cx="128" cy="49" r="12" fill="#ffaf66" />
                      <path d="M40 98L83 47L137 112H40" fill="#699cff" />
                      <path d="M59 115L122 68L168 100V116" fill="#235af3" />
                    </g>
                  </g>
                  <path
                    stroke="#164cc9"
                    strokeWidth="3"
                    fill="none"
                    d="M66 57V40H83M66 85V102H83M145 57V40H128M145 85V102H128"
                  />
                </svg>
                <h1>拖放图片到这里</h1>
                <p>JPEG、PNG 或 WebP，最大 12 MB</p>
                <button className="primary" disabled={!!busy} onClick={pick}>
                  <Upload />
                  选择本地图片
                </button>
                <button
                  className="example"
                  disabled={!!busy}
                  onClick={async () => {
                    try {
                      const blob = await (await fetch("/sample.png")).blob();
                      upload(
                        new File([blob], "sample.png", { type: "image/png" }),
                        true,
                      );
                    } catch {
                      say("示例加载失败");
                    }
                  }}
                >
                  试用示例图片
                </button>
              </div>
            )}
          </div>
          <footer>
            <ShieldCheck />
            图片仅发送至当前服务器
            <div />
            <button
              title="缩小"
              disabled={!photo || zoom <= 0.5}
              onClick={() => scale(zoom - 0.25)}
            >
              <Minus />
            </button>
            <button disabled={!photo} onClick={() => scale(1)}>
              {zoom * 100}%
            </button>
            <button
              title="放大"
              disabled={!photo || zoom >= 4}
              onClick={() => scale(zoom + 0.25)}
            >
              <Plus />
            </button>
          </footer>
        </section>
        <aside>
          <fieldset disabled={!!busy}>
            <nav>
              <b>分割提示</b>
              <button onClick={reset}>
                <Undo2 />
                重置
              </button>
            </nav>
            <div className="tabs">
              {[Type, MousePointer2, BoxSelect].map((Icon, i) => (
                <button
                  key={i}
                  aria-pressed={(mode === 2 ? 1 : mode === 3 ? 2 : mode) === i}
                  onClick={() => {
                    if (!mode || !i) {
                      mark([]);
                      frame(undefined);
                    }
                    switchMode([0, 1, 3][i]);
                    invalidate();
                  }}
                >
                  <Icon />
                  {["文字", "点选", "框选"][i]}
                </button>
              ))}
            </div>
            {!mode ? (
              <>
                <label htmlFor="prompt">目标描述</label>
                <input
                  id="prompt"
                  maxLength={100}
                  placeholder="例如 car、cat、red apple"
                  value={text}
                  onChange={(e) => {
                    type(e.target.value);
                    invalidate();
                  }}
                  onKeyDown={(e) => {
                    if (
                      e.key === "Enter" &&
                      text.trim() &&
                      !e.nativeEvent.isComposing
                    )
                      run();
                  }}
                />
                <p>建议用英文描述要分割的物体。</p>
              </>
            ) : (
              <>
                {mode !== 3 && (
                  <div className="tabs">
                    <button
                      aria-pressed={mode === 1}
                      onClick={() => switchMode(1)}
                    >
                      + 包含
                    </button>
                    <button
                      aria-pressed={mode === 2}
                      onClick={() => switchMode(2)}
                    >
                      − 排除
                    </button>
                  </div>
                )}
                <p>
                  {mode === 3
                    ? "按住并拖动，框住目标。"
                    : "点击目标添加正点，点击背景添加排除点。"}
                </p>
                <button
                  disabled={!points.length && !box}
                  onClick={() => {
                    invalidate();
                    if (points.length) mark(points.slice(0, -1));
                    else frame(undefined);
                  }}
                >
                  撤销{points.length ? "点" : "框"}
                </button>
              </>
            )}
            <button
              className="primary"
              disabled={
                !photo || (!mode ? !text.trim() : !points.length && !box)
              }
              onClick={run}
            >
              <ScanLine />
              {busy || "开始分割"}
            </button>
          </fieldset>
          <div className="results">
            <b>
              <Layers />
              分割结果
            </b>
            <p role="status">{message || busy || "分割后可在这里选择目标"}</p>
            {!!items.length && (
              <>
                <label>
                  遮罩强度{" "}
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={opacity}
                    onChange={(e) => fade(+e.target.value)}
                  />
                </label>
                <button onClick={() => focus(-1)} aria-pressed={index === -1}>
                  全部目标
                </button>
                {items.map((item, i) => (
                  <button
                    key={i}
                    aria-pressed={index === i}
                    onClick={() => focus(i)}
                  >
                    <i style={{ background: colors[i % 5] }} />
                    目标 {i + 1}　{Math.round(item.score * 100)}%
                  </button>
                ))}
              </>
            )}
          </div>
          <button
            className="export"
            disabled={!items.length || !!busy}
            onClick={() =>
              photo &&
              cutout(photo, index < 0 ? items : [items[index]]).catch(() =>
                say("导出失败，请缩小图片"),
              )
            }
          >
            <Download />
            导出透明 PNG
          </button>
        </aside>
      </main>
      <main hidden={!video}>
        <VideoStudio active={video} />
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
