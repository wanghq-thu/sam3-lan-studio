import { useEffect, useRef, useState } from "react";
import {
  Clapperboard,
  Download,
  ScanLine,
  ShieldCheck,
  Trash2,
  Upload,
  Video,
  X,
} from "lucide-react";

async function api(path: string, init: RequestInit) {
  const response = await fetch("/api/video" + path, init);
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail;
    throw Error(
      typeof detail === "string" ? detail : "视频请求失败，请检查连接",
    );
  }
  return response;
}

type Progress = {
  stage: string;
  frame?: number;
  total?: number;
  ids?: number[];
  done?: boolean;
  error?: string;
};

export function VideoStudio({ active }: { active: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File>();
  const [source, setSource] = useState("");
  const [output, setOutput] = useState("");
  const [original, setOriginal] = useState(false);
  const [drag, setDrag] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [busy, setBusy] = useState(false);
  const [info, setInfo] = useState<Progress>({
    stage: "选择视频，描述想跟踪的目标",
  });
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  useEffect(
    () => () => {
      if (source) URL.revokeObjectURL(source);
    },
    [source],
  );
  useEffect(
    () => () => {
      if (output) URL.revokeObjectURL(output);
    },
    [output],
  );
  function choose(f?: File, example = false) {
    if (busy) return;
    if (
      f &&
      (!/\.(mp4|mov)$/i.test(f.name) || !f.size || f.size > 50 * 1024 ** 2)
    )
      return setInfo({ stage: "请选择非空的 MP4 或 MOV，最大 50 MB" });
    setFile(f);
    setSource(f ? URL.createObjectURL(f) : "");
    setOutput("");
    setOriginal(false);
    setPrompt(example ? "circle" : "");
    setInfo({
      stage: f ? "视频已就绪，点击开始跟踪" : "选择视频，描述想跟踪的目标",
    });
  }
  async function sample() {
    try {
      const r = await fetch("/circles.mp4");
      if (!r.ok) throw Error();
      choose(
        new File([await r.blob()], "circles.mp4", { type: "video/mp4" }),
        true,
      );
    } catch {
      setInfo({ stage: "示例加载失败" });
    }
  }
  async function track() {
    if (!file || !prompt.trim() || busy) return;
    setBusy(true);
    setOutput("");
    setOriginal(false);
    setInfo({ stage: "正在上传…" });
    const abort = new AbortController();
    controller.current = abort;
    const signal = abort.signal;
    let token = "";
    try {
      const res = await api("?prompt=" + encodeURIComponent(prompt.trim()), {
        method: "POST",
        body: file,
        headers: { "Content-Type": "application/octet-stream" },
      });
      token = await res.text();
      const headers = { "x-video": token };
      while (!signal.aborted) {
        const next: Progress = await (
          await api("", { headers, signal, cache: "no-store" })
        ).json();
        if (next.error) throw Error(next.error);
        setInfo(next);
        if (next.done) {
          const blob = await (await api("/result", { headers, signal })).blob();
          if (!signal.aborted) setOutput(URL.createObjectURL(blob));
          break;
        }
        await new Promise((r) => setTimeout(r, 500));
      }
    } catch (e) {
      if (!signal.aborted) setInfo({ stage: (e as Error).message });
    } finally {
      if (token)
        void api("", { method: "DELETE", headers: { "x-video": token } }).catch(
          () => {},
        );
      if (signal.aborted) setInfo({ stage: "已取消" });
      controller.current = null;
      setBusy(false);
    }
  }
  const pick = () => input.current?.click();
  return (
    <>
      <section>
        <nav>
          <b>{file?.name || "视频画布"}</b>
          {file && (
            <>
              <button disabled={busy} onClick={pick}>
                <Video />
                换视频
              </button>
              <button title="移除视频" disabled={busy} onClick={() => choose()}>
                <Trash2 />
              </button>
            </>
          )}
        </nav>
        <input
          type="file"
          hidden
          ref={input}
          accept=".mp4,.mov,video/mp4,video/quicktime"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) choose(f);
            e.target.value = "";
          }}
        />
        <div
          className={"stage " + (drag ? "drag" : "")}
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            const f = e.dataTransfer.files[0];
            if (f) choose(f);
          }}
        >
          {file && active ? (
            <Player
              key={original ? source : output || source}
              src={original ? source : output || source}
              result={!!output && !original}
            />
          ) : (
            <div className="empty">
              <Clapperboard size={90} strokeWidth={1.3} color="#225df3" />
              <h1>拖放视频到这里</h1>
              <p>MP4 或 MOV · 最长 20 秒 · 最大 50 MB</p>
              <button className="primary" onClick={pick}>
                <Upload />
                选择本地视频
              </button>
              <button className="example" onClick={sample}>
                试用双目标示例
              </button>
            </div>
          )}
        </div>
        <footer>
          <ShieldCheck />
          视频仅发送至当前服务器
          <div />
          {output && (
            <>
              <button aria-pressed={original} onClick={() => setOriginal(true)}>
                原片
              </button>
              <button
                aria-pressed={!original}
                onClick={() => setOriginal(false)}
              >
                跟踪结果
              </button>
            </>
          )}
        </footer>
      </section>
      <aside>
        <fieldset disabled={busy}>
          <nav>
            <b>视频跟踪</b>
          </nav>
          <label htmlFor="video-prompt">目标描述</label>
          <input
            id="video-prompt"
            value={prompt}
            maxLength={100}
            placeholder="例如 car、person、dog"
            onChange={(e) => {
              setPrompt(e.target.value);
              if (output) {
                setOutput("");
                setInfo({ stage: "提示已更改，请重新跟踪" });
              }
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.nativeEvent.isComposing) void track();
            }}
          />
          <p>
            用英文描述一类物体，模型会在视频中寻找它们，并用颜色和编号区分不同目标。
          </p>
          <button
            className="primary"
            disabled={!file || !prompt.trim()}
            onClick={track}
          >
            <ScanLine />
            {busy ? "处理中…" : "开始跟踪"}
          </button>
        </fieldset>
        {busy && (
          <button onClick={() => controller.current?.abort()}>
            <X />
            取消任务
          </button>
        )}
        <div className="results">
          <b>
            <Video />
            跟踪结果
          </b>
          <p role="status">
            {info.stage}
            {info.frame ? ` · ${info.frame} / ${info.total} 帧` : ""}
          </p>
          {busy && (
            <progress
              aria-label="跟踪进度"
              max={info.total || 1}
              value={info.frame}
            />
          )}
          {!!info.ids?.length && (
            <p>
              已出现 {info.ids.length} 个编号：
              {info.ids.map((id) => "#" + (id + 1)).join("、")}
            </p>
          )}
        </div>
        <p>6 帧/秒 · 长边不超过 960 像素 · 无音频</p>
        <button
          className="export"
          disabled={!output}
          onClick={() => {
            const a = document.createElement("a");
            a.href = output;
            a.download = "sam3-tracked.mp4";
            a.click();
          }}
        >
          <Download />
          导出跟踪 MP4
        </button>
      </aside>
    </>
  );
}

function Player({ src, result }: { src: string; result: boolean }) {
  const [failed, fail] = useState(false);
  return failed ? (
    <div className="empty">
      <p>
        {result
          ? "浏览器无法预览，请下载 MP4 查看"
          : "浏览器不支持原片预览，仍可提交服务器跟踪"}
      </p>
    </div>
  ) : (
    <video
      aria-label={result ? "跟踪结果" : "原片"}
      src={src}
      playsInline
      controls
      muted
      autoPlay={result}
      loop={result}
      onError={() => fail(true)}
    />
  );
}
