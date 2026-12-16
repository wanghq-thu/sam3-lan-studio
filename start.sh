#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
set -a
source .env
set +a
export CUDA_VISIBLE_DEVICES="${GPU_ID:-0}"
if [[ -x .venv/bin/python ]]; then PY=.venv/bin/python; else PY=python; fi
exec "$PY" - <<'PY'
import os, socket, uvicorn
host,port=os.environ['HOST'],int(os.environ['PORT'])
if not 1 <= port <= 65535:
    raise SystemExit('请在 .env 设置有效的 PORT (1–65535)')
sock=socket.socket()
sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
try:
    sock.bind((host,port))
    sock.listen(128)
except OSError as e:
    raise SystemExit(f'{host}:{port} 绑定失败：{e}。检查 .env 的 HOST 或更换 PORT。')
print(f'工作台 http://{host}:{port}，正在加载模型…',flush=True)
uvicorn.Server(uvicorn.Config('backend.app.main:app',access_log=False)).run(sockets=[sock])
PY
