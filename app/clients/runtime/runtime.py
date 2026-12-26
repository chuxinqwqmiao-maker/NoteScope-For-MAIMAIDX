"""Local MCP entry. No installers, network listeners or profile discovery."""
import importlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine"
CLIENTS = ("DSHA", "Antigravity", "ClaudeCode", "Cursor", "Copilot", "TRAE", "MCP")


def status(client):
    missing = []
    if sys.version_info < (3, 10):
        missing.append("Python 3.10+")
    for name in ("ffmpeg", "ffprobe", "node"):
        if not shutil.which(name):
            missing.append(name)
    for module, label in (("PIL.Image", "Pillow>=10.1"), ("numpy", "numpy"),
                          ("cv2", "opencv-python-headless"), ("onnxruntime", "onnxruntime")):
        try:
            mod = importlib.import_module(module)
            if module == "PIL.Image" and tuple(map(int, mod.__version__.split(".")[:2])) < (10, 1):
                missing.append(label)
        except (ImportError, OSError, RuntimeError, ValueError):
            missing.append(label)
    models = Path.home() / ".notescope" / "models"
    base = Path(os.environ.get("NOTESCOPE_JUDGE_MODEL") or models / "judge.onnx").expanduser()
    dx = Path(os.environ.get("NOTESCOPE_DX_MODEL") or models / "dx-simple.npz").expanduser()
    facts = dict(platform=client, version=(ROOT / "VERSION").read_text("utf8").strip(),
                 ready=not missing, missing=missing, weights_found=base.is_file(), dx_enabled=dx.is_file())
    facts["card_reader_installed"] = find_spec("rapidocr_onnxruntime") is not None
    if missing:
        facts.update(code="NS_RUNTIME_MISSING", message="请按 README 安装依赖，重启客户端再检查。")
    return facts


def unavailable(facts):
    """Keep setup problems visible in a client with no usable Python packages yet."""
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or "id" not in request:
                continue
            method, params = request.get("method"), request.get("params", {})
            packet = dict(jsonrpc="2.0", id=request["id"])
            if method == "initialize":
                packet["result"] = dict(protocolVersion=params.get("protocolVersion", "2024-11-05"),
                                        capabilities={"tools": {}},
                                        serverInfo=dict(name="notescope", version=facts["version"]))
            elif method == "ping":
                packet["result"] = {}
            elif method == "tools/list":
                packet["result"] = dict(tools=[dict(name="notescope_info",
                    description="检查本机缺失的依赖。安装后重新加载插件。",
                    inputSchema=dict(type="object", properties={}, additionalProperties=False))])
            elif method == "tools/call" and params.get("name") == "notescope_info":
                packet["result"] = dict(content=[dict(type="text", text=json.dumps(facts, ensure_ascii=False))])
            else:
                packet["error"] = dict(code=-32601, message="NS_RUNTIME_MISSING")
            print(json.dumps(packet, ensure_ascii=False), flush=True)
        except (ValueError, TypeError, AttributeError):
            continue


def main():
    client = sys.argv[1] if len(sys.argv) > 1 else "MCP"
    if client not in CLIENTS:
        raise SystemExit("Unsupported client")
    if client == "DSHA":
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(key, "1")
    facts = status(client)
    if "--doctor" in sys.argv:
        print(json.dumps(facts, ensure_ascii=False))
        return
    if not facts["ready"]:
        unavailable(facts)
        return
    sys.path.insert(0, str(ENGINE))
    if client == "DSHA":
        import dsh_server as adapter
        adapter.PLATFORM = "DSHA"
        adapter.server.guide += "\n手机端默认保留手元原声。混音仅用用户提供的本地文件。"
        adapter.main()
    else:
        import codex_server as adapter
        adapter.server.guide = (ROOT / "skills/ns/SKILL.md").read_text("utf8").split("---", 2)[-1].strip()
        adapter.main(client)


if __name__ == "__main__":
    main()
