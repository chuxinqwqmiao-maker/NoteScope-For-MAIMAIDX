"""Standalone public-chart diagnostic. No recording, credentials, model or login needed."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def installed():
    cli = shutil.which("codex.exe" if os.name == "nt" else "codex")
    if not cli and os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        fallback = Path(os.environ["LOCALAPPDATA"]) / "Programs/OpenAI/Codex/bin/codex.exe"
        cli = str(fallback) if fallback.is_file() else None
    if not cli:
        return "没有在当前终端找到 Codex CLI，请以会话里的 notescope_info 为准。"
    try:
        # Never print the CLI's raw configuration, provider parameters or paths.
        raw = subprocess.check_output([cli, "mcp", "list", "--json"], timeout=12,
                                      stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        record = next((s for s in json.loads(raw) if s.get("name") == "notescope"), None)
        if not record or not record.get("enabled"):
            return "Codex 未列出已启用的 NoteScope，请检查插件开关并重开会话。"
        cwd = record["transport"]["cwd"]
        if not cwd or cwd.startswith(("\\\\", "//")):
            return "请用会话里的 notescope_info 检查加载版本。"
        folder = Path(cwd)
        if not folder.is_absolute() or folder.parent.name != "notescope":
            return "插件已注册，版本请用会话里的 notescope_info 确认。"
        version = folder.name if re.fullmatch(r"\d+(?:\.\d+){2,3}(?:-beta[.\d]+)?",folder.name) else "未知"
        if not (folder / "chart_source.py").is_file():
            return "插件目录版本 " + version + "。未发现自动查谱模块，请核实是否仍在用旧版。"
        return "插件目录版本 " + version + "。包含查谱模块。"
    except (OSError, ValueError, TypeError, KeyError, AttributeError, subprocess.SubprocessError):
        return "未能核实插件注册情况，请以会话中的 notescope_info 为准。"


def main():
    print("NoteScope 查谱自检 · 不读取手元、模型或训练库")
    print(installed())
    print("终端可见的工具", "  ".join(k + (" √" if shutil.which(k) else " ×")
                                    for k in ("node", "ffmpeg", "ffprobe")))
    print("本工具使用随包查谱程序，和正在运行的 Codex 会话可能有不同的 PATH。")
    if "--local-only" in sys.argv:
        print("仅检查了本机信息。")
        return 0
    sys.path.insert(0,str(HERE / "engine"))
    try:
        import chart_source
    except (ImportError, OSError):
        print("查谱模块无法启动，请使用已安装 NoteScope 依赖的 Python 环境，检查 NumPy 与 Pillow。")
        return 2
    print("测试曲目为 Trrricksters!! DX MASTER。只连接公开曲库和 Simai，不获取音频。", flush=True)
    start = time.monotonic()

    def step(message):
        print(f"{time.monotonic()-start:5.2f} 秒   {message}",flush=True)

    with tempfile.TemporaryDirectory(prefix="notescope-check-") as tmp:
        os.environ["NOTESCOPE_TASK_HOME"] = tmp
        os.environ["NOTESCOPE_CHARTS"] = str(Path(tmp)/"charts")
        result = chart_source.diagnose("Codex",step)
    if not result["ok"]:
        print(result["message"])
        print("若终端缺少 Node.js，但会话中 binaries.node 为 true，请以会话结果为准。")
        return 1
    print(f"通过。谱面 ID {result['chart_id']}，共 {result['total']} 颗，耗时 {result['elapsed_s']:.2f} 秒。")
    print("这里只测试了查谱。若仍卡住，请记录最后一个工具名、模型名和插件版本，不要提供本机路径。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("自检未完成，错误类型为", type(exc).__name__)
        sys.exit(2)
