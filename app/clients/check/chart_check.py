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


def additional_checks(charts, tmp, step):
    """Reproduce known failure modes with public text and a private temporary cache."""
    tests = [
        ("国服分项核对", "Latent Kingdom", "EXPERT", "cn", 782),
        ("日服低难度", "7 Wonders", "BASIC", "jp", 262),
    ]
    meta = dict(video=__file__, width=640, height=480, duration=180, audio=None)
    ok = True
    for goal, title, rank, region, total in tests:
        step(f"{goal} · {title} DX {rank}")
        request = dict(title=title, chart_type="dx", difficulty=rank, chart_region=region,
                       note_total=total)
        try:
            result = charts.resolve(meta, request, cache_root=Path(tmp), progress=step)
            cached = charts.resolve(meta, request, cache_root=Path(tmp))
        except charts.Reject as error:
            print("未通过。", error.code, str(error).split(" · ", 1)[-1], flush=True)
            ok = False
            continue
        except (OSError, ValueError, subprocess.SubprocessError):
            print("未通过。请检查 Node.js、网络和临时目录。", flush=True)
            ok = False
            continue
        if (cached.get("cache") != "hit" or cached.get("sha256") != result.get("sha256")
                or result.get("total") != total or result.get("region") != region):
            print("未通过。缓存复读或地区、物量不一致。", flush=True)
            ok = False
            continue
        parts = "  ".join(f"{k} {v}" for k,v in result["counts"].items())
        print(f"通过。{title} · {result['provider']} · {total} 颗 · {parts} · 缓存复读正常", flush=True)
    return ok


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
    quick = "--quick" in sys.argv
    print("查谱修复预览 · 只读公开曲库、Simai 和可用的 WMC 备用文本，不获取音频。", flush=True)
    print("先核对 Trrricksters!! DX MASTER。" + ("" if quick else "再检查国服与日服各一张谱，以及临时缓存。"), flush=True)
    start = time.monotonic()

    def step(message):
        print(f"{time.monotonic()-start:5.2f} 秒   {message}",flush=True)

    with tempfile.TemporaryDirectory(prefix="notescope-check-") as tmp:
        os.environ["NOTESCOPE_TASK_HOME"] = tmp
        os.environ["NOTESCOPE_CHARTS"] = str(Path(tmp)/"charts")
        result = chart_source.diagnose("Codex",step)
        ok = result["ok"]
        if ok:
            print(f"通过。谱面 ID {result['chart_id']}，共 {result['total']} 颗，耗时 {result['elapsed_s']:.2f} 秒。")
        else:
            print(result["message"])
            print("若终端缺少 Node.js，但会话中 binaries.node 为 true，请以会话结果为准。")
        if not quick and result["node"]:
            ok = additional_checks(chart_source, tmp, step) and ok
    print("自检完成。" if ok else "部分项目未通过。请保留失败的曲名、步骤及错误码。")
    print("这里只测试了查谱。若仍卡住，请记录最后一个工具名、模型名和插件版本，不要提供本机路径。")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("自检未完成，错误类型为", type(exc).__name__)
        sys.exit(2)
