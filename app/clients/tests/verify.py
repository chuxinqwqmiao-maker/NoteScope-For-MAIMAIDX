"""Isolated archive checks. Never use real recordings or an existing client profile."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import tempfile
import zipfile

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[1]
PYTHON = [sys.executable, "-B", "-X", "utf8"]


def isolated(root):
    root.mkdir(parents=True)
    env = dict(os.environ, HOME=str(root), USERPROFILE=str(root), CODEX_HOME=str(root/".codex"),
               DSH_HOME=str(root/".dsh"), APPDATA=str(root/"roaming"), LOCALAPPDATA=str(root/"appdata"),
               XDG_CONFIG_HOME=str(root/"config"), XDG_DATA_HOME=str(root/"data"),
               XDG_CACHE_HOME=str(root/".cache"), GEMINI_CLI_HOME=str(root/".gemini"),
               AGY_CONFIG_DIR=str(root/".agy"), NOTESCOPE_PYTHON=sys.executable,
               NOTESCOPE_LIBRARY=str(root/"private.db"), NOTESCOPE_STATIC=str(root/"no-art.zip"),
               NOTESCOPE_CHARTS=str(root/"charts"), NOTESCOPE_TASK_HOME=str(root/"tasks"),
               NOTESCOPE_JUDGE_MODEL=str(root/".notescope/models/judge.onnx"),
               NOTESCOPE_DX_MODEL=str(root/".notescope/models/dx-simple.npz"),
               NOTESCOPE_R8_MODELS=str(root/".notescope/r8-g11"),
               NOTESCOPE_R16_MODELS=str(root/".notescope/r16-optical"),
               NOTESCOPE_R61_MODELS=str(root/".notescope/r6.1"), PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1", DO_NOT_TRACK="1")
    for key in ["APPDATA", "LOCALAPPDATA"]:
        Path(env[key]).mkdir()
    for key in ["PYTHONPATH","PYTHONHOME","CODEX_THREAD_ID"]:
        env.pop(key, None)
    return env


def invoke(env, *cmd, request=None, timeout=75, fail=False):
    r = sp.run(cmd, env=env, cwd=env["HOME"], capture_output=True, input=request or "",
               encoding="utf8", errors="replace", timeout=timeout)
    if bool(r.returncode) != fail:
        raise AssertionError(f"exit {r.returncode} in {Path(cmd[0]).name}\n{r.stderr[-640:]}")
    return r.stdout


def manifest(path):
    return {name:digest for digest, name in (s.split("  ",1) for s in path.read_text("utf8").splitlines())}


def check_doc_links(directory, base):
    for doc in (directory/"README.md", directory/"NOTICE.md"):
        if not doc.exists():
            continue
        for href in re.findall(r"\]\(([^)\s]+)\)", doc.read_text("utf8")):
            if href.startswith(("https://", "http://", "#")):
                continue
            target = (doc.parent/href.partition("#")[0]).resolve()
            assert target.is_relative_to(base.resolve()) and target.is_file(), (doc.name, href)


def unpack(outputs, root, client):
    p = next(outputs.glob("*-"+client+"-*.zip"))
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest(outputs/"SHA256SUMS.txt")[p.name]
    app = root/client
    with zipfile.ZipFile(p) as z:
        assert len(set(n.casefold() for n in z.namelist())) == len(z.namelist())
        for key in z.namelist():
            assert not key.endswith((".db",".sqlite",".onnx",".npz",".jpg",".png",".mp4",".zip",".toml",".env"))
            assert (app/key).resolve().is_relative_to(app) and "\\" not in key
        z.extractall(app)
    check_doc_links(app, app)
    for name, sha in manifest(app/"SHA256SUMS.txt").items():
        assert hashlib.sha256((app/name).read_bytes()).hexdigest() == sha
    return app, p


def rpc(requests):
    return "".join(json.dumps(dict(id=i, jsonrpc="2.0", method=m, params=p))+"\n"
                   for i, (m,p) in enumerate(requests,1))


def tool(suffix, **args):
    return ("tools/call",dict(name="notescope_"+suffix,arguments=args))


def decode(reply):
    assert not reply.get("isError"), reply["content"][0]["text"][:220]
    return json.loads(reply["content"][0]["text"])


def smoke(env, client, command, weights, network):
    calls = [("initialize",{"protocolVersion":"2025-06-18"}),("tools/list",{}),tool("info"),
             tool("vision"),tool("task",action="list")]
    if weights:
        calls.append(tool("ready"))
    if network:
        method, params = tool("info",check_chart=True)
        calls.append((method,dict(params,_meta=dict(progressToken=0))))
    raw = invoke(env,*command,request=rpc(calls))
    packets = [json.loads(line) for line in raw.splitlines()]
    rows = [p["result"] for p in packets if "id" in p]
    assert len(rows) == len(calls)
    assert rows[0]["serverInfo"]["version"] == "1.1.0"
    tools = {t["name"]:t["inputSchema"] for t in rows[1]["tools"]}
    assert len(tools) == 20 and "check_chart" in tools["notescope_info"]["properties"]
    data = decode(rows[2])
    assert data["default_workflow"] == "test" and data["modes"] == {"test":"onnx_then_review"}
    assert set(tools).isdisjoint({"notescope_practice","notescope_analyze_by_ai","notescope_model_start"})
    assert "分析手元" in rows[0]["instructions"] and "/ns test" in rows[0]["instructions"]
    assert data["platform"] == client and data["chart_download"] and data["chart_cache"]
    assert data["partial_ring_fit"] and data["assisted_ring_check"]
    assert data["chart_regions"] == ["cn", "jp"]
    assert data["chart_sources"] == ["simai","wmc"]
    assert data["song_lookup"]["revision"] == 1 and data["song_lookup"]["portrait_ring"]
    assert type(data["song_lookup"]["card_reader_installed"]) is bool
    assert data["song_lookup"]["card_reader_revision"] == 2
    assert data["song_lookup"]["multilingual_weights"] in ("absent", "verified", "invalid")
    props = tools["notescope_chart"]["properties"]
    assert props["identify"]["type"] == "boolean" and "title" in props["replay"]["enum"]
    assert data["tail_feedback"] == dict(revision=1,opencv=True,
        methods=["too_late","printed_grade","center_strip"],dual_view=True)
    assert data["weights_found"] == weights
    assert rows[3]["content"][1]["type"] == "image" and len(rows[3]["content"][1]["data"]) > 200
    assert decode(rows[4])["tasks"] == []
    if client != "DSHA":
        assert data["usage_reporting"] == "elapsed_only"
        assert all("thread_id" not in spec["properties"] and "token_budget" not in spec["properties"]
                   for spec in tools.values())
    if weights:
        assert data["r61"]["networks"] == 2 and decode(rows[5])["method"] == "onnx_only"
        profile = decode(rows[5])["model_profile"]
        assert profile["r8"]["tested"] == profile["r8"]["verified"] == 10 and data["ai_review"]
        assert profile["r16"]["tested"] == profile["r16"]["verified"] == 10
        assert data["ai_review_limit_percent"] == 8
        assert profile["matches_public"] and profile["loaded"] == profile["expected"] == 14
    if network:
        diag = decode(rows[-1])
        assert diag["ok"] and diag["chart_id"] == 11549 and diag["total"] == 1153, diag
        notices = [p["params"] for p in packets if p.get("method") == "notifications/progress"]
        assert [n["message"] for n in notices] == [s["message"] for s in diag["steps"]]
        assert all(n["progressToken"] == 0 for n in notices)
        assert env["HOME"] not in str(diag)
    assert not Path(env["CODEX_HOME"]).exists() and not Path(env["NOTESCOPE_LIBRARY"]).exists()
    print(client,"tools",len(tools),"vision OK","chart seconds "+str(diag["elapsed_s"]) if network else "",flush=True)


def verify(root, opts):
    for directory in ("", "dsha", "antigravity", "check"):
        check_doc_links(TESTS.parent/directory, ROOT)
    env = isolated(root/"isolated")
    build = root/"build"
    pin = (["--open-zip",opts.models] if opts.models and opts.models.is_file()
           and opts.models.name == "NoteScope-v1.1.0-Open-Windows.zip" else [])
    invoke(env,*PYTHON,TESTS.parent/"build.py","--out",build,*pin)
    mobile, _ = unpack(build,root,"DSHA")
    desktop, archive = unpack(build,root,"Antigravity")
    if opts.agy:
        validation = json.loads(invoke(env,opts.agy,"plugin","validate","--strict","--json",archive))
        assert not validation["findings"] and validation["components"]["mcpServers"] == 1
        invoke(env,opts.agy,"plugin","install",desktop)
        plugins = json.loads(invoke(env,opts.agy,"plugin","list","--json"))
        plugin = next(p for p in plugins if p["name"] == "notescope")
        assert plugin["enabled"] and plugin["skills"] == ["ns"]
        desktop = Path(plugin["path"]).resolve()
        assert desktop.is_relative_to(root)
        print("agy strict validation and isolated install OK",flush=True)
    for app in (mobile,desktop):
        check = json.loads(invoke(env,*PYTHON,app/"setup.py","check"))
        assert check["ready"] and not check["weights_found"]
        # A missing dependency must keep the setup tool visible.
        minimal = invoke(env,sys.executable,"-S","-X","utf8",app/"runtime.py",app.name if app==mobile else "Antigravity",
                         request=rpc([("tools/list",{}),tool("info")]))
        rows = [json.loads(line)["result"] for line in minimal.splitlines()]
        assert len(rows[0]["tools"]) == 1 and decode(rows[1])["code"] == "NS_RUNTIME_MISSING"
    bad = root/"not-a-model.zip"
    bad.write_bytes(b"not a distribution")
    invoke(env,*PYTHON,mobile/"setup.py","models",bad,fail=True)
    assert not Path(env["NOTESCOPE_JUDGE_MODEL"]).exists()
    if opts.previous_open:
        # Exercise each import on a clean profile, not an already-populated directory.
        for app in (mobile,desktop):
            prior = isolated(root/("prior-"+app.name))
            invoke(prior,*PYTHON,app/"setup.py","models",opts.previous_open,"--r61")
            assert Path(prior["NOTESCOPE_JUDGE_MODEL"]).is_file()
            assert len(list(Path(prior["NOTESCOPE_R61_MODELS"]).glob("*.onnx")))==2
            prior_r8=Path(prior["NOTESCOPE_R8_MODELS"])
            prior16 = Path(prior["NOTESCOPE_R16_MODELS"])
            with_r16 = opts.previous_open.name in ("NoteScope-v1.0.3-Open-Windows.zip",
                                                   "NoteScope-v1.0.3.1-Open-Windows.zip",
                                                   "NoteScope-v1.0.3.2-Open-Windows.zip",
                                                   "NoteScope-v1.0.3.3-Open-Windows.zip",
                                                   "NoteScope-v1.0.3.4-Open-Windows.zip",
                                                   "NoteScope-v1.0.3.5-Open-Windows.zip",
                                                   "NoteScope-v1.0.3.6-Open-Windows.zip",
                                                   "NoteScope-v1.0.3.7-Open-Windows.zip")
            if with_r16:
                assert len(list(prior16.glob("*.onnx"))) == 10
                old_times = {p.name:p.stat().st_mtime_ns for p in prior16.glob("*.onnx")}
            else:
                assert not prior16.exists()
            if with_r16 or opts.previous_open.name in ("NoteScope-v1.0.2-Open-Windows.zip",
                                           "NoteScope-v1.0.2.2-Open-Windows.zip",
                                           "NoteScope-v1.0.2.1-Open-Windows.zip"):
                assert len(list(prior_r8.glob("*.onnx"))) == 10
            else:
                assert not prior_r8.exists()
            if opts.models:
                original = Path(prior["NOTESCOPE_JUDGE_MODEL"]).stat().st_mtime_ns
                invoke(prior,*PYTHON,app/"setup.py","models",opts.models)
                assert len(list(Path(prior["NOTESCOPE_R8_MODELS"]).glob("*.onnx")))==10
                assert len(list(Path(prior["NOTESCOPE_R16_MODELS"]).glob("*.onnx")))==10
                assert Path(prior["NOTESCOPE_JUDGE_MODEL"]).stat().st_mtime_ns == original
                if with_r16:
                    assert {p.name:p.stat().st_mtime_ns for p in prior16.glob("*.onnx")} == old_times
        print("Previous Open Windows import OK on both adapters",flush=True)
    if opts.models:
        for app in (mobile,desktop):
            invoke(env,*PYTHON,app/"setup.py","models",opts.models,"--r61")
        # A different existing user's weights must stay intact.
        foreign = isolated(root/"other")
        p = Path(foreign["NOTESCOPE_JUDGE_MODEL"])
        p.parent.mkdir(parents=True)
        p.write_bytes(b"sentinel")
        invoke(foreign,*PYTHON,mobile/"setup.py","models",opts.models,fail=True)
        assert p.read_bytes() == b"sentinel"
    smoke(env,"DSHA",["node",mobile/"launch.mjs","DSHA"],bool(opts.models),opts.network)
    spec = json.loads((desktop/"mcp_config.json").read_text("utf8"))["mcpServers"]["local"]
    command = [spec["command"],*[a.replace("$"+"{PLUGIN_ROOT}",str(desktop)) for a in spec["args"]]]
    smoke(env,"Antigravity",command,bool(opts.models),opts.network)
    for name,client in {"claude":"ClaudeCode","cursor":"Cursor","copilot":"Copilot","trae":"TRAE"}.items():
        cfg = json.loads(invoke(env,*PYTHON,desktop/"setup.py","config",name))["mcpServers"]["notescope"]
        smoke(env,client,[cfg["command"],*cfg["args"]],bool(opts.models),False)
    diagnostic, _ = unpack(build,root,"Codex-Chart")
    temporary = isolated(root/"support")
    local = invoke(temporary,*PYTHON,diagnostic/"chart_check.py","--local-only")
    assert "仅检查了本机信息" in local and str(root) not in local
    if opts.network:
        report = invoke(temporary,*PYTHON,diagnostic/"chart_check.py")
        assert "11549" in report and "1153" in report and str(root) not in report
        assert not Path(temporary["NOTESCOPE_TASK_HOME"]).exists()
        print("Standalone diagnostic OK",flush=True)
    if opts.dsh_host:
        assert opts.models, "Specify verified public --models for the DSH bridge test"
        print(invoke(env,"node",TESTS/"host.mjs",mobile,opts.dsh_host),flush=True)
    if opts.media:
        assert opts.models, "Specify verified public --models for the media test"
        for app, client in [(desktop,"Antigravity"),(mobile,"DSHA")]:
            out = root/("delivery-"+client)
            child = isolated(out)
            for key in ("NOTESCOPE_JUDGE_MODEL","NOTESCOPE_R61_MODELS","NOTESCOPE_R8_MODELS","NOTESCOPE_DX_MODEL"):
                child[key] = env[key]
            print(invoke(child,*PYTHON,TESTS/"media.py",app,client,out,timeout=210),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--agy",type=Path,help="Antigravity CLI executable")
    p.add_argument("--dsh-host",type=Path,help="Isolated directory with @deepseek-ai/dsh installed")
    p.add_argument("--models",type=Path,help="Open Windows distribution ZIP or verified unpacked release")
    p.add_argument("--previous-open",type=Path,help="Also test import from an earlier public Open Windows ZIP")
    p.add_argument("--network",action="store_true",help="Test public chart metadata only")
    p.add_argument("--media",action="store_true",help="Run a synthetic, silent review on each adapter")
    args = p.parse_args()
    for key in ("agy","dsh_host","models","previous_open"):
        path = getattr(args,key)
        if path:
            setattr(args,key,path.resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="NoteScope 测试 ") as tmp:
        verify(Path(tmp).resolve(),args)
    print("Preview checks passed")
