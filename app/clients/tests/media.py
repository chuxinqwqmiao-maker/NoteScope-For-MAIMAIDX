"""Exercise one unpacked plugin with a silent test pattern and verified public weights."""
from pathlib import Path
import json
import os
import subprocess
import sys
from unittest.mock import patch
import zipfile


def run(app, client, out):
    assert Path(os.environ["NOTESCOPE_LIBRARY"]).is_relative_to(out)
    assert Path(os.environ["NOTESCOPE_TASK_HOME"]).is_relative_to(out)
    sys.path[:0] = [str(app), str(app / "engine")]
    import runtime, server, sight
    with patch.object(server, "serve"), patch.object(sys, "argv", ["runtime.py", client]):
        runtime.main()

    def call(name, **args):
        response = server.rpc(dict(method="tools/call", params=dict(name="notescope_"+name, arguments=args)))
        if response.get("isError"):
            raise AssertionError(name+" "+response["content"][0]["text"][:580])
        return json.loads(response["content"][0]["text"]), response["content"][1:]

    video = out / "合成测试片 01.mp4"
    chart = out / "四颗按键.csv"
    chart.write_text("0,4,tap,0\n.12,4,break,0\n.5,1,hold,.5\n1.4,7,break,0\n", encoding="utf8")
    subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                    "testsrc2=size=400x400:duration=6:rate=30","-an","-c:v","libx264",
                    "-threads","2",str(video)],check=True,timeout=30)
    info, _ = call("info")
    assert info["platform"] == client and len(info["tools"]) == 20 and info["default_workflow"] == "test" and info["weights_found"]
    assert info["r61"]["state"] == "enabled"
    # Synthetic frames contain no cabinet. Supply only the known framing.
    geom = dict(scene="handcam",ring=[0,0,1,1],capture=None,cabinet=[0,0,1,1])
    with (patch.object(sight,"describe",return_value={"code":"OK","layout":"handcam"}),
          patch.object(sight,"layout",return_value=geom),
          patch.object(server.music_source,"get",side_effect=AssertionError("offline test"))):
        ready, images = call("ready",video=str(video))
        assert ready["ready"] and images[0]["type"] == "image"
        sync, images = call("chart",test_id=ready["test_id"],video=str(video),chart=str(chart),
                            scene="handcam",chart_type="dx",offset=1.,start=0.,seconds=6.,scope="full")
        assert images[0]["type"] == "image" and set(sync["test_args"]) == {"video","sync_id"}
        test, images = call("test",**sync["test_args"])
        assert test["method"] == "onnx_only" and not images
        if test["state"]=="pending_review":
            part,images=call("pending",**test["pending_args"])
            assert images and part["state"]=="pending_review"
            test,images=call("pending",review_id=test["review_id"],action="finish")
            assert test["ai_review"]["state"]=="skipped"
        common = dict(test["render_args"],output_dir=str(out),chart_type="dx",note_total=4,scope="full")
        preview, _ = call("render",**common,preview=True)
        assert preview
        task, _ = call("render",**common)
        result, _ = call("status",job=task["job"],wait_seconds=110)
        assert result["state"] == "done", str(result)[:470]
    folder = Path(result["folder"])
    assert folder.is_relative_to(out)
    inference = json.loads((folder / "inference.json").read_text("utf8"))
    assert len(inference["rows"]) == 4 and not inference["ocr"] and not inference["visual_review"]
    assert result["r61"]["state"] == "complete" and result["r61"]["changes_applied"] == 0
    viewer = result["viewer"]
    assert all(Path(viewer[k]).is_file() for k in ("html","video","zip"))
    assert "R6.1" in Path(viewer["html"]).read_text("utf8")
    with zipfile.ZipFile(viewer["zip"]) as z:
        assert z.testzip() is None and any(n.endswith(".html") for n in z.namelist())
        assert all(Path(n).suffix in (".html",".mp4",".png") for n in z.namelist()), z.namelist()
    assert not Path(os.environ["NOTESCOPE_LIBRARY"]).exists()
    assert "codex_usage" not in sys.modules
    assert result["usage"]["input_tokens"] is None
    print(json.dumps(dict(client=client, method=test["method"], notes=len(inference["rows"]),
                          export=result["state"], r61=result["r61"]["state"],
                          delivery=sorted(viewer.keys()), private_samples=False)))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve())
