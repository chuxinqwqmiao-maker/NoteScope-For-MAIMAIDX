# SPDX-License-Identifier: AGPL-3.0-only
"""Portable offline tests. Uses only generated arrays and silent geometric frames."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys
import cv2
import numpy as np
import r61
import word_review as word
import features


def project(tmp):
    video = tmp / "synthetic.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (256, 320))
    if not writer.isOpened():
        raise RuntimeError("OpenCV MJPG encoder missing")
    try:
        for i in range(96):
            frame = np.zeros((320, 256, 3), np.uint8)
            cv2.circle(frame, (128, 160), 90, (20, 50 + i, 155), 4)
            cv2.rectangle(frame, (i, 100), (i + 43, 129), (i, 120, 8), -1)
            writer.write(frame)
    finally:
        writer.release()
    stamp = word.stamp(video)
    meta = dict(
        model_id=word.JUDGE_SHA, review_id="synthetic", mode="test", method="onnx_only", total=4
    )
    p = dict(
        model_review=meta,
        source_stamp=stamp,
        scene="handcam",
        clip=False,
        duration=3.84,
        width=256,
        height=320,
        offset=0.2,
        quad=[0.05, 0.11, 0.95, 0.11, 0.05, 0.89, 0.95, 0.89],
        notes=[],
    )
    r = dict(
        **meta,
        schema="NoteScope/Inference-1",
        source=stamp,
        min_score=0.80,
        ocr=False,
        visual_review=False,
        area=[0.05, 0.11, 0.9, 0.78],
        rows=[],
    )
    for i, (k, kind, grade) in enumerate(
        [
            (1, "tap", "UNCERTAIN"),
            (2, "hold", "PERFECT"),
            (3, "break", "UNCERTAIN"),
            (5, "slide", "UNCERTAIN"),
        ],
        1,
    ):
        q = 0.6 * i
        p["notes"].append(dict(type=kind, t=q - 0.2, len=0, k=k))
        r["rows"].append(
            dict(noteId=i, q=q, position=str(k), kind=kind.upper(), decision=dict(grade=grade))
        )
    (tmp / "review.notescope.json").write_text(json.dumps(p), "utf-8")
    (tmp / "inference.json").write_text(json.dumps(r), "utf-8")
    return video


class Runtime(unittest.TestCase):
    def test_cpu(self):
        r61.check()

    def test_shapes_and_numbers(self):
        data = r61.synthetic("visual3")
        net = r61.Network("visual3")
        for k, v in [
            ("frames", data["frames"][:1]),
            ("frames", data["frames"].astype("f8")),
            ("context", data["context"][:, 1:]),
            ("context", data["context"] * np.nan),
        ]:
            with self.assertRaises(ValueError):
                net(**{**data, k: v})
        with self.assertRaises(ValueError):
            r61.Network("../visual3")

    def test_parameter_digest(self):
        with patch.dict(r61.SPECS["track4"], {"npz_sha256": "0" * 64}):
            with self.assertRaises(ValueError):
                r61.verified("track4", True)
        with patch.dict(r61.SPECS["num1"], {"sha256": "0" * 64}):
            with self.assertRaises(ValueError):
                r61.Network("num1")

    def test_tensor_command(self):
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            src = tmp / "input.npz"
            dst = tmp / "output.npz"
            np.savez(src, **r61.synthetic("track4"))
            with patch.object(sys, "argv", ["r61.py", "infer", "track4", str(src), str(dst)]):
                r61.main()
                with np.load(dst, allow_pickle=False) as outputs:
                    self.assertEqual(outputs["logits"].shape, (2, 5))
                with self.assertRaises(FileExistsError):
                    r61.main()

    def test_agreement(self):
        t = np.asarray(word.OFFSETS) + 1
        n = dict(raw="UNCERTAIN", q=1.0, kind="TAP", tail=False, part="", pos="1")
        support = np.zeros(18, bool)
        support[6:8] = True
        vote = ("GOOD", 0.98, support, 0.08)

        def ask(seq=None, b=vote, times=t):
            return word.candidate([n] if seq is None else seq, 0, vote, b, times)

        self.assertEqual(ask()["suggestion"], "GOOD")
        self.assertNotIn("suggestion", ask(b=("MISS", 0.99, support, 0.12)))
        self.assertNotIn("suggestion", ask(times=np.ones_like(t)))
        self.assertNotIn("suggestion", ask([n, dict(n, q=1.1)]))
        self.assertNotIn("suggestion", ask([dict(n, raw="GREAT")]))
        self.assertNotIn("suggestion", ask([dict(n, tail=True)]))
        self.assertNotIn("suggestion", ask([n, dict(n, q=0.74, raw="GOOD", onset=1.08)]))

    def test_repeated_frames(self):
        x = np.zeros((1, 18, 9), np.float32)
        out = dict(
            grade=np.zeros((1, 6)), letters=np.zeros((1, 18, 6)), location=np.zeros((1, 18))
        )
        out["grade"][0, 2] = 20
        out["letters"][0, :, 2] = 20
        x[0, 1, 1] = 1
        self.assertIsNone(word.decisions(out, x)[0])
        x[0, 2, 1] = 1
        self.assertEqual(word.decisions(out, x)[0][0], "GREAT")

    def test_hud_columns(self):
        for key, columns in features.COLUMNS.items():
            name, field = key.split(".")
            data = r61.synthetic(name)[field]
            restored = features.measurements(
                name, field, {k: data[..., i] for i, k in enumerate(columns)}
            )
            np.testing.assert_array_equal(restored, data)
        signal = r61.synthetic("track2")["signals"]
        history = np.zeros((2, 5, 20, 10), np.float32)
        tensor = features.pack_trace(
            signal, signal, np.zeros((2, 5, 18), np.float32), history, history
        )
        outs = r61.Network("track4")(**tensor)
        prob = features.masked_scores(tensor["profile"], outs["logits"])
        self.assertTrue(np.isnan(prob[:, 1]).all())
        self.assertTrue(np.isfinite(prob[:, 0]).all())

    def test_digit_crops(self):
        chips = np.zeros((2, 5, 15, 40, 3), np.uint8)
        digits, quality = features.counter_digits(chips, np.ones(2, np.float32))
        self.assertEqual(digits.shape, (30, 1, 15, 13))
        self.assertFalse(quality.any())
        self.assertEqual(r61.Network("num1")(digit=digits)["logits"].shape, (30, 11))
        display = features.display_digits(np.zeros((1, 7, 32, 24), np.uint8))
        self.assertEqual(r61.Network("r5_display")(digit=display)["logits"].shape, (7, 11))

    def test_word_command(self):
        with TemporaryDirectory(prefix="r61 test ") as path:
            tmp = Path(path)
            video = project(tmp)
            dst = tmp / "suggestions.json"

            def snapshots():
                return {
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in tmp.iterdir()
                    if f != dst
                }

            before = snapshots()
            with patch.object(sys, "argv", ["word_review.py", str(video), str(tmp), str(dst)]):
                word.main()
            report = json.loads(dst.read_text("utf-8"))
            self.assertEqual(report["changes_applied"], 0)
            self.assertEqual(report["examined"], 2)
            self.assertEqual([r["noteId"] for r in report["rows"]], [1, 3, 4])
            self.assertNotIn(str(tmp), dst.read_text("utf-8"))
            self.assertEqual(snapshots(), before)

    def test_wrong_project(self):
        with TemporaryDirectory() as path:
            tmp = Path(path)
            video = project(tmp)
            f = tmp / "inference.json"
            r = json.loads(f.read_text("utf-8"))
            for change in (
                dict(source="bad"),
                dict(model_id="bad"),
                dict(min_score=0.75),
                dict(ocr=True),
                dict(review_id="other"),
                dict(rows=r["rows"][:-1]),
            ):
                f.write_text(json.dumps({**r, **change}), "utf-8")
                with self.assertRaises(ValueError):
                    word.read_project(video, tmp)
            r["rows"][0]["q"] += 0.05
            f.write_text(json.dumps(r), "utf-8")
            with self.assertRaises(ValueError):
                word.read_project(video, tmp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
