# SPDX-License-Identifier: AGPL-3.0-only
"""Forward-only developer checks. No optimization and no media."""

import contextlib
import io
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import unittest
import numpy as np
import adapt
import r61


def example(name, group):
    data = r61.synthetic(name, 3, group)
    data.update(group=np.full(3, group, dtype=np.int64), label=np.zeros(3, np.int64))
    if name in adapt.WORDS:
        visible = np.zeros((3, 18), bool)
        visible[:2, 7:10] = True
        data.update(visible=visible, blank=np.zeros_like(visible))
        data["label"][2] = 5
    if name == "star1":
        data["label"][0] = 1
        x = np.full((3, 7), -100, np.int64)
        x[0] = [11, 11, 10, 11, 4, 11, 11]
        data.update(characters=x)
    return data


class Parameters(unittest.TestCase):
    def test_parity(self):
        r61.check(pytorch=True)

    def test_supervision(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder) / "a.npz", Path(folder) / "b.npz"
            for name in r61.NAMES:
                np.savez(a, **example(name, 1))
                np.savez(b, **example(name, 2))
                with patch.object(sys, "argv", ["adapt.py", name, str(a), str(b), "--dry-run"]):
                    with contextlib.redirect_stdout(io.StringIO()):
                        adapt.main()
            self.assertEqual(set(Path(folder).iterdir()), {a, b})
            with patch.object(
                sys, "argv", ["adapt.py", "visual3", str(a), str(a), "--dry-run"]
            ):
                with self.assertRaisesRegex(ValueError, "overlap"):
                    adapt.main()


if __name__ == "__main__":
    unittest.main(verbosity=2)
