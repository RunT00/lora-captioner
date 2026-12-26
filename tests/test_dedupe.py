"""Unit tests for curation/dedupe_images.py."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from curation import dedupe_images


class _FakeTTY(io.StringIO):
    def __init__(self, encoding: str = "utf-8") -> None:
        super().__init__()
        self._encoding = encoding

    @property
    def encoding(self) -> str:
        return self._encoding

    def isatty(self) -> bool:
        return True


def _make_img(path: Path, size: tuple[int, int] = (64, 64), color: tuple[int, int, int] = (80, 120, 160)) -> None:
    Image.new("RGB", size, color).save(path)


class DedupeTests(unittest.TestCase):
    def test_progress_bar_tty_unicode_and_ascii_fallback(self) -> None:
        utf8_stream = _FakeTTY("utf-8")
        bar = dedupe_images._ProgressBar(total=4, desc="Analyzing", unit="img", stream=utf8_stream, min_interval=0.0)
        for _ in range(4):
            bar.update(1)
        bar.close()
        out = utf8_stream.getvalue()
        self.assertIn("Analyzing [", out)
        self.assertIn("█", out)
        self.assertIn("100.0% (4/4)", out)
        self.assertTrue(out.endswith("\n"))

        ascii_stream = _FakeTTY("cp1252")
        bar2 = dedupe_images._ProgressBar(total=2, desc="Analyzing", unit="img", stream=ascii_stream, min_interval=0.0)
        bar2.update(1)
        bar2.update(1)
        bar2.close()
        out2 = ascii_stream.getvalue()
        self.assertIn("#", out2)
        self.assertNotIn("█", out2)
        self.assertIn("100.0% (2/2)", out2)

    def test_progress_bar_non_tty_milestones_no_double_100(self) -> None:
        stream = io.StringIO()
        bar = dedupe_images._ProgressBar(total=20, desc="Analyzing", unit="img", stream=stream)
        for _ in range(20):
            bar.update(1)
        bar.close()
        lines = stream.getvalue().splitlines()
        self.assertTrue(all("\r" not in line for line in lines))
        self.assertEqual(sum("100.0% (20/20)" in line for line in lines), 1)
        self.assertLessEqual(len(lines), 11)

    def test_progress_bar_disabled(self) -> None:
        stream = _FakeTTY("utf-8")
        bar = dedupe_images._ProgressBar(total=5, desc="Analyzing", unit="img", enabled=False, stream=stream)
        for _ in range(5):
            bar.update(1)
        bar.close()
        self.assertEqual(stream.getvalue(), "")

    def test_main_progress_and_no_progress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_img(root / "a.png", (64, 64), (10, 20, 30))
            _make_img(root / "b.png", (64, 64), (10, 20, 30))

            stderr_on = io.StringIO()
            stdout_on = io.StringIO()
            with (
                patch.object(sys, "argv", ["dedupe_images.py", "--images", str(root)]),
                patch.object(sys, "stdout", stdout_on),
                patch.object(sys, "stderr", stderr_on),
            ):
                rc = dedupe_images.main()
            self.assertEqual(rc, 0)
            self.assertIn("Analyzing", stderr_on.getvalue())
            self.assertIn("100.0% (2/2)", stderr_on.getvalue())
            self.assertIn("Summary: total=2, clusters=1", stdout_on.getvalue())

            stderr_off = io.StringIO()
            stdout_off = io.StringIO()
            with (
                patch.object(sys, "argv", ["dedupe_images.py", "--images", str(root), "--no-progress"]),
                patch.object(sys, "stdout", stdout_off),
                patch.object(sys, "stderr", stderr_off),
            ):
                rc = dedupe_images.main()
            self.assertEqual(rc, 0)
            self.assertEqual(stderr_off.getvalue(), "")

    def test_pick_keeper_priority(self) -> None:
        def info(idx: int, name: str, w: int, h: int, size: int, sharp: float) -> dedupe_images.ImageInfo:
            return dedupe_images.ImageInfo(
                path=Path(name),
                rel_path=name,
                size_bytes=size,
                sha256=f"{idx:064x}",
                width=w,
                height=h,
                dhash=0,
                sharpness=sharp,
            )

        # Area beats size and sharpness
        items = [info(0, "a.png", 100, 100, 5000, 999.0), info(1, "b.png", 200, 200, 1000, 1.0)]
        self.assertEqual(dedupe_images.pick_keeper([0, 1], items, "best"), 1)

        # File size beats sharpness when area ties
        items = [info(0, "a.png", 100, 100, 5000, 1.0), info(1, "b.png", 100, 100, 4999, 999.0)]
        self.assertEqual(dedupe_images.pick_keeper([0, 1], items, "best"), 0)

        # Sharpness breaks ties when area and file size are equal
        items = [info(0, "a.png", 100, 100, 5000, 10.0), info(1, "b.png", 100, 100, 5000, 50.0)]
        self.assertEqual(dedupe_images.pick_keeper([0, 1], items, "best"), 1)

        # First mode keeps earliest relative path regardless of quality
        self.assertEqual(dedupe_images.pick_keeper([0, 1], items, "first"), 0)

    def test_cluster_duplicates_with_progress_bar(self) -> None:
        # 150 unique hashes => 11,175 pairs (>= 10,000 threshold for Matching progress bar)
        infos = [
            dedupe_images.ImageInfo(
                path=Path(f"{i:03d}.png"),
                rel_path=f"{i:03d}.png",
                size_bytes=100,
                sha256=f"{i:064x}",
                width=64,
                height=64,
                dhash=1 << (i % 64) if i < 64 else (i * 0x1234567) & ((1 << 64) - 1),
                sharpness=1.0,
            )
            for i in range(150)
        ]
        stderr = io.StringIO()
        with patch.object(sys, "stderr", stderr):
            dedupe_images.cluster_duplicates(infos, exact_only=False, threshold=0, show_progress=True)
        self.assertIn("Matching", stderr.getvalue())
        self.assertIn("100.0%", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
