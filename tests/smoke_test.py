"""Run every notebook end to end on a small FAKE dataset, in a temporary folder.

Checks that the pipeline works without touching data/ or reports/.
Usage: python tests/smoke_test.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("0*.ipynb"))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="cr_smoke_", ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        subprocess.run([sys.executable, str(ROOT / "tests" / "make_fake_data.py"), str(tmp / "raw")], check=True)
        os.environ.update({
            "CR_RAW_DIR": str(tmp / "raw"),
            "CR_PROCESSED_DIR": str(tmp / "processed"),
            "CR_FIG_DIR": str(tmp / "figures"),
        })
        for path in NOTEBOOKS:
            t0 = time.perf_counter()
            nb = nbformat.read(path, as_version=4)
            ExecutePreprocessor(timeout=1800, kernel_name="python3").preprocess(
                nb, {"metadata": {"path": str(path.parent)}})
            print(f"OK  {path.name}  ({time.perf_counter() - t0:.0f}s)")
        figures = sorted(p.name for p in (tmp / "figures").glob("*.png"))
        print(f"{len(figures)} figures produced: {', '.join(figures)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
