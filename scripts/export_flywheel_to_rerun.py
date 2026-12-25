#!/usr/bin/env python3
"""Export a completed kitchen flywheel run into interactive Rerun.io (.rrd) recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.training.rerun_exporter import (  # noqa: E402
    export_flywheel_run_to_rerun,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Flywheel run directory containing flywheel_closed_loop_report.json.")
    parser.add_argument("--compiled-scene-dir", default="", help="Optional compiled scene dir with compiled_scene.json.")
    parser.add_argument("--out-dir", default="", help="Output directory for .rrd files (default: <run-dir>/rerun).")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--jpeg-quality", type=int, default=75)
    args = parser.parse_args()

    manifest = export_flywheel_run_to_rerun(
        run_dir=args.run_dir,
        compiled_scene_dir=args.compiled_scene_dir or None,
        out_dir=args.out_dir or None,
        fps=args.fps,
        jpeg_quality=args.jpeg_quality,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
