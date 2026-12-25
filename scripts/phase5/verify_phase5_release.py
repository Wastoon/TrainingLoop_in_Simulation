#!/usr/bin/env python3
"""Quantitative Phase 5 End-to-End Flywheel Integration & real_g1 Readiness verifier."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.training import run_phase5_end_to_end_bundle  # noqa: E402


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        report = run_phase5_end_to_end_bundle(
            output_dir=Path(tmpdir) / "phase5_bundle",
            num_train_episodes=36,
            num_heldout_tasks=15,
            eval_max_steps=5,
            seed=42,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
