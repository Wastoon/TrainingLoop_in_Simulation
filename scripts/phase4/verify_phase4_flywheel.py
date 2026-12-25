#!/usr/bin/env python3
"""Quantitative Phase 4 Dual-Track Training Flywheel verifier (50 unattended episodes)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from roboticx_sim_harness.core.harness import G1HarnessAPI  # noqa: E402
from roboticx_sim_harness.mcp_server import G1MCPGateway  # noqa: E402
from roboticx_sim_harness.runtime import InProcessMCPClient  # noqa: E402
from roboticx_sim_harness.training import (  # noqa: E402
    DualTrackFlywheelManager,
    FlywheelConfig,
    LeRobotDatasetExporter,
)


def main() -> int:
    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_dir = Path(tmpdir) / "lerobot_dataset"
        ckpt_dir = Path(tmpdir) / "s1_ckpt"

        cfg = FlywheelConfig(
            num_episodes=50,
            recording_hz=30.0,
            min_episodes_to_trigger_s1=15,
            heldout_eval_episodes=6,
            heldout_min_success_rate=0.60,
            s1_skill_name="g1_act_generalist",
            inject_failure_rate=0.20,
            seed=42,
        )
        manager = DualTrackFlywheelManager(config=cfg)
        summary = manager.run_flywheel(dataset_dir=dataset_dir, checkpoint_dir=ckpt_dir)

        # Verify exported dataset integrity
        loaded_eps = LeRobotDatasetExporter.load_clean_episodes(dataset_dir)
        dataset_valid = len(loaded_eps) == summary.clean_episodes_exported
        for ep in loaded_eps:
            st = ep["arrays"]["observation.state"]
            act = ep["arrays"]["action"]
            if st.ndim != 2 or st.shape[1] != 17 or act.shape != st.shape or not np.all(np.isfinite(st)):
                dataset_valid = False
                break

        episodes_ok = (
            summary.episodes_run == 50
            and summary.crashes == 0
            and summary.failed_episodes >= 5
            and summary.rejected_episodes >= summary.failed_episodes
            and summary.clean_episodes_exported == summary.successful_episodes
            and dataset_valid
        )

        # Check 2: S2 Skill injection A/B evaluation (>= 30% step & token reduction)
        ab_res = manager.evaluate_ab_skill_injection(
            num_tasks=9, distilled_library=manager.skill_library
        )

        # Check 3: S1 convergence + held-out acceptance + hot-reload via MCP run_s1_skill()
        s1 = summary.s1_training_report
        mcp_s1_ok = False
        mcp_s1_version = None
        if s1 is not None and s1.hot_reloaded:
            gw = G1MCPGateway(
                harness=G1HarnessAPI(s1_registry=manager.s1_registry),
                skill_library=manager.skill_library,
            )
            client = InProcessMCPClient(gw)
            call_res = client.call_tool("run_s1_skill", {"skill_name": cfg.s1_skill_name})
            mcp_s1_ok = call_res.get("status") == "SUCCESS"
            mcp_s1_version = call_res.get("arguments", {}).get("skill_version")

        s1_ok = bool(
            s1 is not None
            and s1.converged
            and s1.loss_reduction_pct >= 75.0
            and s1.heldout_success_rate >= 0.60
            and s1.hot_reloaded
            and mcp_s1_ok
        )

        overall = episodes_ok and bool(ab_res["passed"]) and s1_ok
        report = {
            "unattended_50_episodes": {
                "episodes_run": summary.episodes_run,
                "crashes": summary.crashes,
                "successful_episodes": summary.successful_episodes,
                "failed_episodes": summary.failed_episodes,
                "clean_episodes_exported": summary.clean_episodes_exported,
                "rejected_episodes": summary.rejected_episodes,
                "total_frames_exported": summary.total_frames_exported,
                "dataset_valid": dataset_valid,
                "skills_distilled_count": summary.skills_distilled_count,
                "distilled_skill_ids": summary.distilled_skill_ids,
                "passed": episodes_ok,
            },
            "s2_skill_injection_ab": ab_res,
            "s1_auto_training_and_hot_reload": {
                **(s1.model_dump(mode="json") if s1 is not None else {}),
                "mcp_run_s1_skill_ok": mcp_s1_ok,
                "mcp_run_s1_skill_version": mcp_s1_version,
                "passed": s1_ok,
            },
            "overall_passed": overall,
        }
        print(json.dumps(report, indent=2))
        return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
